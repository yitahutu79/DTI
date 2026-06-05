import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.utils import ensure_dir, save_dict_rows_csv


def predict_blocks(model, x_all, device, batch_size=1024, num_workers=0):
    model.eval()
    ds = TensorDataset(torch.from_numpy(x_all))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    preds = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            yb = model(xb)
            preds.append(yb.cpu().numpy())
    return np.concatenate(preds, axis=0)


def reconstruct_from_blocks(pred_flat, coords, high_shape):
    """Reconstruct high-res volume from per-sample 2x2x2x44 predictions."""
    c = high_shape[-1]
    blocks = pred_flat.reshape(-1, 2, 2, 2, c)

    accum = np.zeros(high_shape, dtype=np.float32)
    count = np.zeros(high_shape[:3], dtype=np.uint16)

    for block, (i, j, k) in zip(blocks, coords):
        xs = slice(2 * int(i), 2 * int(i) + 2)
        ys = slice(2 * int(j), 2 * int(j) + 2)
        zs = slice(2 * int(k), 2 * int(k) + 2)
        accum[xs, ys, zs, :] += block
        count[xs, ys, zs] += 1

    safe_count = np.maximum(count, 1)[..., None]
    volume = accum / safe_count
    valid_mask = count > 0
    volume[~valid_mask] = np.nan
    return volume.astype(np.float32), valid_mask


def compute_metrics(pred, gt, valid_mask):
    pred_v = pred[valid_mask]
    gt_v = gt[valid_mask]

    diff = pred_v - gt_v
    mse_per_sh = np.mean(diff**2, axis=0)
    overall_mse = float(np.mean(mse_per_sh))

    corr_per_sh = np.empty(gt_v.shape[1], dtype=np.float32)
    for ci in range(gt_v.shape[1]):
        a = pred_v[:, ci]
        b = gt_v[:, ci]
        if np.std(a) < 1e-8 or np.std(b) < 1e-8:
            corr_per_sh[ci] = np.nan
        else:
            corr_per_sh[ci] = np.corrcoef(a, b)[0, 1]

    return {
        "overall_mse": overall_mse,
        "mse_per_sh": mse_per_sh.astype(np.float32),
        "corr_per_sh": corr_per_sh,
    }


def compute_grouped_metrics(pred, gt, masks_by_group):
    """Compute metrics for each mask group independently."""
    metrics = {}
    for group_name, mask in masks_by_group.items():
        if mask is None:
            continue
        if not np.any(mask):
            continue
        metrics[group_name] = compute_metrics(pred, gt, mask)
    return metrics


def save_metric_tables(metrics_by_method, out_dir):
    ensure_dir(out_dir)

    summary_rows = []
    per_sh_rows = []
    n_coeff = len(next(iter(metrics_by_method.values()))["mse_per_sh"])

    for method, metric in metrics_by_method.items():
        summary_rows.append({"method": method, "overall_mse": float(metric["overall_mse"])})
        for ci in range(n_coeff):
            per_sh_rows.append(
                {
                    "method": method,
                    "sh_index": ci,
                    "mse": float(metric["mse_per_sh"][ci]),
                    "corr": float(metric["corr_per_sh"][ci]),
                }
            )

    save_dict_rows_csv(
        os.path.join(out_dir, "metrics_summary.csv"),
        summary_rows,
        ["method", "overall_mse"],
    )
    save_dict_rows_csv(
        os.path.join(out_dir, "metrics_per_sh.csv"),
        per_sh_rows,
        ["method", "sh_index", "mse", "corr"],
    )


def save_grouped_metric_tables(metrics_by_group, out_dir, prefix="group"):
    ensure_dir(out_dir)

    summary_rows = []
    per_sh_rows = []

    for group_name, metrics_by_method in metrics_by_group.items():
        n_coeff = len(next(iter(metrics_by_method.values()))["mse_per_sh"])
        for method, metric in metrics_by_method.items():
            summary_rows.append(
                {
                    "group": group_name,
                    "method": method,
                    "overall_mse": float(metric["overall_mse"]),
                }
            )
            for ci in range(n_coeff):
                per_sh_rows.append(
                    {
                        "group": group_name,
                        "method": method,
                        "sh_index": ci,
                        "mse": float(metric["mse_per_sh"][ci]),
                        "corr": float(metric["corr_per_sh"][ci]),
                    }
                )

    save_dict_rows_csv(
        os.path.join(out_dir, f"metrics_summary_{prefix}.csv"),
        summary_rows,
        ["group", "method", "overall_mse"],
    )
    save_dict_rows_csv(
        os.path.join(out_dir, f"metrics_per_sh_{prefix}.csv"),
        per_sh_rows,
        ["group", "method", "sh_index", "mse", "corr"],
    )


def plot_curves(metrics_by_method, out_dir):
    ensure_dir(out_dir)
    sh_idx = np.arange(len(next(iter(metrics_by_method.values()))["mse_per_sh"]))

    plt.figure(figsize=(10, 5))
    for method, metric in metrics_by_method.items():
        plt.plot(sh_idx, metric["mse_per_sh"], label=method)
    plt.xlabel("SH coefficient index")
    plt.ylabel("MSE")
    plt.title("MSE per SH coefficient")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "mse_per_sh.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(10, 5))
    for method, metric in metrics_by_method.items():
        plt.plot(sh_idx, metric["corr_per_sh"], label=method)
    plt.xlabel("SH coefficient index")
    plt.ylabel("Pearson correlation")
    plt.title("Correlation per SH coefficient")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "corr_per_sh.png"), dpi=200)
    plt.close()


def plot_grouped_curves(metrics_by_group, out_dir, prefix="group"):
    ensure_dir(out_dir)
    group_names = list(metrics_by_group.keys())
    if not group_names:
        return

    n_groups = len(group_names)
    fig, axes = plt.subplots(n_groups, 1, figsize=(10, 4 * n_groups), squeeze=False)
    for row, group_name in enumerate(group_names):
        ax = axes[row, 0]
        metrics_by_method = metrics_by_group[group_name]
        sh_idx = np.arange(len(next(iter(metrics_by_method.values()))["mse_per_sh"]))
        for method, metric in metrics_by_method.items():
            ax.plot(sh_idx, metric["mse_per_sh"], label=method)
        ax.set_xlabel("SH coefficient index")
        ax.set_ylabel("MSE")
        ax.set_title(f"MSE per SH coefficient - {group_name}")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"mse_per_sh_{prefix}.png"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(n_groups, 1, figsize=(10, 4 * n_groups), squeeze=False)
    for row, group_name in enumerate(group_names):
        ax = axes[row, 0]
        metrics_by_method = metrics_by_group[group_name]
        sh_idx = np.arange(len(next(iter(metrics_by_method.values()))["mse_per_sh"]))
        for method, metric in metrics_by_method.items():
            ax.plot(sh_idx, metric["corr_per_sh"], label=method)
        ax.set_xlabel("SH coefficient index")
        ax.set_ylabel("Pearson correlation")
        ax.set_title(f"Correlation per SH coefficient - {group_name}")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"corr_per_sh_{prefix}.png"), dpi=200)
    plt.close(fig)


def plot_paper_style_figure2(overall_metrics, tissue_metrics, out_path):
    """Create an 8-panel Figure-2-style plot.

    Layout:
      top row:    MSE for full brain, WM, GM, CSF
      bottom row:  correlation for full brain, WM, GM, CSF
    """
    ensure_dir(os.path.dirname(out_path))

    method_order = ["DSR", "nearest", "linear", "quadratic"]
    display_names = {
        "DSR": "DSR",
        "nearest": "nearest neighbor",
        "linear": "linear",
        "quadratic": "quadratic",
    }
    panel_specs = [("full brain", overall_metrics)]
    for tissue_name in ["wm", "gm", "csf"]:
        if tissue_name in tissue_metrics:
            panel_specs.append((tissue_name.upper(), tissue_metrics[tissue_name]))

    fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), squeeze=False, sharex=True)
    top_mse_ylim = (0.0, 0.0125)
    bottom_corr_ylim = (0.15, 1.0)

    for col, (panel_name, metrics_by_method) in enumerate(panel_specs):
        sh_idx = np.arange(len(next(iter(metrics_by_method.values()))["mse_per_sh"]))
        ax_mse = axes[0, col]
        ax_corr = axes[1, col]

        for method in method_order:
            metric = metrics_by_method.get(method)
            if metric is None:
                continue
            ax_mse.plot(sh_idx, metric["mse_per_sh"], label=display_names[method])
            ax_corr.plot(sh_idx, metric["corr_per_sh"], label=display_names[method])

        ax_mse.set_title(panel_name)
        ax_corr.set_title(panel_name)
        ax_mse.set_xlabel("SH coefficient index")
        ax_corr.set_xlabel("SH coefficient index")
        ax_mse.set_ylabel("MSE")
        ax_corr.set_ylabel("Correlation")
        ax_mse.set_xlim(0, len(sh_idx) - 1)
        ax_corr.set_xlim(0, len(sh_idx) - 1)
        ax_mse.set_ylim(*top_mse_ylim)
        ax_corr.set_ylim(*bottom_corr_ylim)
        ax_mse.set_xticks([0, 10, 20, 30, 40])
        ax_corr.set_xticks([0, 10, 20, 30, 40])
        ax_corr.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax_mse.set_yticks([0.0, 0.002,0.004, 0.006,0.008, 0.010,0.012])
        ax_mse.tick_params(labelsize=8)
        ax_corr.tick_params(labelsize=8)
        ax_mse.legend(fontsize=8)
        ax_corr.legend(fontsize=8)

    for ax in axes[0, :]:
        ax.set_ylim(*top_mse_ylim)
    for ax in axes[1, :]:
        ax.set_ylim(*bottom_corr_ylim)

    # Hide any unused axes if a tissue panel is missing.
    for col in range(len(panel_specs), 4):
        axes[0, col].axis("off")
        axes[1, col].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_demo_slice(high_sh, baseline_up, dsr_pred, valid_mask, out_path, coeff_idx=1, z_idx=None):
    if z_idx is None:
        z_idx = high_sh.shape[2] // 2

    gt = high_sh[:, :, z_idx, coeff_idx]
    bl = baseline_up[:, :, z_idx, coeff_idx]
    dsr = dsr_pred[:, :, z_idx, coeff_idx]
    diff = dsr - gt

    vm = valid_mask[:, :, z_idx]
    dsr_vis = np.where(vm, dsr, np.nan)
    diff_vis = np.where(vm, diff, np.nan)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    im0 = axes[0, 0].imshow(gt, cmap="viridis")
    axes[0, 0].set_title(f"GT high_sh (coeff={coeff_idx}, z={z_idx})")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046)

    im1 = axes[0, 1].imshow(bl, cmap="viridis")
    axes[0, 1].set_title("Linear baseline upsample")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046)

    im2 = axes[1, 0].imshow(dsr_vis, cmap="viridis")
    axes[1, 0].set_title("DSR prediction (valid region)")
    plt.colorbar(im2, ax=axes[1, 0], fraction=0.046)

    vmax = np.nanmax(np.abs(diff_vis))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0
    im3 = axes[1, 1].imshow(diff_vis, cmap="bwr", vmin=-vmax, vmax=vmax)
    axes[1, 1].set_title("DSR - GT difference (valid region)")
    plt.colorbar(im3, ax=axes[1, 1], fraction=0.046)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
