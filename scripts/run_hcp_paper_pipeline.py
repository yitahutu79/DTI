#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.evaluate import (
    compute_grouped_metrics,
    compute_metrics,
    plot_curves,
    plot_demo_slice,
    plot_paper_style_figure2,
    save_grouped_metric_tables,
    plot_grouped_curves,
    save_metric_tables,
)
from src.interpolation import upsample_sh
from src.model import SHSuperResMLP
from src.subject_dataset import (
    SingleSubjectPatchIndexer,
    SubjectPatchDataset,
    discover_subject_sh_entries,
)
from src.tissue import tissue_masks_from_parcellation
from src.train import train_model
from src.utils import (
    PAPER_EXCLUDED_SUBJECTS,
    ensure_dir,
    parse_subject_ids_file,
    print_shape,
    resolve_device,
    save_dict_rows_csv,
    set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description="Paper-style HCP subject-level training/evaluation pipeline")
    p.add_argument("--subject-list", type=str, required=True)
    p.add_argument("--hcp-root", type=str, default="data/hcp_1200")
    p.add_argument("--sh-root", type=str, default="data/real_sh")
    p.add_argument("--out-dir", type=str, default="outputs/hcp_paper_like")

    p.add_argument("--train-subjects", type=int, default=50)
    p.add_argument("--val-subjects", type=int, default=10)
    p.add_argument("--test-subjects", type=int, default=35)
    p.add_argument("--keep-paper-excluded", action="store_true")
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument(
        "--use-all-voxels",
        action="store_true",
        help="Use all low-res interior voxels instead of low-res brain-mask centers.",
    )
    p.add_argument(
        "--parcellation-preference",
        type=str,
        default="default",
        choices=["default", "diffusion-first", "aparc-first", "wmparc-only", "aparc-only"],
        help=(
            "How to choose the parcellation volume for tissue-wise evaluation. "
            "default keeps the current search order."
        ),
    )

    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--resume", action="store_true", help="Resume training from existing checkpoint.")

    return p.parse_args()


def split_subjects(subject_ids, n_train, n_val, n_test, seed):
    if n_train + n_val + n_test > len(subject_ids):
        raise ValueError(
            f"Not enough subjects: requested {n_train+n_val+n_test}, available {len(subject_ids)}"
        )
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(subject_ids))
    train_ids = perm[:n_train]
    val_ids = perm[n_train : n_train + n_val]
    test_ids = perm[n_train + n_val : n_train + n_val + n_test]
    return train_ids, val_ids, test_ids


def filter_entries(entries, target_ids):
    id_set = set(target_ids)
    return [e for e in entries if e["subject_id"] in id_set]


def _run_batch_prediction(model, inputs_np, device):
    xb = torch.from_numpy(inputs_np).to(device)
    with torch.no_grad():
        pred = model(xb).cpu().numpy()
    return pred


def predict_subject_volume(model, low_sh, high_shape, device, batch_size=1024, center_mask=None):
    """Predict full high-res volume for one subject, only on valid center voxels.

    This avoids materializing a huge [N,1188] matrix in memory.
    """
    model.eval()
    indexer = SingleSubjectPatchIndexer(low_sh.shape, center_mask=center_mask)

    c = high_shape[-1]
    accum = np.zeros(high_shape, dtype=np.float32)
    count = np.zeros(high_shape[:3], dtype=np.uint16)

    batch_inputs = []
    batch_coords = []

    def flush_batch():
        if not batch_inputs:
            return
        inputs_np = np.stack(batch_inputs, axis=0).astype(np.float32)
        pred_flat = _run_batch_prediction(model, inputs_np, device=device)
        pred_blocks = pred_flat.reshape(-1, 2, 2, 2, c)
        for block, (i, j, k) in zip(pred_blocks, batch_coords):
            xs = slice(2 * i, 2 * i + 2)
            ys = slice(2 * j, 2 * j + 2)
            zs = slice(2 * k, 2 * k + 2)
            accum[xs, ys, zs, :] += block
            count[xs, ys, zs] += 1
        batch_inputs.clear()
        batch_coords.clear()

    for local_idx in range(indexer.count):
        i, j, k = indexer.local_to_ijk(local_idx)
        patch = low_sh[i - 1 : i + 2, j - 1 : j + 2, k - 1 : k + 2, :].reshape(-1)
        batch_inputs.append(patch)
        batch_coords.append((i, j, k))
        if len(batch_inputs) >= batch_size:
            flush_batch()
    flush_batch()

    valid_mask = count > 0
    safe = np.maximum(count, 1)[..., None]
    pred = accum / safe
    pred[~valid_mask] = np.nan
    return pred.astype(np.float32), valid_mask


def load_or_build_low_mask(entry):
    low_path = Path(entry["low_path"])
    high_path = Path(entry["high_path"])

    low_sh = np.load(low_path, mmap_mode="r")
    lx, ly, lz, _ = low_sh.shape

    low_mask_path = low_path.with_name("low_mask.npy")
    if low_mask_path.exists():
        low_mask = np.load(low_mask_path).astype(bool)
        if low_mask.shape == (lx, ly, lz):
            return low_mask

    high_mask_path = high_path.with_name("high_mask.npy")
    if high_mask_path.exists():
        high_mask = np.load(high_mask_path).astype(np.float32)
        hx, hy, hz = high_mask.shape
        low_mask = high_mask.reshape(hx // 2, 2, hy // 2, 2, hz // 2, 2).mean(axis=(1, 3, 5)) >= 0.5
        if low_mask.shape == (lx, ly, lz):
            return low_mask
    return None


def aggregate_subject_metrics(per_subject_rows):
    methods = sorted(set(r["method"] for r in per_subject_rows))

    agg = {}
    for method in methods:
        rows = [r for r in per_subject_rows if r["method"] == method]
        weights = np.array([r["eval_voxels"] for r in rows], dtype=np.float64)
        wsum = np.sum(weights)
        mse_mat = np.stack([r["mse_per_sh"] for r in rows], axis=0)
        corr_mat = np.stack([r["corr_per_sh"] for r in rows], axis=0)

        mse_per_sh = np.average(mse_mat, axis=0, weights=weights).astype(np.float32)

        corr_valid = np.isfinite(corr_mat)
        corr_num = np.nansum(corr_mat * weights[:, None], axis=0)
        corr_den = np.sum(corr_valid * weights[:, None], axis=0)
        corr_per_sh = np.where(corr_den > 0, corr_num / corr_den, np.nan).astype(np.float32)

        agg[method] = {
            "overall_mse": float(np.mean(mse_per_sh)),
            "mse_per_sh": mse_per_sh,
            "corr_per_sh": corr_per_sh,
            "total_eval_voxels": int(wsum),
        }

    return agg


def aggregate_tissue_metrics(per_tissue_rows):
    metrics_by_tissue = {}
    tissues = sorted(set(r["tissue"] for r in per_tissue_rows))
    for tissue in tissues:
        rows = [r for r in per_tissue_rows if r["tissue"] == tissue]
        methods = sorted(set(r["method"] for r in rows))
        tissue_metrics = {}
        for method in methods:
            method_rows = [r for r in rows if r["method"] == method]
            weights = np.array([r["eval_voxels"] for r in method_rows], dtype=np.float64)
            mse_mat = np.stack([r["mse_per_sh"] for r in method_rows], axis=0)
            corr_mat = np.stack([r["corr_per_sh"] for r in method_rows], axis=0)

            mse_per_sh = np.average(mse_mat, axis=0, weights=weights).astype(np.float32)
            corr_valid = np.isfinite(corr_mat)
            corr_num = np.nansum(corr_mat * weights[:, None], axis=0)
            corr_den = np.sum(corr_valid * weights[:, None], axis=0)
            corr_per_sh = np.where(corr_den > 0, corr_num / corr_den, np.nan).astype(np.float32)

            tissue_metrics[method] = {
                "overall_mse": float(np.mean(mse_per_sh)),
                "mse_per_sh": mse_per_sh,
                "corr_per_sh": corr_per_sh,
                "total_eval_voxels": int(np.sum(weights)),
            }
        metrics_by_tissue[tissue] = tissue_metrics
    return metrics_by_tissue


def _find_parcellation_path(subject_dir, preference="default"):
    subject_dir = Path(subject_dir)
    orders = {
        "default": [
            subject_dir / "T1w" / "wmparc.nii.gz",
            subject_dir / "T1w" / "aparc+aseg.nii.gz",
            subject_dir / "T1w" / "Diffusion" / "wmparc.nii.gz",
            subject_dir / "T1w" / "Diffusion" / "aparc+aseg.nii.gz",
        ],
        "diffusion-first": [
            subject_dir / "T1w" / "Diffusion" / "wmparc.nii.gz",
            subject_dir / "T1w" / "Diffusion" / "aparc+aseg.nii.gz",
            subject_dir / "T1w" / "wmparc.nii.gz",
            subject_dir / "T1w" / "aparc+aseg.nii.gz",
        ],
        "aparc-first": [
            subject_dir / "T1w" / "aparc+aseg.nii.gz",
            subject_dir / "T1w" / "wmparc.nii.gz",
            subject_dir / "T1w" / "Diffusion" / "aparc+aseg.nii.gz",
            subject_dir / "T1w" / "Diffusion" / "wmparc.nii.gz",
        ],
        "wmparc-only": [
            subject_dir / "T1w" / "wmparc.nii.gz",
            subject_dir / "T1w" / "Diffusion" / "wmparc.nii.gz",
        ],
        "aparc-only": [
            subject_dir / "T1w" / "aparc+aseg.nii.gz",
            subject_dir / "T1w" / "Diffusion" / "aparc+aseg.nii.gz",
        ],
    }
    candidates = orders.get(preference, orders["default"])
    for path in candidates:
        if path.exists():
            return path
    return None


def main():
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "checkpoints")

    device = resolve_device(args.device)
    print(f"[device] requested={args.device} resolved={device}")

    subject_ids = parse_subject_ids_file(args.subject_list)
    if not args.keep_paper_excluded:
        subject_ids = [sid for sid in subject_ids if sid not in PAPER_EXCLUDED_SUBJECTS]

    print(f"subjects in list (after exclusion policy): {len(subject_ids)}")

    entries, missing = discover_subject_sh_entries(subject_ids, args.sh_root)
    if missing:
        print(f"[warn] missing preprocessed SH for {len(missing)} subjects")
        print("first missing:", missing[:10])
    if len(entries) < args.train_subjects + args.val_subjects + args.test_subjects:
        raise RuntimeError(
            "Not enough preprocessed subjects. "
            f"found={len(entries)}, needed={args.train_subjects+args.val_subjects+args.test_subjects}"
        )

    available_ids = [e["subject_id"] for e in entries]
    train_ids, val_ids, test_ids = split_subjects(
        available_ids,
        n_train=args.train_subjects,
        n_val=args.val_subjects,
        n_test=args.test_subjects,
        seed=args.split_seed,
    )

    split_info = {
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
        },
    }
    with open(out_dir / "subject_split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)
    print(f"saved: {out_dir / 'subject_split.json'}")

    train_entries = filter_entries(entries, train_ids)
    val_entries = filter_entries(entries, val_ids)
    test_entries = filter_entries(entries, test_ids)

    print(f"entry counts: train={len(train_entries)} val={len(val_entries)} test={len(test_entries)}")

    train_loader = None
    val_loader = None
    if not args.eval_only:
        if len(train_entries) == 0 or len(val_entries) == 0:
            raise RuntimeError("Training requires non-empty train and val subject sets")

        train_ds = SubjectPatchDataset(train_entries, brain_only=(not args.use_all_voxels))
        val_ds = SubjectPatchDataset(val_entries, brain_only=(not args.use_all_voxels))

        print(f"sample counts: train={len(train_ds)} val={len(val_ds)}")

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )

    model = SHSuperResMLP(in_dim=1188, hidden_dim=1000, out_dim=352).to(device)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else out_dir / "checkpoints" / "best.pt"
    train_log_path = out_dir / "train_log.csv"

    if not args.eval_only:
        start_epoch = 1
        optimizer_state_dict = None
        best_val_init = float("inf")
        best_epoch_init = -1
        existing_logs = None

        if args.resume:
            if checkpoint_path.exists():
                resume_ckpt = torch.load(checkpoint_path, map_location=device)
                model.load_state_dict(resume_ckpt["model_state_dict"])
                optimizer_state_dict = resume_ckpt.get("optimizer_state_dict")
                best_epoch_init = int(resume_ckpt.get("epoch", -1))
                best_val_init = float(resume_ckpt.get("val_loss", float("inf")))
                start_epoch = best_epoch_init + 1
                print(
                    f"[resume] checkpoint={checkpoint_path} "
                    f"epoch={best_epoch_init} val_loss={best_val_init:.6f}"
                )
            else:
                print(f"[resume] checkpoint not found at {checkpoint_path}, start from scratch")

            if train_log_path.exists():
                with open(train_log_path, "r", encoding="utf-8") as f:
                    existing_logs = list(csv.DictReader(f))

        print("\n== Train ==")
        train_result = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            checkpoint_path=str(checkpoint_path),
            train_log_path=str(train_log_path),
            start_epoch=start_epoch,
            optimizer_state_dict=optimizer_state_dict,
            best_val_init=best_val_init,
            best_epoch_init=best_epoch_init,
            existing_logs=existing_logs,
        )
        print(
            f"best val loss: {train_result['best_val']:.6f} "
            f"(epoch {train_result['best_epoch']})"
        )

    print("\n== Load checkpoint ==")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    print("\n== Evaluate on test subjects ==")
    per_subject_rows = []
    per_subject_sh_rows = []
    per_tissue_rows = []
    per_tissue_sh_rows = []

    demo_saved = False
    for si, entry in enumerate(test_entries, start=1):
        sid = entry["subject_id"]
        print(f"\n[test {si}/{len(test_entries)}] subject={sid}")

        high_sh = np.load(entry["high_path"]).astype(np.float32)
        low_sh = np.load(entry["low_path"]).astype(np.float32)
        print_shape(f"{sid}.high_sh", high_sh)
        print_shape(f"{sid}.low_sh", low_sh)

        center_mask = None if args.use_all_voxels else load_or_build_low_mask(entry)
        if center_mask is None and not args.use_all_voxels:
            print(f"[warn] {sid}: no low_mask/high_mask found, fallback to all interior voxels")

        dsr_pred, dsr_valid = predict_subject_volume(
            model=model,
            low_sh=low_sh,
            high_shape=high_sh.shape,
            device=device,
            batch_size=args.batch_size,
            center_mask=center_mask,
        )

        high_mask_path = Path(entry["high_path"]).with_name("high_mask.npy")
        if high_mask_path.exists():
            high_mask = np.load(high_mask_path).astype(bool)
            eval_mask = dsr_valid & high_mask
        else:
            eval_mask = dsr_valid

        tissue_masks = {}
        raw_subject_dir = Path(args.hcp_root) / sid
        raw_dwi_path = raw_subject_dir / "T1w" / "Diffusion" / "data.nii.gz"
        if raw_dwi_path.exists():
            import nibabel as nib

            raw_dwi_img = nib.load(str(raw_dwi_path))
            parc_path = _find_parcellation_path(raw_subject_dir, preference=args.parcellation_preference)
            if parc_path is not None:
                tissue_masks = tissue_masks_from_parcellation(
                    parc_path=parc_path,
                    target_shape=high_sh.shape[:3],
                    target_affine=raw_dwi_img.affine,
                )
                for tissue_name, mask in tissue_masks.items():
                    tissue_masks[tissue_name] = mask & eval_mask
                print(
                    f"tissue masks: "
                    + ", ".join(f"{k}={int(v.sum())}" for k, v in tissue_masks.items())
                )
            else:
                print("[warn] no parcellation found; tissue-wise metrics will be skipped")
        else:
            print("[warn] no raw DWI found; tissue-wise metrics will be skipped")

        print(f"eval voxels for {sid}: {int(eval_mask.sum())}/{eval_mask.size}")

        nearest_up = upsample_sh(low_sh, method="nearest")
        linear_up = upsample_sh(low_sh, method="linear")
        quadratic_up = upsample_sh(low_sh, method="quadratic")

        metrics = {
            "DSR": compute_metrics(dsr_pred, high_sh, eval_mask),
            "nearest": compute_metrics(nearest_up, high_sh, eval_mask),
            "linear": compute_metrics(linear_up, high_sh, eval_mask),
            "quadratic": compute_metrics(quadratic_up, high_sh, eval_mask),
        }

        for method, m in metrics.items():
            per_subject_rows.append(
                {
                    "subject_id": sid,
                    "method": method,
                    "overall_mse": float(m["overall_mse"]),
                    "eval_voxels": int(eval_mask.sum()),
                    "mse_per_sh": m["mse_per_sh"],
                    "corr_per_sh": m["corr_per_sh"],
                }
            )
            for ci in range(len(m["mse_per_sh"])):
                per_subject_sh_rows.append(
                    {
                        "subject_id": sid,
                        "method": method,
                        "sh_index": ci,
                        "mse": float(m["mse_per_sh"][ci]),
                        "corr": float(m["corr_per_sh"][ci]),
                    }
                )
            print(f"{method:10s} overall MSE: {m['overall_mse']:.6f}")

        if tissue_masks:
            for method, pred in {
                "DSR": dsr_pred,
                "nearest": nearest_up,
                "linear": linear_up,
                "quadratic": quadratic_up,
            }.items():
                tissue_metrics = compute_grouped_metrics(pred, high_sh, tissue_masks)
                for tissue_name, tm in tissue_metrics.items():
                    per_tissue_rows.append(
                        {
                            "subject_id": sid,
                            "tissue": tissue_name,
                            "method": method,
                            "overall_mse": float(tm["overall_mse"]),
                            "eval_voxels": int(tissue_masks[tissue_name].sum()),
                            "mse_per_sh": tm["mse_per_sh"],
                            "corr_per_sh": tm["corr_per_sh"],
                        }
                    )
                    for ci in range(len(tm["mse_per_sh"])):
                        per_tissue_sh_rows.append(
                            {
                                "subject_id": sid,
                                "group": tissue_name,
                                "method": method,
                                "sh_index": ci,
                                "mse": float(tm["mse_per_sh"][ci]),
                                "corr": float(tm["corr_per_sh"][ci]),
                            }
                        )

        # Save one demo slice from first test subject.
        if not demo_saved:
            plot_demo_slice(
                high_sh=high_sh,
                baseline_up=linear_up,
                dsr_pred=dsr_pred,
                valid_mask=eval_mask,
                out_path=str(out_dir / "demo_slice.png"),
                coeff_idx=1,
            )
            demo_saved = True

    # Save per-subject summary table.
    rows_csv = [
        {
            "subject_id": r["subject_id"],
            "method": r["method"],
            "overall_mse": r["overall_mse"],
            "eval_voxels": r["eval_voxels"],
        }
        for r in per_subject_rows
    ]
    save_dict_rows_csv(
        str(out_dir / "metrics_per_subject.csv"),
        rows_csv,
        ["subject_id", "method", "overall_mse", "eval_voxels"],
    )

    per_subject_sh_csv = [
        {
            "subject_id": r["subject_id"],
            "method": r["method"],
            "sh_index": r["sh_index"],
            "mse": r["mse"],
            "corr": r["corr"],
        }
        for r in per_subject_sh_rows
    ]
    save_dict_rows_csv(
        str(out_dir / "metrics_per_sh_subject.csv"),
        per_subject_sh_csv,
        ["subject_id", "method", "sh_index", "mse", "corr"],
    )

    if per_tissue_rows:
        tissue_rows_csv = [
            {
                "subject_id": r["subject_id"],
                "tissue": r["tissue"],
                "method": r["method"],
                "overall_mse": r["overall_mse"],
                "eval_voxels": r["eval_voxels"],
            }
            for r in per_tissue_rows
        ]
        save_dict_rows_csv(
            str(out_dir / "metrics_per_tissue_subject.csv"),
            tissue_rows_csv,
            ["subject_id", "tissue", "method", "overall_mse", "eval_voxels"],
        )

    if per_tissue_sh_rows:
        tissue_sh_rows_csv = [
            {
                "subject_id": r["subject_id"],
                "group": r["group"],
                "method": r["method"],
                "sh_index": r["sh_index"],
                "mse": r["mse"],
                "corr": r["corr"],
            }
            for r in per_tissue_sh_rows
        ]
        save_dict_rows_csv(
            str(out_dir / "metrics_per_sh_tissue_subject.csv"),
            tissue_sh_rows_csv,
            ["subject_id", "group", "method", "sh_index", "mse", "corr"],
        )

    if not per_subject_rows:
        raise RuntimeError("No test-subject metrics were produced. Check split sizes.")

    agg_metrics = aggregate_subject_metrics(per_subject_rows)
    save_metric_tables(agg_metrics, str(out_dir))
    plot_curves(agg_metrics, str(out_dir))

    if per_tissue_rows:
        tissue_metrics = aggregate_tissue_metrics(per_tissue_rows)
        save_grouped_metric_tables(tissue_metrics, str(out_dir), prefix="tissue")
        plot_grouped_curves(tissue_metrics, str(out_dir), prefix="tissue")
        plot_paper_style_figure2(
            overall_metrics=agg_metrics,
            tissue_metrics=tissue_metrics,
            out_path=str(out_dir / "figure2_paper_style.png"),
        )

    print("\nFinal aggregated overall MSE:")
    for method, m in agg_metrics.items():
        print(f"{method:10s} overall MSE: {m['overall_mse']:.6f}")

    if per_tissue_rows:
        tissue_metrics = aggregate_tissue_metrics(per_tissue_rows)
        print("\nFinal aggregated tissue-wise MSE:")
        for tissue, metrics_by_method in tissue_metrics.items():
            print(f"[{tissue}]")
            for method, m in metrics_by_method.items():
                print(f"  {method:10s} overall MSE: {m['overall_mse']:.6f}")

    run_cfg = vars(args).copy()
    run_cfg["resolved_device"] = str(device)
    with open(out_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_cfg, f, indent=2)
    print(f"saved: {out_dir / 'run_config.json'}")
    print(f"outputs in: {out_dir}")


if __name__ == "__main__":
    main()
