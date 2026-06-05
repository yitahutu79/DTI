#!/usr/bin/env python3
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.io.gradients import read_bvals_bvecs
from dipy.reconst.csdeconv import ConstrainedSphericalDeconvModel, auto_response_ssst


def print_shape(name, arr):
    print(f"[shape] {name}: {tuple(arr.shape)}")


def block_average_2x2x2(arr):
    x, y, z, c = arr.shape
    return arr.reshape(x // 2, 2, y // 2, 2, z // 2, 2, c).mean(axis=(1, 3, 5))


def block_average_mask_2x2x2(mask):
    x, y, z = mask.shape
    out = mask.astype(np.float32).reshape(x // 2, 2, y // 2, 2, z // 2, 2).mean(axis=(1, 3, 5))
    return out


def fit_csd_and_get_shm(
    data_ss,
    mask,
    gtab,
    sh_order,
    response_roi_radii,
    response_fa_thr,
    normalize_a0,
    normalize_a0_eps,
    sh_scale,
    label,
):
    print(f"== Fit CSD for {label} ==")
    response, ratio = auto_response_ssst(gtab, data_ss, roi_radii=response_roi_radii, fa_thr=response_fa_thr)
    print(f"{label} response ratio={ratio:.6f}")

    model = ConstrainedSphericalDeconvModel(gtab, response, sh_order_max=sh_order)
    fit = model.fit(data_ss, mask=mask)

    shm = fit.shm_coeff.astype(np.float32)
    print_shape(f"{label}_shm_coeff_including_l0", shm)

    expected = (sh_order + 1) * (sh_order + 2) // 2
    if shm.shape[-1] != expected:
        raise RuntimeError(f"{label}: expected {expected} SH coeffs for sh_order={sh_order}, got {shm.shape[-1]}")
    if shm.shape[-1] < 45:
        raise RuntimeError(f"{label}: need at least 45 coefficients to remove l=0 and keep 44.")

    if normalize_a0:
        print(f"== Normalize SH by sqrt(4*pi*A0) for {label} ==")
        a0 = np.maximum(shm[..., 0], normalize_a0_eps).astype(np.float32)
        # Paper wording indicates a product of sqrt(4*pi) and A0, so that A0
        # becomes 1/sqrt(4*pi) after normalization.
        scale = (np.sqrt(4.0 * np.pi) * a0).astype(np.float32)
        shm = shm / scale[..., None]
        print_shape(f"{label}_shm_coeff_normalized", shm)
        print(
            f"{label} a0 stats: min={float(a0.min()):.6e} max={float(a0.max()):.6e} "
            f"mean={float(a0.mean()):.6e}"
        )

    if sh_scale != 1.0:
        print(f"== Apply global SH scale factor {sh_scale:.6f} to {label} ==")
        shm = (shm * float(sh_scale)).astype(np.float32)
        print_shape(f"{label}_shm_coeff_scaled", shm)

    return shm


def parse_args():
    p = argparse.ArgumentParser(description="Prepare high_sh.npy / low_sh.npy from one HCP subject")
    p.add_argument("--subject-dir", type=str, required=True, help=".../<SUBJECT_ID>")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--sh-order", type=int, default=8, help="Use 8 to get 45 coeffs incl l=0")
    p.add_argument("--bval-shell", type=float, default=3000.0, help="Target shell (paper used b=3000)")
    p.add_argument("--bval-tol", type=float, default=50.0)
    p.add_argument("--mask-thr", type=float, default=0.5)
    p.add_argument("--low-noise-std", type=float, default=0.0, help="Optional noise added to low_sh")
    p.add_argument(
        "--response-roi-radii",
        type=int,
        default=10,
        help="ROI radius passed to DIPY auto_response_ssst (paper describes corpus-callosum-based WM response).",
    )
    p.add_argument(
        "--response-fa-thr",
        type=float,
        default=0.7,
        help="FA threshold passed to DIPY auto_response_ssst.",
    )
    p.add_argument(
        "--normalize-a0",
        action="store_true",
        help="Normalize SH coefficients by sqrt(4*pi*A0) before dropping the l=0 term.",
    )
    p.add_argument(
        "--normalize-a0-eps",
        type=float,
        default=1e-8,
        help="Small epsilon used to stabilize the A0 normalization.",
    )
    p.add_argument(
        "--sh-scale",
        type=float,
        default=1.0,
        help="Optional global scale factor applied to all SH coefficients after normalization.",
    )
    p.add_argument(
        "--keep-background",
        action="store_true",
        help="Keep the non-brain voxels instead of zeroing them before 2x2x2 averaging.",
    )
    p.add_argument(
        "--low-sh-from-low-dwi",
        action="store_true",
        help=(
            "Fit CSD separately on the 2x2x2-averaged low-resolution DWI to produce low_sh. "
            "This matches the paper more closely than averaging high-res SH coefficients."
        ),
    )
    return p.parse_args()


def prepare_subject_sh(
    subject_dir,
    out_dir,
    sh_order=8,
    bval_shell=3000.0,
    bval_tol=50.0,
    mask_thr=0.5,
    low_noise_std=0.0,
    response_roi_radii=10,
    response_fa_thr=0.7,
    normalize_a0=False,
    normalize_a0_eps=1e-8,
    sh_scale=1.0,
    keep_background=False,
    low_sh_from_low_dwi=False,
):
    subj = Path(subject_dir)
    dwi_path = subj / "T1w" / "Diffusion" / "data.nii.gz"
    bval_path = subj / "T1w" / "Diffusion" / "bvals"
    bvec_path = subj / "T1w" / "Diffusion" / "bvecs"
    mask_path = subj / "T1w" / "Diffusion" / "nodif_brain_mask.nii.gz"

    for p in [dwi_path, bval_path, bvec_path, mask_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing file: {p}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("== 1) Load DWI / gradients / mask ==")
    img = nib.load(str(dwi_path))
    data = img.get_fdata(dtype=np.float32)
    high_affine = img.affine.astype(np.float32)
    bvals, bvecs = read_bvals_bvecs(str(bval_path), str(bvec_path))
    mask = nib.load(str(mask_path)).get_fdata(dtype=np.float32) > mask_thr

    print_shape("dwi_data", data)
    print_shape("bvals", bvals)
    print_shape("bvecs", bvecs)
    print_shape("mask", mask)

    # Keep only b0 + target shell (paper used b=3000 shell for single-shell CSD)
    shell_sel = np.abs(bvals - bval_shell) <= bval_tol
    b0_sel = bvals < 50
    sel = b0_sel | shell_sel

    data_ss = data[..., sel]
    bvals_ss = bvals[sel]
    bvecs_ss = bvecs[sel]
    gtab = gradient_table(bvals_ss, bvecs=bvecs_ss)

    print_shape("dwi_single_shell", data_ss)
    print(f"selected gradients: total={sel.sum()} b0={b0_sel.sum()} shell={shell_sel.sum()}")

    print("== 2) Fit high-res CSD and get SH coefficients (incl. l=0) ==")
    shm_high = fit_csd_and_get_shm(
        data_ss=data_ss,
        mask=mask,
        gtab=gtab,
        sh_order=sh_order,
        response_roi_radii=response_roi_radii,
        response_fa_thr=response_fa_thr,
        normalize_a0=normalize_a0,
        normalize_a0_eps=normalize_a0_eps,
        sh_scale=sh_scale,
        label="high",
    )

    # Make spatial dims even for 2x downsample / reconstruction alignment.
    x, y, z, _ = data_ss.shape
    x2, y2, z2 = x - (x % 2), y - (y % 2), z - (z % 2)
    shm_high = shm_high[:x2, :y2, :z2, :]
    mask = mask[:x2, :y2, :z2]

    # Remove the 0th SH coefficient -> 44 channels
    high_sh = shm_high[..., 1:45]
    print_shape("high_sh_raw", high_sh)

    if not keep_background:
        # Zero-out non-brain region to reduce background noise in training set
        high_sh[~mask] = 0.0

    print_shape("high_sh_even", high_sh)

    print("== 3) Build low_sh ==")
    low_mask = block_average_mask_2x2x2(mask) >= 0.5

    if low_sh_from_low_dwi:
        print("   mode: separate low-res CSD from 2x2x2-averaged DWI")
        data_low = block_average_2x2x2(data_ss[:x2, :y2, :z2, :]).astype(np.float32)
        print_shape("dwi_low_from_average", data_low)
        shm_low = fit_csd_and_get_shm(
            data_ss=data_low,
            mask=low_mask,
            gtab=gtab,
            sh_order=sh_order,
            response_roi_radii=response_roi_radii,
            response_fa_thr=response_fa_thr,
            normalize_a0=normalize_a0,
            normalize_a0_eps=normalize_a0_eps,
            sh_scale=sh_scale,
            label="low",
        )
        low_sh = shm_low[..., 1:45]
        print_shape("low_sh_raw", low_sh)
        if not keep_background:
            low_sh[~low_mask] = 0.0
    else:
        print("   mode: low_sh obtained by 2x2x2 averaging of high_sh")
        low_sh = block_average_2x2x2(high_sh).astype(np.float32)

    if low_noise_std > 0:
        rng = np.random.default_rng(42)
        low_sh += rng.normal(0, low_noise_std, size=low_sh.shape).astype(np.float32)

    print_shape("low_sh", low_sh)

    print("== 4) Save outputs ==")
    np.save(out_dir / "high_sh.npy", high_sh)
    np.save(out_dir / "low_sh.npy", low_sh)
    np.save(out_dir / "high_mask.npy", mask.astype(np.uint8))
    np.save(out_dir / "low_mask.npy", low_mask.astype(np.uint8))
    np.save(out_dir / "high_affine.npy", high_affine)
    low_affine = high_affine.copy()
    low_affine[:3, :3] *= 2.0
    np.save(out_dir / "low_affine.npy", low_affine.astype(np.float32))

    print(f"saved: {out_dir / 'high_sh.npy'}")
    print(f"saved: {out_dir / 'low_sh.npy'}")
    print(f"saved: {out_dir / 'high_mask.npy'}")
    print(f"saved: {out_dir / 'low_mask.npy'}")
    print(f"saved: {out_dir / 'high_affine.npy'}")
    print(f"saved: {out_dir / 'low_affine.npy'}")

    # quick alignment check for SR script expectations
    hx, hy, hz, _ = high_sh.shape
    lx, ly, lz, _ = low_sh.shape
    assert (hx, hy, hz) == (lx * 2, ly * 2, lz * 2)
    print("alignment check passed: high spatial shape == 2x low")


def main():
    args = parse_args()
    prepare_subject_sh(
        subject_dir=args.subject_dir,
        out_dir=args.out_dir,
        sh_order=args.sh_order,
        bval_shell=args.bval_shell,
        bval_tol=args.bval_tol,
        mask_thr=args.mask_thr,
        low_noise_std=args.low_noise_std,
        response_roi_radii=args.response_roi_radii,
        response_fa_thr=args.response_fa_thr,
        normalize_a0=args.normalize_a0,
        normalize_a0_eps=args.normalize_a0_eps,
        sh_scale=args.sh_scale,
        keep_background=args.keep_background,
        low_sh_from_low_dwi=args.low_sh_from_low_dwi,
    )


if __name__ == "__main__":
    main()
