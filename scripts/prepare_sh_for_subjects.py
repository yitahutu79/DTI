#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from scripts.prepare_sh_from_hcp_subject import prepare_subject_sh
from src.utils import PAPER_EXCLUDED_SUBJECTS, ensure_dir, parse_subject_ids_file


def parse_args():
    p = argparse.ArgumentParser(description="Batch prepare high_sh/low_sh for multiple HCP subjects")
    p.add_argument("--subject-list", type=str, required=True)
    p.add_argument("--hcp-root", type=str, default="data/hcp_1200")
    p.add_argument("--out-root", type=str, default="data/real_sh")
    p.add_argument("--sh-order", type=int, default=8)
    p.add_argument("--bval-shell", type=float, default=3000.0)
    p.add_argument("--bval-tol", type=float, default=50.0)
    p.add_argument("--mask-thr", type=float, default=0.5)
    p.add_argument("--low-noise-std", type=float, default=0.0)
    p.add_argument("--response-roi-radii", type=int, default=10)
    p.add_argument("--response-fa-thr", type=float, default=0.7)
    p.add_argument(
        "--normalize-a0",
        action="store_true",
        help="Normalize SH coefficients by sqrt(4*pi) * A0 before dropping the l=0 term.",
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
    p.add_argument("--keep-paper-excluded", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    subject_ids = parse_subject_ids_file(args.subject_list)
    if not args.keep_paper_excluded:
        subject_ids = [sid for sid in subject_ids if sid not in PAPER_EXCLUDED_SUBJECTS]

    print(f"subjects to process: {len(subject_ids)}")

    hcp_root = Path(args.hcp_root)
    out_root = Path(args.out_root)
    ensure_dir(out_root)

    ok = 0
    skipped = 0
    failed = 0

    for idx, sid in enumerate(subject_ids, start=1):
        print(f"\n[{idx}/{len(subject_ids)}] subject={sid}")
        subject_dir = hcp_root / sid
        out_dir = out_root / sid

        high_path = out_dir / "high_sh.npy"
        low_path = out_dir / "low_sh.npy"
        if (not args.overwrite) and high_path.exists() and low_path.exists():
            print(f"skip existing: {high_path} and {low_path}")
            skipped += 1
            continue

        try:
            prepare_subject_sh(
                subject_dir=subject_dir,
                out_dir=out_dir,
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
            ok += 1
        except Exception as e:
            failed += 1
            print(f"[failed] {sid}: {e}")

    print("\nDone.")
    print(f"processed={ok} skipped={skipped} failed={failed}")


if __name__ == "__main__":
    main()
