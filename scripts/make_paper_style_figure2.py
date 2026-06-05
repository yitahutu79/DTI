#!/usr/bin/env python3
"""Render a paper-style Figure 2 from saved metric CSVs."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.evaluate import plot_paper_style_figure2


def parse_args():
    p = argparse.ArgumentParser(description="Render a paper-style Figure 2 from saved CSVs")
    p.add_argument("--out-dir", type=str, default="outputs/hcp_paper_like_eval")
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional explicit output path. Defaults to <out-dir>/figure2_paper_style.png",
    )
    return p.parse_args()


def _read_per_sh_csv(path, group_col=None):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def build_metrics_from_csvs(out_dir):
    out_dir = Path(out_dir)

    overall_rows = _read_per_sh_csv(out_dir / "metrics_per_sh.csv")
    tissue_rows = _read_per_sh_csv(out_dir / "metrics_per_sh_tissue.csv")

    overall_metrics = {}
    for method in sorted(set(r["method"] for r in overall_rows)):
        method_rows = [r for r in overall_rows if r["method"] == method]
        method_rows = sorted(method_rows, key=lambda r: int(r["sh_index"]))
        overall_metrics[method] = {
            "mse_per_sh": np.array([float(r["mse"]) for r in method_rows], dtype=np.float32),
            "corr_per_sh": np.array([float(r["corr"]) for r in method_rows], dtype=np.float32),
        }

    tissue_metrics = {}
    for tissue in sorted(set(r["group"] for r in tissue_rows)):
        tissue_metrics[tissue] = {}
        for method in sorted(set(r["method"] for r in tissue_rows if r["group"] == tissue)):
            method_rows = [r for r in tissue_rows if r["group"] == tissue and r["method"] == method]
            method_rows = sorted(method_rows, key=lambda r: int(r["sh_index"]))
            tissue_metrics[tissue][method] = {
                "mse_per_sh": np.array([float(r["mse"]) for r in method_rows], dtype=np.float32),
                "corr_per_sh": np.array([float(r["corr"]) for r in method_rows], dtype=np.float32),
            }

    return overall_metrics, tissue_metrics


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_path = Path(args.out) if args.out else out_dir / "figure2_paper_style.png"
    overall_metrics, tissue_metrics = build_metrics_from_csvs(out_dir)
    plot_paper_style_figure2(overall_metrics, tissue_metrics, str(out_path))
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
