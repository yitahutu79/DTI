import os
import random
import re
from pathlib import Path

import numpy as np
import torch


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    device_str = device_str.lower()
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_str == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_shape(name: str, arr) -> None:
    print(f"[shape] {name}: {tuple(arr.shape)}")


def save_dict_rows_csv(path, rows, fieldnames):
    import csv

    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


PAPER_EXCLUDED_SUBJECTS = {"101309", "108828", "131217", "131722", "189450"}


def parse_subject_ids_file(path):
    """Parse subject IDs from comma/newline separated text with optional comments."""
    text = Path(path).read_text(encoding="utf-8")
    # Remove comments and then split by comma/whitespace.
    text = re.sub(r"#.*", "", text)
    parts = re.split(r"[\s,]+", text)
    ids = [p.strip() for p in parts if p.strip()]
    # Keep stable order while de-duplicating.
    seen = set()
    out = []
    for sid in ids:
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    return out
