import bisect
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SubjectEntry:
    subject_id: str
    high_path: str
    low_path: str


class SubjectPatchDataset(Dataset):
    """On-the-fly low-patch -> high-block dataset across multiple subjects.

    Each sample:
    - input: 3x3x3x44 low-res patch flattened to 1188
    - target: 2x2x2x44 high-res block flattened to 352
    """

    def __init__(self, entries, brain_only=True, low_mask_thr=0.5):
        self.brain_only = bool(brain_only)
        self.low_mask_thr = float(low_mask_thr)
        self.entries = [
            SubjectEntry(
                subject_id=str(e["subject_id"]),
                high_path=str(e["high_path"]),
                low_path=str(e["low_path"]),
            )
            for e in entries
        ]

        self.meta = []
        self.cum_counts = []
        running = 0
        for e in self.entries:
            low = np.load(e.low_path, mmap_mode="r")
            high = np.load(e.high_path, mmap_mode="r")
            lx, ly, lz, lc = low.shape
            hx, hy, hz, hc = high.shape
            if lc != 44 or hc != 44:
                raise ValueError(f"{e.subject_id}: expected channel=44, got low={lc}, high={hc}")
            if (hx, hy, hz) != (lx * 2, ly * 2, lz * 2):
                raise ValueError(f"{e.subject_id}: high spatial shape must be 2x low shape")
            if min(lx, ly, lz) < 3:
                raise ValueError(f"{e.subject_id}: low volume too small for 3x3x3 patch")

            n_i = lx - 2
            n_j = ly - 2
            n_k = lz - 2

            center_coords = None
            if self.brain_only:
                low_mask = self._load_or_build_low_mask(e.low_path, e.high_path, (lx, ly, lz))
                if low_mask is not None:
                    # Only use center voxels inside the low-res brain mask.
                    inner = low_mask[1:-1, 1:-1, 1:-1]
                    center_coords = np.argwhere(inner).astype(np.int16)
                    center_coords += 1

            if center_coords is None:
                count = n_i * n_j * n_k
            else:
                count = int(center_coords.shape[0])

            self.meta.append(
                {
                    "subject_id": e.subject_id,
                    "low_path": e.low_path,
                    "high_path": e.high_path,
                    "low_shape": (lx, ly, lz, lc),
                    "high_shape": (hx, hy, hz, hc),
                    "n_i": n_i,
                    "n_j": n_j,
                    "n_k": n_k,
                    "center_coords": center_coords,
                    "count": count,
                }
            )
            running += count
            self.cum_counts.append(running)

        self.total_count = running
        self._low_cache = [None] * len(self.entries)
        self._high_cache = [None] * len(self.entries)

    def _load_or_build_low_mask(self, low_path, high_path, low_shape_xyz):
        low_path = Path(low_path)
        high_path = Path(high_path)
        low_mask_path = low_path.with_name("low_mask.npy")
        if low_mask_path.exists():
            low_mask = np.load(low_mask_path).astype(bool)
            if low_mask.shape == tuple(low_shape_xyz):
                return low_mask

        high_mask_path = high_path.with_name("high_mask.npy")
        if high_mask_path.exists():
            high_mask = np.load(high_mask_path).astype(np.float32)
            hx, hy, hz = high_mask.shape
            low_mask = high_mask.reshape(hx // 2, 2, hy // 2, 2, hz // 2, 2).mean(axis=(1, 3, 5))
            low_mask = low_mask >= self.low_mask_thr
            if low_mask.shape == tuple(low_shape_xyz):
                return low_mask

        return None

    def __len__(self):
        return self.total_count

    def _locate_subject(self, index):
        sidx = bisect.bisect_right(self.cum_counts, index)
        prev = 0 if sidx == 0 else self.cum_counts[sidx - 1]
        local = index - prev
        return sidx, local

    def _local_to_ijk(self, meta, local_index):
        n_j = meta["n_j"]
        n_k = meta["n_k"]
        n_jk = n_j * n_k

        i = local_index // n_jk + 1
        rem = local_index % n_jk
        j = rem // n_k + 1
        k = rem % n_k + 1
        return int(i), int(j), int(k)

    def _get_arrays(self, sidx):
        if self._low_cache[sidx] is None:
            self._low_cache[sidx] = np.load(self.meta[sidx]["low_path"], mmap_mode="r")
        if self._high_cache[sidx] is None:
            self._high_cache[sidx] = np.load(self.meta[sidx]["high_path"], mmap_mode="r")
        return self._low_cache[sidx], self._high_cache[sidx]

    def __getitem__(self, index):
        if index < 0 or index >= self.total_count:
            raise IndexError(index)

        sidx, local = self._locate_subject(index)
        meta = self.meta[sidx]
        low, high = self._get_arrays(sidx)

        if meta["center_coords"] is None:
            i, j, k = self._local_to_ijk(meta, local)
        else:
            i, j, k = meta["center_coords"][local]

        patch = low[i - 1 : i + 2, j - 1 : j + 2, k - 1 : k + 2, :].reshape(-1).astype(np.float32)
        block = high[2 * i : 2 * i + 2, 2 * j : 2 * j + 2, 2 * k : 2 * k + 2, :].reshape(-1).astype(np.float32)

        return torch.from_numpy(patch), torch.from_numpy(block)


class SingleSubjectPatchIndexer:
    """Index helper for per-subject full-volume inference/reconstruction."""

    def __init__(self, low_shape, center_mask=None):
        lx, ly, lz, c = low_shape
        if c != 44:
            raise ValueError("Expected 44 channels.")
        self.lx = lx
        self.ly = ly
        self.lz = lz
        self.n_i = lx - 2
        self.n_j = ly - 2
        self.n_k = lz - 2
        self.center_coords = None
        if center_mask is not None:
            if center_mask.shape != (lx, ly, lz):
                raise ValueError("center_mask shape mismatch")
            inner = center_mask[1:-1, 1:-1, 1:-1]
            self.center_coords = np.argwhere(inner).astype(np.int16)
            self.center_coords += 1
            self.count = int(self.center_coords.shape[0])
        else:
            self.count = self.n_i * self.n_j * self.n_k

    def local_to_ijk(self, local_index):
        if self.center_coords is not None:
            i, j, k = self.center_coords[local_index]
            return int(i), int(j), int(k)
        n_jk = self.n_j * self.n_k
        i = local_index // n_jk + 1
        rem = local_index % n_jk
        j = rem // self.n_k + 1
        k = rem % self.n_k + 1
        return int(i), int(j), int(k)

    def coords_array(self):
        coords = np.empty((self.count, 3), dtype=np.int16)
        for idx in range(self.count):
            coords[idx] = self.local_to_ijk(idx)
        return coords


def discover_subject_sh_entries(subject_ids, sh_root):
    entries = []
    missing = []
    root = Path(sh_root)
    for sid in subject_ids:
        high_path = root / sid / "high_sh.npy"
        low_path = root / sid / "low_sh.npy"
        if high_path.exists() and low_path.exists():
            entries.append(
                {
                    "subject_id": sid,
                    "high_path": str(high_path),
                    "low_path": str(low_path),
                }
            )
        else:
            missing.append(sid)
    return entries, missing
