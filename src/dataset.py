from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def generate_synthetic_sh(high_shape=(64, 64, 64, 44), noise_std=0.02, seed=42):
    """Generate synthetic high-res SH and derive low-res SH by 2x2x2 averaging + noise."""
    if len(high_shape) != 4 or high_shape[-1] != 44:
        raise ValueError("high_shape must be [X, Y, Z, 44].")

    hx, hy, hz, c = high_shape
    if hx % 2 or hy % 2 or hz % 2:
        raise ValueError("X/Y/Z must be divisible by 2.")

    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, hx, dtype=np.float32)[:, None, None]
    y = np.linspace(0, 1, hy, dtype=np.float32)[None, :, None]
    z = np.linspace(0, 1, hz, dtype=np.float32)[None, None, :]

    high_sh = np.zeros((hx, hy, hz, c), dtype=np.float32)
    for ci in range(c):
        f1, f2, f3 = rng.integers(1, 5, size=3)
        p1, p2, p3 = rng.uniform(0, 2 * np.pi, size=3)
        scale = rng.uniform(0.5, 1.5)

        signal = (
            np.sin(2 * np.pi * f1 * x + p1)
            + np.cos(2 * np.pi * f2 * y + p2)
            + np.sin(2 * np.pi * f3 * z + p3)
        )
        interaction = np.sin(2 * np.pi * (x + y + z) * ((ci % 5) + 1) / 3.0)
        high_sh[..., ci] = scale * (signal + 0.3 * interaction)

    high_sh += rng.normal(0, 0.05, size=high_sh.shape).astype(np.float32)

    low_sh = block_average_2x2x2(high_sh)
    low_sh += rng.normal(0, noise_std, size=low_sh.shape).astype(np.float32)

    return high_sh.astype(np.float32), low_sh.astype(np.float32)


def block_average_2x2x2(high_sh):
    hx, hy, hz, c = high_sh.shape
    low_sh = high_sh.reshape(hx // 2, 2, hy // 2, 2, hz // 2, 2, c).mean(axis=(1, 3, 5))
    return low_sh.astype(np.float32)


def save_sh_arrays(high_sh, low_sh, high_path, low_path):
    np.save(high_path, high_sh)
    np.save(low_path, low_sh)


def build_samples(low_sh, high_sh):
    """Build supervised samples from low-res patch -> high-res block.

    Input patch: 3x3x3x44 -> 1188
    Target block: 2x2x2x44 -> 352
    """
    lx, ly, lz, c = low_sh.shape
    hx, hy, hz, hc = high_sh.shape
    if c != 44 or hc != 44:
        raise ValueError("Expected 44 SH coefficients.")
    if (hx, hy, hz) != (lx * 2, ly * 2, lz * 2):
        raise ValueError("high_sh must have 2x spatial size of low_sh.")

    n = (lx - 2) * (ly - 2) * (lz - 2)
    x = np.empty((n, 3 * 3 * 3 * 44), dtype=np.float32)
    y = np.empty((n, 2 * 2 * 2 * 44), dtype=np.float32)
    coords = np.empty((n, 3), dtype=np.int16)

    idx = 0
    for i in range(1, lx - 1):
        for j in range(1, ly - 1):
            for k in range(1, lz - 1):
                patch = low_sh[i - 1 : i + 2, j - 1 : j + 2, k - 1 : k + 2, :]
                block = high_sh[2 * i : 2 * i + 2, 2 * j : 2 * j + 2, 2 * k : 2 * k + 2, :]

                x[idx] = patch.reshape(-1)
                y[idx] = block.reshape(-1)
                coords[idx] = np.array([i, j, k], dtype=np.int16)
                idx += 1

    return x, y, coords


def make_valid_high_mask_from_coords(coords, high_shape):
    mask = np.zeros(high_shape[:3], dtype=bool)
    for i, j, k in coords:
        mask[2 * i : 2 * i + 2, 2 * j : 2 * j + 2, 2 * k : 2 * k + 2] = True
    return mask


def split_indices(n_samples, train_ratio=0.7, val_ratio=0.15, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]
    return SplitIndices(train=train_idx, val=val_idx, test=test_idx)


def build_dataloaders(x, y, split: SplitIndices, batch_size=512, num_workers=0):
    x_t = torch.from_numpy(x)
    y_t = torch.from_numpy(y)

    train_ds = TensorDataset(x_t[split.train], y_t[split.train])
    val_ds = TensorDataset(x_t[split.val], y_t[split.val])
    test_ds = TensorDataset(x_t[split.test], y_t[split.test])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
