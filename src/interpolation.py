import numpy as np
from scipy import ndimage


def _low_to_high_coords(n_low):
    """Return coordinates in low-res index space for each high-res voxel center.

    Paper-aligned convention:
    - low-res voxel centers sit halfway between paired high-res voxels.
    - using 0-based voxel indices, the output high-res centers are 0, 1, 2, ...
      and the corresponding low-res index coordinate is:
        coord = (high_index - 0.5) / 2

    This yields the slight boundary extrapolation described by the paper's
    interpolation setup and is closer than a generic zoom-based resize.
    """

    high_pos = np.arange(2 * n_low, dtype=np.float32)
    return (high_pos - 0.5) / 2.0


def upsample_sh(low_sh, method="nearest"):
    """Upsample [X/2, Y/2, Z/2, 44] to [X, Y, Z, 44] coefficient-wise."""
    lx, ly, lz, c = low_sh.shape
    out = np.empty((lx * 2, ly * 2, lz * 2, c), dtype=np.float32)

    if method == "nearest":
        order = 0
    elif method == "linear":
        order = 1
    elif method == "quadratic":
        order = 2
    else:
        raise ValueError(f"Unsupported interpolation method: {method}")

    x_coords = _low_to_high_coords(lx)
    y_coords = _low_to_high_coords(ly)
    z_coords = _low_to_high_coords(lz)
    grid = np.meshgrid(x_coords, y_coords, z_coords, indexing="ij")

    for ci in range(c):
        vol = ndimage.map_coordinates(
            low_sh[..., ci],
            grid,
            order=order,
            mode="constant",
            cval=0.0,
            prefilter=(order > 1),
        )
        out[..., ci] = vol.astype(np.float32)

    return out
