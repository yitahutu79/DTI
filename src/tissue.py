from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


FAST_TISSUE_LABELS = {
    701: "csf",
    702: "gm",
    703: "wm",
}


def _add_range(target: set[int], start: int, end: int) -> None:
    target.update(range(start, end + 1))


def label_to_tissue(label: int) -> str | None:
    """Map FreeSurfer-style labels to WM / GM / CSF.

    The HCP paper uses the subject parcellation volume to stratify metrics by
    tissue type. HCP/FreeSurfer volumes can vary slightly depending on which
    segmentation file is available, so we first honor the explicit FSL FAST
    labels (701/702/703) and then fall back to standard FreeSurfer label
    ranges used by aparc+aseg / wmparc.
    """

    if label in FAST_TISSUE_LABELS:
        return FAST_TISSUE_LABELS[label]

    csf_labels = {
        4, 5, 14, 15, 24, 31, 43, 44, 63, 72, 73, 74, 75, 76
    }
    wm_labels = {
        2, 7, 16, 41, 46, 77, 78, 79, 80, 81, 82, 83, 84, 85,
        251, 252, 253, 254, 255, 3001, 3002, 3013, 3014, 3015, 3016,
        3017, 3018, 3019, 3020, 3021, 3022, 3023, 3024, 3025, 3026,
        3027, 3028, 3029, 3030, 4001, 4002, 4013, 4014, 4015, 4016,
        4017, 4018, 4019, 4020, 4021, 4022, 4023, 4024, 4025, 4026,
        4027, 4028, 4029, 4030, 5001, 5002,
    }

    gm_labels = {
        3, 8, 9, 10, 11, 12, 13, 17, 18, 26, 28, 42, 47, 49, 50, 51, 52,
        53, 54, 58, 60, 62, 64, 66, 68, 70, 71, 86, 87, 88, 89, 90,
        91, 92, 93, 94, 95, 96, 97, 98, 99,
    }

    if 1000 <= label < 3000:
        return "gm"
    if 3000 <= label < 5000:
        return "wm"
    if label in csf_labels:
        return "csf"
    if label in wm_labels:
        return "wm"
    if label in gm_labels:
        return "gm"
    return None


def load_resampled_parcellation(parc_path, target_shape, target_affine):
    parc_img = nib.load(str(parc_path))
    target = (target_shape, target_affine)
    if parc_img.shape != target_shape or not np.allclose(parc_img.affine, target_affine):
        parc_img = resample_from_to(parc_img, target, order=0)
    return parc_img


def tissue_masks_from_parcellation(parc_path, target_shape, target_affine):
    """Return boolean masks for WM / GM / CSF in diffusion space."""

    parc_path = Path(parc_path)
    if not parc_path.exists():
        return {}

    parc_img = load_resampled_parcellation(parc_path, target_shape, target_affine)
    labels = np.asarray(parc_img.dataobj, dtype=np.int32)

    masks = {
        "wm": np.zeros(labels.shape, dtype=bool),
        "gm": np.zeros(labels.shape, dtype=bool),
        "csf": np.zeros(labels.shape, dtype=bool),
    }

    for label in np.unique(labels):
        tissue = label_to_tissue(int(label))
        if tissue is None:
            continue
        masks[tissue] |= labels == label

    # Keep tissue masks inside the brain only.
    brain = np.logical_or.reduce([masks["wm"], masks["gm"], masks["csf"]])
    for key in masks:
        masks[key] &= brain

    return masks
