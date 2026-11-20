"""CT volume preprocessing for neck-level inference."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage


def clip_hu(image: np.ndarray, min_hu: float = -500.0, max_hu: float = 1000.0) -> np.ndarray:
    """Clip Hounsfield units to a fixed window."""
    clipped = np.copy(image)
    clipped[clipped <= min_hu] = min_hu
    clipped[clipped >= max_hu] = max_hu
    return clipped


def normalize_intensity(
    image: np.ndarray,
    mean: float = -1164.10379434746,
    std: float = 713.7708780093441,
) -> np.ndarray:
    """Z-score normalize intensities with training-set statistics."""
    return (np.copy(image) - mean) / std


def center_crop_xy(
    image: torch.Tensor | np.ndarray,
    crop_size: int,
    center_of_mass: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop a square XY patch around the volume center of mass.

    Returns the cropped array shaped (D, crop_size, crop_size) and the
    (start_y, start_x) offset into the original volume.
    """
    array = image.numpy() if isinstance(image, torch.Tensor) else np.asarray(image)

    if array.ndim == 4:
        array = array[0]
    elif array.ndim == 5:
        array = array[0, 0]

    if center_of_mass is None:
        com_z, _, _ = ndimage.center_of_mass(array)
        com_z = com_z if com_z > 0 else 1
        com_y, com_x = ndimage.center_of_mass(array[int(com_z)])
    else:
        _, com_y, com_x = center_of_mass

    # Offsets reproduce the original MIRA recipe (`- 1` and a lower bound of 1); the
    # upper clamp keeps the crop inside the image for off-centre patients, which
    # previously produced a truncated crop and a shape error.
    _, height, width = array.shape
    start_x = min(max(int(com_x) - (crop_size // 2) - 1, 1), max(width - crop_size, 0))
    start_y = min(max(int(com_y) - (crop_size // 2) - 1, 1), max(height - crop_size, 0))
    cropped = array[:, start_y : start_y + crop_size, start_x : start_x + crop_size]
    return cropped, (start_y, start_x)


def crop_depth(image: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Crop fluff slices near the ends of the Z axis when the volume is long enough."""
    depth = image.size(1)
    if depth >= 180:
        crop_z = (depth // 12, depth - depth // 12)
    elif depth >= 165:
        diff = 180 - depth
        crop_z = (depth // 13, depth // 13 + 152 - diff)
    else:
        crop_z = (0, depth)

    return image[:, crop_z[0] : crop_z[1]], crop_z


def pad_depth(image: torch.Tensor, min_depth: int = 112) -> tuple[torch.Tensor, tuple[int | None, int | None]]:
    """Pad the depth dimension to at least ``min_depth`` using the image minimum."""
    depth = image.size(1)
    if depth >= min_depth:
        return image, (None, None)

    difference = min_depth - depth
    before = difference // 2
    after = difference - before
    padded = F.pad(image, (0, 0, 0, 0, before, after), mode="constant", value=float(image.min()))
    return padded, (before, after)
