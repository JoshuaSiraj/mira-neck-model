"""Convert numpy predictions into per-level SimpleITK volumes."""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from mira_neck.labels import NECK_LEVEL_LABELS


def masks_from_hard_labels(
    label_volume: np.ndarray,
    reference_ct: sitk.Image,
) -> dict[str, sitk.Image]:
    """Build one binary mask per neck level from an integer label map."""
    level_masks: dict[str, sitk.Image] = {}

    for class_index, level_name in enumerate(NECK_LEVEL_LABELS):
        label_id = class_index + 1
        binary_volume = np.where(label_volume == label_id, label_id, 0).astype(label_volume.dtype)

        mask_image = sitk.GetImageFromArray(binary_volume)
        mask_image.CopyInformation(reference_ct)
        level_masks[level_name] = mask_image

    return level_masks


def masks_from_soft_channels(
    channel_volume: np.ndarray,
    reference_ct: sitk.Image,
) -> dict[str, sitk.Image]:
    """Build per-level masks from post-processed softmax channels (debug mode)."""
    level_masks: dict[str, sitk.Image] = {}

    for class_index, level_name in enumerate(NECK_LEVEL_LABELS):
        # Channel 0 is background; foreground levels start at index 1.
        foreground_channel = np.copy(channel_volume[class_index + 1])

        mask_image = sitk.GetImageFromArray(foreground_channel)
        mask_image.CopyInformation(reference_ct)
        level_masks[level_name] = mask_image

    return level_masks
