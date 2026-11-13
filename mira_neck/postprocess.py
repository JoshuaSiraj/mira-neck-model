"""Post-processing for neck-level predictions."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label

# Left/right class pairs mirrored across the mid-sagittal plane: (right_label, left_label).
LATERALITY_PAIRS = (
    (2, 8),   # IB
    (3, 9),   # III
    (4, 10),  # II
    (5, 11),  # IV
    (6, 12),  # VIIA
    (7, 13),  # V
)


def correct_laterality(segmentation: np.ndarray, width: int | None = None) -> np.ndarray:
    """Swap left/right hard labels that fall on the wrong half of the volume.

    Args:
        segmentation: Hard labels shaped (D, H, W).
        width: Volume width; defaults to ``segmentation.shape[-1]``.
    """
    out = segmentation
    mid = (width if width is not None else out.shape[-1]) // 2

    for right, left in LATERALITY_PAIRS:
        # X < mid is treated as the right side of the patient in this pipeline.
        right_half = out[:, :, :mid]
        right_half[right_half == left] = right
        out[:, :, :mid] = right_half

        left_half = out[:, :, mid:]
        left_half[left_half == right] = left
        out[:, :, mid:] = left_half

    return out


def correct_laterality_logits(logits: np.ndarray, width: int | None = None) -> np.ndarray:
    """Enforce laterality on multi-channel probability / logit volumes.

    Args:
        logits: Array shaped (C, D, H, W).
        width: Volume width; defaults to ``logits.shape[-1]``.
    """
    out = logits
    mid = (width if width is not None else out.shape[-1]) // 2

    for right, left in LATERALITY_PAIRS:
        # X >= mid → prefer the left-sided channel.
        patient_left = out[:, :, :, mid:]
        channel_max = np.maximum(patient_left[right], patient_left[left])
        channel_min = np.minimum(patient_left[right], patient_left[left])
        patient_left[left] = channel_max
        patient_left[right] = channel_min
        out[:, :, :, mid:] = patient_left

        # X < mid → prefer the right-sided channel.
        patient_right = out[:, :, :, :mid]
        channel_max = np.maximum(patient_right[right], patient_right[left])
        channel_min = np.minimum(patient_right[right], patient_right[left])
        patient_right[right] = channel_max
        patient_right[left] = channel_min
        out[:, :, :, :mid] = patient_right

    return out


def keep_largest_components(segmentation: np.ndarray, num_regions: int = 13) -> np.ndarray:
    """Keep the largest connected component per label.

    Levels VIIA (labels 6 and 12) keep the component closest to levels II/III.
    """
    result = np.zeros_like(segmentation)

    def _center_of_mass(mask: np.ndarray) -> np.ndarray:
        return np.mean(np.argwhere(mask), axis=0)

    def _largest_label(labeled: np.ndarray, sizes: np.ndarray) -> int:
        sizes = sizes.copy()
        sizes[0] = 0
        return int(sizes.argmax())

    centers: dict[int, np.ndarray] = {}
    for region in (3, 4, 9, 10):
        mask = segmentation == region
        if np.any(mask):
            centers[region] = _center_of_mass(mask)

    for region in range(1, num_regions + 1):
        mask = segmentation == region
        labeled, num_features = label(mask)
        if num_features == 0:
            continue

        sizes = np.bincount(labeled.flat)
        if region in (6, 12):
            component_centers = [_center_of_mass(labeled == idx) for idx in range(1, num_features + 1)]
            distances = []
            for center in component_centers:
                dists = [
                    np.linalg.norm(center - centers[ref]) if ref in centers else np.inf
                    for ref in (3, 4, 9, 10)
                ]
                distances.append(min(dists))
            chosen = int(np.argmin(distances)) + 1
            result[labeled == chosen] = region
        else:
            chosen = _largest_label(labeled, sizes)
            result[labeled == chosen] = region

    return result


def remove_islands(probabilities: np.ndarray) -> np.ndarray:
    """Zero out disconnected components in a (C, D, H, W) probability volume."""
    hard = np.argmax(probabilities, axis=0)
    cleaned = keep_largest_components(hard, num_regions=13)
    one_hot = np.eye(probabilities.shape[0], dtype=probabilities.dtype)[cleaned].transpose(3, 0, 1, 2)
    return one_hot * probabilities


def enforce_level_contiguity(logits: np.ndarray, include_ib_ii: bool = False) -> np.ndarray:
    """Reassign overlapping neck levels so II/III/IV (and optionally IB/II) are contiguous.

    Cutoff selection matches the original MIRA neck post-processing.

    Args:
        logits: Softmax probabilities shaped (C, D, H, W).
        include_ib_ii: Also enforce contiguity between IB and II along Y.
    """
    outs = remove_islands(logits)
    argmax_ref = np.argmax(outs, axis=0)

    if include_ib_ii:
        cutoff_ib_ii = float("inf")
        for idx in range(argmax_ref.shape[1]):
            total_ib = int(np.sum(argmax_ref[:, idx] == 2) + np.sum(argmax_ref[:, idx] == 8))
            total_ii = int(np.sum(argmax_ref[:, idx] == 4) + np.sum(argmax_ref[:, idx] == 10))
            check = abs(total_ii - total_ib)
            if check < cutoff_ib_ii and total_ib > 0 and total_ii > 0:
                cutoff_ib_ii = idx

        sl = outs[:, :, cutoff_ib_ii:, :]
        outs[10, :, cutoff_ib_ii:] = np.maximum(sl[10], sl[8])
        outs[8, :, cutoff_ib_ii:] = np.minimum(sl[10], sl[8])
        outs[4, :, cutoff_ib_ii:] = np.maximum(sl[4], sl[2])
        outs[2, :, cutoff_ib_ii:] = np.minimum(sl[4], sl[2])

        sl = outs[:, :, :cutoff_ib_ii, :]
        outs[8, :, :cutoff_ib_ii] = np.maximum(sl[10], sl[8])
        outs[10, :, :cutoff_ib_ii] = np.minimum(sl[10], sl[8])
        outs[2, :, :cutoff_ib_ii] = np.maximum(sl[4], sl[2])
        outs[4, :, :cutoff_ib_ii] = np.minimum(sl[4], sl[2])

    cutoff_ii_iii = float("inf")
    for idx in range(len(argmax_ref)):
        total_ii = int(np.sum(argmax_ref[idx] == 4) + np.sum(argmax_ref[idx] == 10))
        total_iii = int(np.sum(argmax_ref[idx] == 3) + np.sum(argmax_ref[idx] == 9))
        check = abs(total_ii - total_iii)
        if check < cutoff_ii_iii and total_iii > 0 and total_ii > 0:
            cutoff_ii_iii = idx

    sl = outs[:, cutoff_ii_iii:, :, :]
    outs[10, cutoff_ii_iii:] = np.maximum(sl[10], sl[9])
    outs[9, cutoff_ii_iii:] = np.minimum(sl[10], sl[9])
    outs[4, cutoff_ii_iii:] = np.maximum(sl[4], sl[3])
    outs[3, cutoff_ii_iii:] = np.minimum(sl[4], sl[3])

    sl = outs[:, :cutoff_ii_iii, :, :]
    outs[9, :cutoff_ii_iii] = np.maximum(sl[10], sl[9])
    outs[10, :cutoff_ii_iii] = np.minimum(sl[10], sl[9])
    outs[3, :cutoff_ii_iii] = np.maximum(sl[4], sl[3])
    outs[4, :cutoff_ii_iii] = np.minimum(sl[4], sl[3])

    cutoff_iii_iv = float("inf")
    for idx in range(len(argmax_ref)):
        total_iv = int(np.sum(argmax_ref[idx] == 5) + np.sum(argmax_ref[idx] == 11))
        total_iii = int(np.sum(argmax_ref[idx] == 3) + np.sum(argmax_ref[idx] == 9))
        check = abs(total_iii - total_iv)
        if check < cutoff_iii_iv and total_iv > 0 and total_iii > 0:
            cutoff_iii_iv = idx

    sl = outs[:, :cutoff_iii_iv, :, :]
    outs[11, :cutoff_iii_iv] = np.maximum(sl[11], sl[9])
    outs[9, :cutoff_iii_iv] = np.minimum(sl[11], sl[9])
    outs[5, :cutoff_iii_iv] = np.maximum(sl[5], sl[3])
    outs[3, :cutoff_iii_iv] = np.minimum(sl[5], sl[3])

    sl = outs[:, cutoff_iii_iv:, :, :]
    outs[9, cutoff_iii_iv:] = np.maximum(sl[11], sl[9])
    outs[11, cutoff_iii_iv:] = np.minimum(sl[11], sl[9])
    outs[3, cutoff_iii_iv:] = np.maximum(sl[5], sl[3])
    outs[5, cutoff_iii_iv:] = np.minimum(sl[5], sl[3])

    return outs
