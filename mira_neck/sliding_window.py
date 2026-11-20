"""Sliding-window inference over a 3D volume."""

from __future__ import annotations

import torch
from torch import nn
from tqdm import tqdm


def sliding_window_inference(
    image: torch.Tensor,
    model: nn.Module,
    num_classes: int,
    window_size: tuple[int, int, int, int] = (1, 112, 176, 176),
    batch: bool = False,
    aggressive: bool = False,
    show_progress: bool = True,
    fast: bool = False,
) -> torch.Tensor:
    """Run overlapping window inference and average logits.

    Args:
        image: Tensor shaped (C, D, H, W) or (B, C, D, H, W).
        model: Segmentation network returning logits.
        num_classes: Number of output channels.
        window_size: (C, D, H, W) patch size expected by the model.
        batch: If True, keep the batch dimension when calling the model.
        aggressive: Use a denser set of window positions.
        show_progress: Show a tqdm progress bar over window positions.
        fast: Drop the middle depth window when the first and last windows already
            cover the whole depth (volumes up to 2x the patch depth). About 1/3 fewer
            forward passes; changes results slightly in the overlap region.
    """
    if image.dim() < 5:
        image = image.unsqueeze(0)

    channels_per_window, depth_patch, height_patch, width_patch = window_size
    _, _, volume_depth, volume_height, volume_width = image.shape

    if aggressive:
        # More windows → smoother blending at the cost of runtime.
        depth_ranges = [
            (0, depth_patch),
            (volume_depth // 4, volume_depth // 4 + depth_patch),
            (volume_depth - volume_depth // 4 - depth_patch, volume_depth - volume_depth // 4),
            (volume_depth - depth_patch, volume_depth),
        ]
        height_ranges = [
            (0, height_patch),
            (volume_height - height_patch, volume_height),
            (volume_height // 12, volume_height // 12 + height_patch),
            (volume_height // 6, volume_height // 6 + height_patch),
            (volume_height - volume_height // 4 - height_patch, volume_height - volume_height // 4),
            (volume_height - volume_height // 6 - height_patch, volume_height - volume_height // 6),
        ]
        width_ranges = [
            (0, width_patch),
            (volume_width - width_patch, volume_width),
            (volume_width // 12, volume_width // 12 + width_patch),
            (volume_width // 4, volume_width // 4 + width_patch),
            (volume_width // 6, volume_width // 6 + width_patch),
            (volume_width - volume_width // 4 - width_patch, volume_width - volume_width // 4),
            (volume_width - volume_width // 6 - width_patch, volume_width - volume_width // 6),
            (volume_width - volume_width // 12 - width_patch, volume_width - volume_width // 12),
        ]
    else:
        depth_ranges = [
            (0, depth_patch),
            (volume_depth // 2 - depth_patch // 2, volume_depth // 2 + depth_patch // 2),
            (volume_depth - depth_patch, volume_depth),
        ]
        if fast and volume_depth <= 2 * depth_patch:
            depth_ranges = [depth_ranges[0], depth_ranges[2]]
        height_ranges = [(0, height_patch), (volume_height - height_patch, volume_height)]
        width_ranges = [(0, width_patch), (volume_width - width_patch, volume_width)]

    # Identical positions (e.g. all three depth windows when depth == patch depth)
    # contribute the same logits to an average, so evaluating them once is exact.
    window_positions = list(
        dict.fromkeys(
            (z0, z1, y0, y1, x0, x1)
            for z0, z1 in depth_ranges
            for y0, y1 in height_ranges
            for x0, x1 in width_ranges
        )
    )

    logits_sum = torch.zeros(
        (channels_per_window, num_classes, volume_depth, volume_height, volume_width),
        device=image.device,
    )
    # One channel is enough: every class gets the same count at a given voxel.
    overlap_counts = torch.zeros(
        (1, 1, volume_depth, volume_height, volume_width), device=image.device
    )

    progress = tqdm(window_positions, desc="Sliding window", unit="win", disable=not show_progress)

    with torch.inference_mode():
        for z_start, z_end, y_start, y_end, x_start, x_end in progress:
            if batch:
                patch = image[:, :, z_start:z_end, y_start:y_end, x_start:x_end]
                patch_shape_ok = patch[0].shape == window_size
            else:
                patch = image[:, :, z_start:z_end, y_start:y_end, x_start:x_end][0]
                patch_shape_ok = patch.shape == window_size

            # Edge windows can be smaller than the training patch — skip them.
            if not patch_shape_ok:
                progress.set_postfix_str("skip")
                continue

            patch_logits = model(patch.to(image.device))
            logits_sum[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += patch_logits
            overlap_counts[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += 1
            del patch_logits
            progress.set_postfix_str("ok")

    if not torch.all(overlap_counts > 0):
        raise RuntimeError(
            "Sliding window left voxels uncovered; the cropped volume is smaller than the "
            f"{window_size[1:]} network patch."
        )

    return logits_sum.div_(overlap_counts)
