"""Neck-level segmentation inference."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from mira_neck.constants import (
    BUNDLED_WEIGHTS_DIR,
    CROP_SIZE_XY,
    DEFAULT_CHECKPOINT_NAME,
    UNET_FEATURE_MAPS,
)
from mira_neck.labels import NECK_LEVEL_LABELS, NUM_CLASSES
from mira_neck.masks import masks_from_hard_labels, masks_from_soft_channels
from mira_neck.model import UNet3D
from mira_neck.postprocess import (
    correct_laterality,
    correct_laterality_logits,
    enforce_level_contiguity,
)
from mira_neck.preprocess import (
    center_crop_xy,
    clip_hu,
    crop_depth,
    normalize_intensity,
    pad_depth,
)
from mira_neck.sliding_window import sliding_window_inference


def default_weights_path() -> Path:
    """Resolve checkpoint path (bundled weights unless ``MIRA_NECK_WEIGHTS`` is set)."""
    env_override = os.environ.get("MIRA_NECK_WEIGHTS")
    if env_override:
        return Path(env_override)

    return BUNDLED_WEIGHTS_DIR / DEFAULT_CHECKPOINT_NAME


def load_model(
    weights_path: str | os.PathLike[str] | None = None,
    device: torch.device | str | None = None,
) -> tuple[UNet3D, torch.device]:
    """Load the neck-level U-Net and move it to ``device``."""
    if device is None:
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    checkpoint_path = Path(weights_path) if weights_path else default_weights_path()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Neck-level weights not found: {checkpoint_path}")

    model = UNet3D(num_classes=NUM_CLASSES, f_maps=UNET_FEATURE_MAPS)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)

    model = model.float().to(torch_device)
    model.eval()

    return model, torch_device


def run_inference(
    image: sitk.Image,
    *,
    weights_path: str | os.PathLike[str] | None = None,
    center_of_mass: tuple[float, float, float] | None = None,
    debug: bool = False,
    return_mask: bool = False,
    enforce_ib_ii: bool = False,
    device: torch.device | str | None = None,
) -> dict[str, sitk.Image] | np.ndarray:
    """Segment neck levels from a CT volume.

    Args:
        image: Input CT as a SimpleITK image.
        weights_path: Optional path to ``necklevel.joe`` (or equivalent state dict).
        center_of_mass: Optional (z, y, x) center used for the XY crop.
        debug: If True, return soft channel maps after contiguity post-processing.
        return_mask: If True, return a numpy array instead of per-label SimpleITK images.
        enforce_ib_ii: Enable IB/II contiguity enforcement (legacy ``test`` flag).
        device: Torch device; defaults to CUDA when available.
    """
    model, torch_device = load_model(weights_path=weights_path, device=device)

    # --- volume in torch layout (1, D, H, W) ---
    ct_volume = torch.from_numpy(sitk.GetArrayFromImage(image)).unsqueeze(0)
    _, full_depth, full_height, full_width = ct_volume.size()

    # --- preprocessing (must match original MIRA training recipe) ---
    cropped_volume, crop_origin_yx = center_crop_xy(ct_volume, CROP_SIZE_XY, center_of_mass)
    cropped_volume = clip_hu(cropped_volume)
    cropped_volume = normalize_intensity(cropped_volume)

    network_input = torch.from_numpy(cropped_volume).to(torch_device).unsqueeze(0)
    network_input, depth_slice_range = crop_depth(network_input)
    network_input, _unused_pad_offsets = pad_depth(network_input)
    network_input = network_input.float()

    print("Starting sliding-window prediction")
    window_start = time.time()
    window_logits = sliding_window_inference(network_input, model, NUM_CLASSES)
    print(f"Sliding-window finished in {time.time() - window_start:.1f}s")

    # Average overlapping windows, then softmax across classes.
    class_logits = torch.mean(window_logits, dim=0)
    class_probabilities = torch.softmax(class_logits, dim=0)

    z_start, z_end = depth_slice_range
    y_start, x_start = crop_origin_yx

    if debug:
        # Full-volume soft logits for contiguity post-processing (legacy debug path).
        full_volume_logits = torch.zeros((NUM_CLASSES, full_depth, full_height, full_width))
        full_volume_logits[
            :,
            z_start:z_end,
            y_start : y_start + CROP_SIZE_XY,
            x_start : x_start + CROP_SIZE_XY,
        ] = class_probabilities.cpu()

        corrected_logits = correct_laterality_logits(full_volume_logits.numpy(), full_width)
        corrected_logits = enforce_level_contiguity(corrected_logits, include_ib_ii=enforce_ib_ii)

        if return_mask:
            return corrected_logits

        return masks_from_soft_channels(corrected_logits, image)

    hard_labels_crop = torch.argmax(class_probabilities, dim=0)
    full_volume_labels = torch.zeros((full_depth, full_height, full_width))
    full_volume_labels[
        z_start:z_end,
        y_start : y_start + CROP_SIZE_XY,
        x_start : x_start + CROP_SIZE_XY,
    ] = hard_labels_crop.cpu()

    # Fix swapped left/right labels using the original patient-centric convention.
    corrected_label_map = correct_laterality(full_volume_labels.numpy(), full_width)

    if return_mask:
        return corrected_label_map

    return masks_from_hard_labels(corrected_label_map, image)
