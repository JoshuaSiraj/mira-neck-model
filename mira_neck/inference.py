"""Neck-level segmentation inference."""

from __future__ import annotations

import functools
import logging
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
    MIN_NETWORK_DEPTH,
    SLIDING_WINDOW_SHAPE,
    TRAINING_SPACING_MM,
    UNET_FEATURE_MAPS,
)
from mira_neck.geometry import (
    from_canonical,
    resample_image,
    resample_labels_to_reference,
    to_canonical,
    validate_ct,
)
from mira_neck.labels import NUM_CLASSES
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

logger = logging.getLogger(__name__)

def default_weights_path() -> Path:
    """Resolve checkpoint path (bundled weights unless ``MIRA_NECK_WEIGHTS`` is set)."""
    env_override = os.environ.get("MIRA_NECK_WEIGHTS")
    if env_override:
        return Path(env_override)

    return BUNDLED_WEIGHTS_DIR / DEFAULT_CHECKPOINT_NAME


def _resolve_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_model(
    weights_path: str | os.PathLike[str] | None = None,
    device: torch.device | str | None = None,
) -> tuple[UNet3D, torch.device]:
    """Load the neck-level U-Net and move it to ``device`` (cached per path/device)."""
    torch_device = _resolve_device(device)
    checkpoint_path = Path(weights_path) if weights_path else default_weights_path()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Neck-level weights not found: {checkpoint_path}")
    return _load_model_cached(str(checkpoint_path.resolve()), str(torch_device)), torch_device


@functools.lru_cache(maxsize=2)
def _load_model_cached(checkpoint_path: str, device: str) -> UNet3D:
    model = UNet3D(num_classes=NUM_CLASSES, f_maps=UNET_FEATURE_MAPS)
    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model = model.float().to(torch.device(device))
    model.eval()
    return model


def configure_cpu_threads(num_threads: int | None = None) -> int:
    """Set torch intra-op threads to what this process may actually use.

    Torch defaults to the host's physical core count, which oversubscribes CPUs
    inside containers / cgroups / taskset. An explicit ``num_threads`` or
    ``OMP_NUM_THREADS`` always wins.
    """
    if num_threads is None and os.environ.get("OMP_NUM_THREADS"):
        return torch.get_num_threads()
    if num_threads is None:
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        try:  # cgroup v2 CPU quota, e.g. docker --cpus / k8s limits
            quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
            if quota != "max":
                available = min(available, max(1, int(int(quota) / int(period))))
        except (OSError, ValueError):
            pass
        num_threads = min(torch.get_num_threads(), available)
    torch.set_num_threads(max(1, num_threads))
    return torch.get_num_threads()


def run_inference(
    image: sitk.Image,
    *,
    weights_path: str | os.PathLike[str] | None = None,
    center_of_mass: tuple[float, float, float] | None = None,
    debug: bool = False,
    return_mask: bool = False,
    enforce_ib_ii: bool = False,
    device: torch.device | str | None = None,
    model: torch.nn.Module | None = None,
    resample_to_training_spacing: bool = False,
    fast: bool = False,
    num_threads: int | None = None,
) -> dict[str, sitk.Image] | np.ndarray:
    """Segment neck levels from a CT volume.

    Output masks always share the input image's size, spacing, origin and direction.

    Args:
        image: Input CT (Hounsfield units) as a SimpleITK image.
        weights_path: Optional path to ``necklevel.joe`` (or equivalent state dict).
        center_of_mass: Optional (z, y, x) voxel center used for the XY crop, in the
            canonical (LPS) voxel grid the network sees.
        debug: If True, return soft channel maps after contiguity post-processing.
        return_mask: If True, return a numpy array (z, y, x, on the input grid for the
            hard-label path) instead of per-label SimpleITK images.
        enforce_ib_ii: Enable IB/II contiguity enforcement (legacy ``test`` flag).
        device: Torch device; defaults to CUDA when available.
        model: Already-loaded network. When given, the checkpoint is not read again
            (``weights_path`` is ignored). ``device`` still selects where the volume
            is staged; leave it unset to use the device the module already lives on.
        resample_to_training_spacing: Resample the CT to the training spacing
            (``TRAINING_SPACING_MM``) before inference and map labels back with
            nearest-neighbour interpolation. Off by default (native grid).
        fast: Fewer sliding-window positions (see ``sliding_window_inference``).
        num_threads: CPU threads for torch (default: what the process may use).
    """
    if debug and resample_to_training_spacing:
        raise ValueError("debug soft maps are not supported together with resample_to_training_spacing")

    validate_ct(image)

    torch_device = _resolve_device(device)
    if model is not None and device is None:
        try:
            torch_device = next(model.parameters()).device
        except StopIteration:
            pass
    if torch_device.type == "cpu":
        logger.info("Using %d CPU threads", configure_cpu_threads(num_threads))
    if model is None:
        model, torch_device = load_model(weights_path=weights_path, device=torch_device)

    # --- geometry: canonical orientation (lossless) and optional resampling ---
    network_image = to_canonical(image)
    canonical_reference = network_image
    if resample_to_training_spacing:
        network_image = resample_image(network_image, TRAINING_SPACING_MM)
        logger.info("Resampled to %s mm, size %s", TRAINING_SPACING_MM, network_image.GetSize())

    # --- volume in torch layout (1, D, H, W) ---
    ct_volume = torch.from_numpy(sitk.GetArrayFromImage(network_image)).unsqueeze(0)
    _, full_depth, full_height, full_width = ct_volume.size()

    # --- preprocessing (must match original MIRA training recipe) ---
    cropped_volume, crop_origin_yx = center_crop_xy(ct_volume, CROP_SIZE_XY, center_of_mass)
    del ct_volume
    # float64 normalisation (as in the original recipe), cast once to float32.
    cropped_volume = normalize_intensity(clip_hu(cropped_volume)).astype(np.float32)

    network_input = torch.from_numpy(cropped_volume).to(torch_device).unsqueeze(0)
    network_input, depth_slice_range = crop_depth(network_input)
    network_input, (pad_before, pad_after) = pad_depth(network_input, MIN_NETWORK_DEPTH)
    network_input = network_input.float()

    logger.info("Sliding-window prediction on %s", tuple(network_input.shape[1:]))
    window_start = time.time()
    window_logits = sliding_window_inference(
        network_input,
        model,
        NUM_CLASSES,
        window_size=SLIDING_WINDOW_SHAPE,
        fast=fast,
        show_progress=logger.isEnabledFor(logging.INFO),
    )
    del network_input
    logger.info("Sliding-window finished in %.1fs", time.time() - window_start)

    # Average over the window batch dimension, then drop any z padding so the
    # prediction lines up with the depth-cropped input slices.
    class_logits = window_logits.mean(dim=0)
    del window_logits
    if pad_before is not None:
        class_logits = class_logits[:, pad_before : class_logits.shape[1] - pad_after]

    z_start, z_end = depth_slice_range
    y_start, x_start = crop_origin_yx
    crop_slices = (
        slice(z_start, z_end),
        slice(y_start, y_start + CROP_SIZE_XY),
        slice(x_start, x_start + CROP_SIZE_XY),
    )

    if debug:
        class_probabilities = torch.softmax(class_logits, dim=0)
        # Full-volume soft logits for contiguity post-processing (legacy debug path).
        full_volume_logits = np.zeros((NUM_CLASSES, full_depth, full_height, full_width), dtype=np.float32)
        full_volume_logits[(slice(None), *crop_slices)] = class_probabilities.cpu().numpy()
        del class_probabilities, class_logits

        corrected_logits = correct_laterality_logits(full_volume_logits, full_width)
        corrected_logits = enforce_level_contiguity(corrected_logits, include_ib_ii=enforce_ib_ii)

        if network_image is not image:  # input was reoriented
            corrected_logits = np.stack(
                [
                    sitk.GetArrayFromImage(from_canonical(_with_geometry(channel, network_image), image))
                    for channel in corrected_logits
                ]
            )
        if return_mask:
            return corrected_logits
        return masks_from_soft_channels(corrected_logits, image)

    # argmax(softmax(x)) == argmax(x): skip the softmax on the hard-label path.
    hard_labels_crop = torch.argmax(class_logits, dim=0).to(torch.uint8).cpu().numpy()
    del class_logits
    full_volume_labels = np.zeros((full_depth, full_height, full_width), dtype=np.uint8)
    full_volume_labels[crop_slices] = hard_labels_crop

    # Fix swapped left/right labels using the original patient-centric convention.
    corrected_label_map = correct_laterality(full_volume_labels, full_width)

    label_image = _with_geometry(corrected_label_map, network_image)
    if resample_to_training_spacing:
        label_image = resample_labels_to_reference(label_image, canonical_reference)
    label_image = from_canonical(label_image, image)
    corrected_label_map = sitk.GetArrayFromImage(label_image)

    if return_mask:
        return corrected_label_map

    return masks_from_hard_labels(corrected_label_map, image)


def _with_geometry(array: np.ndarray, reference: sitk.Image) -> sitk.Image:
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(reference)
    return out
