"""High-level helpers for installed library use."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import SimpleITK as sitk

from mira_neck.inference import run_inference
from mira_neck.io import read_image, save_label_masks


def segment_ct(
    input_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
    *,
    series_id: str | None = None,
    **infer_kwargs: Any,
) -> dict[str, sitk.Image]:
    """Segment neck levels from a CT path (primary library entry point).

    Loads the volume with SimpleITK, runs the bundled 3D U-Net via
    :func:`mira_neck.inference.run_inference`, and optionally writes NIfTI
    outputs compatible with the ``mira-neck`` CLI.

    Args:
        input_path: File (NRRD, NIfTI, …) or directory containing a DICOM CT series.
        output_dir: When provided, writes one binary mask per level (``.nii.gz``)
            and a combined ``NECK_LEVELS.nii.gz`` label map.
        series_id: ``SeriesInstanceUID`` to select when ``input_path`` is a DICOM
            directory with multiple series.
        **infer_kwargs: Keyword arguments forwarded to ``run_inference`` (e.g.
            ``weights_path``, ``device``, ``model``, ``debug``, ``enforce_ib_ii``,
            ``center_of_mass``, ``resample_to_training_spacing``, ``fast``,
            ``num_threads``).

    Returns:
        Dict mapping level names (e.g. ``"LEVEL_II_RT"``) to binary SimpleITK images.

    Raises:
        FileNotFoundError: If the input path or weights file cannot be found.
        mira_neck.geometry.InvalidInputError: If the CT fails input validation
            (not 3D, not HU, smaller than the 224x224 field of view, ...).
        TypeError: If inference returns something other than per-label masks.
    """
    ct_image = read_image(input_path, series_id=series_id)
    level_masks = run_inference(ct_image, **infer_kwargs)

    if not isinstance(level_masks, dict):
        raise TypeError("segment_ct expects per-label SimpleITK masks from run_inference")

    if output_dir is not None:
        save_label_masks(level_masks, Path(output_dir))

    return level_masks
