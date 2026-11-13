"""Read/write helpers for SimpleITK volumes."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from mira_neck.labels import NECK_LEVEL_LABELS


def read_dicom_series(
    path: str | os.PathLike[str],
    series_id: str | None = None,
) -> sitk.Image:
    """Read a DICOM CT series directory as a SimpleITK image.

    Parameters
    ----------
    path:
        Path to a directory containing the DICOM series.
    series_id:
        SeriesInstanceUID to load when multiple series are present. If omitted
        and multiple series exist, the first series found is loaded.
    """
    directory = str(path)
    reader = sitk.ImageSeriesReader()

    if series_id is None:
        available_series = reader.GetGDCMSeriesIDs(directory)
        if not available_series:
            raise FileNotFoundError(f"No DICOM series found in {directory}")
        series_id = available_series[0]

    dicom_file_names = reader.GetGDCMSeriesFileNames(directory, seriesID=series_id)
    if not dicom_file_names:
        raise FileNotFoundError(f"No DICOM files found for series {series_id!r} in {directory}")

    reader.SetFileNames(dicom_file_names)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()

    return reader.Execute()


def read_image(
    path: str | os.PathLike[str],
    series_id: str | None = None,
) -> sitk.Image:
    """Load a CT from a file (NRRD/NIfTI/…) or a DICOM series directory."""
    input_path = Path(path)

    if input_path.is_dir():
        return read_dicom_series(input_path, series_id=series_id)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    return sitk.ReadImage(str(input_path))


def save_label_masks(
    masks: dict[str, sitk.Image],
    output_dir: str | os.PathLike[str],
    *,
    also_write_combined: bool = True,
) -> None:
    """Write per-label NIfTI masks (and optionally a combined labelmap)."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    combined_labelmap: np.ndarray | None = None

    for label_id, level_name in enumerate(NECK_LEVEL_LABELS, start=1):
        if level_name not in masks:
            continue

        level_image = masks[level_name]
        per_level_path = output_path / f"{level_name}.nii.gz"
        sitk.WriteImage(level_image, str(per_level_path), useCompression=True)

        if not also_write_combined:
            continue

        level_array = sitk.GetArrayFromImage(level_image)
        if combined_labelmap is None:
            combined_labelmap = np.zeros_like(level_array, dtype=np.uint8)

        # Later levels overwrite overlapping voxels (same behaviour as original MIRA export).
        combined_labelmap[level_array > 0] = label_id

    if also_write_combined and combined_labelmap is not None:
        reference_geometry = next(iter(masks.values()))
        combined_image = sitk.GetImageFromArray(combined_labelmap)
        combined_image.CopyInformation(reference_geometry)

        combined_path = output_path / "NECK_LEVELS.nii.gz"
        sitk.WriteImage(combined_image, str(combined_path), useCompression=True)
