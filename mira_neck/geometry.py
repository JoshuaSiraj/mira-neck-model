"""Input validation, orientation and spacing helpers.

The network was trained on axial CT in LPS voxel order (what SimpleITK yields for a
standard head-first-supine DICOM series): array x increasing toward patient left,
y toward posterior, z toward superior. Inputs in any other voxel order (common for
NIfTI written in RAS order) are reoriented before inference and the masks are mapped
back onto the input grid afterwards, so outputs always keep the input geometry.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import SimpleITK as sitk

from mira_neck.constants import (
    CANONICAL_ORIENTATION,
    CROP_SIZE_XY,
    MIN_DEPTH_SLICES,
    TRAINING_SPACING_MM,
)

logger = logging.getLogger(__name__)


class InvalidInputError(ValueError):
    """Raised when an input volume cannot be segmented by this model."""


def validate_ct(image: sitk.Image) -> None:
    """Fail fast (before loading the model) on inputs the pipeline cannot handle.

    Checks: 3D single-component image, plausible Hounsfield-unit range, in-plane
    size of at least ``CROP_SIZE_XY`` pixels and a minimum number of slices. Warns
    (does not fail) when the voxel spacing is far from the training spacing.
    """
    if image.GetDimension() != 3:
        raise InvalidInputError(f"Expected a 3D CT volume, got a {image.GetDimension()}D image.")
    if image.GetNumberOfComponentsPerPixel() != 1:
        raise InvalidInputError(
            f"Expected a single-channel CT, got {image.GetNumberOfComponentsPerPixel()} components per voxel."
        )

    size_x, size_y, size_z = _canonical_size(image)
    if size_x < CROP_SIZE_XY or size_y < CROP_SIZE_XY:
        raise InvalidInputError(
            f"In-plane size {size_x}x{size_y} is smaller than the {CROP_SIZE_XY}x{CROP_SIZE_XY} "
            "field of view the model needs. Do not downsample the CT in-plane before calling mira-neck."
        )
    if size_z < MIN_DEPTH_SLICES:
        raise InvalidInputError(f"Only {size_z} slices; need at least {MIN_DEPTH_SLICES}.")

    stats = sitk.MinimumMaximumImageFilter()
    stats.Execute(image)
    hu_min, hu_max = stats.GetMinimum(), stats.GetMaximum()
    if hu_min > -500 or hu_max < 300:
        raise InvalidInputError(
            f"Intensity range [{hu_min:.0f}, {hu_max:.0f}] does not look like CT in Hounsfield units "
            "(expected air near -1000 and bone above +300). Apply RescaleSlope/Intercept or check the modality."
        )

    spacing = _canonical_spacing(image)
    in_plane = max(spacing[0], spacing[1])
    if not 0.6 <= in_plane <= 1.4 or not 1.0 <= spacing[2] <= 5.0:
        warnings.warn(
            f"Voxel spacing {tuple(round(s, 3) for s in spacing)} mm is far from the training spacing "
            f"{TRAINING_SPACING_MM} mm; consider resample_to_training_spacing=True / --resample.",
            stacklevel=2,
        )
    coverage_mm = size_z * spacing[2]
    if coverage_mm < 100:
        warnings.warn(
            f"Only {coverage_mm:.0f} mm of z-coverage; levels outside the scanned range will be missing "
            "and results near the ends are less reliable.",
            stacklevel=2,
        )


def orientation_code(image: sitk.Image) -> str:
    return sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(image.GetDirection())


def _canonical_size(image: sitk.Image) -> tuple[int, int, int]:
    return tuple(_permute_to_canonical(image, image.GetSize()))


def _canonical_spacing(image: sitk.Image) -> tuple[float, float, float]:
    return tuple(_permute_to_canonical(image, image.GetSpacing()))


def _permute_to_canonical(image: sitk.Image, values) -> list:
    """Reorder per-axis values (size/spacing) into canonical axis order without resampling."""
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    # Column j of the direction matrix is image axis j in physical space; pick the
    # physical axis (x/y/z) it is closest to.
    physical_axis_of_image_axis = np.argmax(np.abs(direction), axis=0)
    out = [None, None, None]
    for image_axis, physical_axis in enumerate(physical_axis_of_image_axis):
        out[physical_axis] = values[image_axis]
    if any(v is None for v in out):  # degenerate direction, fall back to storage order
        return list(values)
    return out


def to_canonical(image: sitk.Image) -> sitk.Image:
    """Permute/flip voxel axes into the training orientation (lossless, no interpolation)."""
    if orientation_code(image) == CANONICAL_ORIENTATION:
        return image
    logger.info("Reorienting input from %s to %s", orientation_code(image), CANONICAL_ORIENTATION)
    return sitk.DICOMOrient(image, CANONICAL_ORIENTATION)


def from_canonical(label_image: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Map a canonical-orientation label image back onto ``reference``'s voxel grid."""
    code = orientation_code(reference)
    if code != CANONICAL_ORIENTATION:
        label_image = sitk.DICOMOrient(label_image, code)
    if label_image.GetSize() != reference.GetSize():
        raise RuntimeError(
            f"Internal error: restored mask size {label_image.GetSize()} != input size {reference.GetSize()}"
        )
    # DICOMOrient only permutes/flips, so the grids coincide; copy exact metadata to
    # avoid floating-point drift in origin/direction.
    label_image.CopyInformation(reference)
    return label_image


def resample_image(
    image: sitk.Image,
    spacing: tuple[float, float, float],
    interpolator: int = sitk.sitkLinear,
) -> sitk.Image:
    """Resample ``image`` to ``spacing`` (mm), keeping origin and direction."""
    old_spacing = np.asarray(image.GetSpacing(), dtype=float)
    old_size = np.asarray(image.GetSize(), dtype=float)
    new_spacing = np.asarray(spacing, dtype=float)
    new_size = [max(int(round(s)), 1) for s in old_size * old_spacing / new_spacing]

    stats = sitk.MinimumMaximumImageFilter()
    stats.Execute(image)
    return sitk.Resample(
        image,
        new_size,
        sitk.Transform(),
        interpolator,
        image.GetOrigin(),
        tuple(new_spacing.tolist()),
        image.GetDirection(),
        stats.GetMinimum(),
        image.GetPixelID(),
    )


def resample_labels_to_reference(labels: sitk.Image, reference: sitk.Image) -> sitk.Image:
    """Nearest-neighbour resample a label map onto ``reference``'s grid."""
    return sitk.Resample(labels, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, labels.GetPixelID())
