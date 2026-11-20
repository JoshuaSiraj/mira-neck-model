"""Command-line entry point for neck-level inference."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from mira_neck.constants import CROP_SIZE_XY, TRAINING_SPACING_MM
from mira_neck.geometry import InvalidInputError
from mira_neck.inference import run_inference
from mira_neck.io import read_image, save_label_masks

INPUT_REQUIREMENTS = f"""\
input requirements:
  - 3D CT in Hounsfield units (air ~ -1000), any voxel orientation
    (reoriented internally; masks are written on the input grid).
  - In-plane size of at least {CROP_SIZE_XY}x{CROP_SIZE_XY} voxels. The model sees a
    {CROP_SIZE_XY}x{CROP_SIZE_XY} crop around the body, so in-plane spacing should be
    close to the training spacing of {TRAINING_SPACING_MM[0]:g} mm (0.6-1.4 mm works).
  - Slice thickness: trained at {TRAINING_SPACING_MM[2]:g} mm; 1-5 mm accepted.
  - z-coverage: skull base to clavicles (about 150-250 mm) gives full levels;
    shorter scans run but levels outside the scan are missing.

outputs (in --output-dir):
  LEVEL_*.nii.gz (one per level, voxel value = label id) and NECK_LEVELS.nii.gz.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segment cervical lymph-node levels from a head-and-neck CT.",
        epilog=INPUT_REQUIREMENTS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--input-image",
        required=True,
        help="Path to input CT file (NRRD/NIfTI/…) or a DICOM series directory",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for per-level NIfTI masks (.nii.gz)",
    )
    parser.add_argument(
        "--series-id",
        default=None,
        help="DICOM SeriesInstanceUID when --input-image is a directory with multiple series",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Optional path to necklevel.joe (defaults to bundled mira_neck/weights/)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write soft channel maps after contiguity post-processing",
    )
    parser.add_argument(
        "--enforce-ib-ii",
        action="store_true",
        help="Also enforce IB/II contiguity (legacy test-mode behaviour)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device, e.g. cuda or cpu (default: auto)",
    )
    parser.add_argument(
        "--resample",
        action="store_true",
        help=f"Resample to the training spacing {TRAINING_SPACING_MM} mm before inference "
        "(masks are mapped back to the input grid)",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fewer sliding-window positions (~1/3 less compute, slightly different results)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU threads (default: CPUs available to this process / container)",
    )
    parser.add_argument("--quiet", action="store_true", help="Only log warnings and errors")

    return parser


def main(argv: list[str] | None = None) -> None:
    """Run neck-level segmentation from the command line.

    Registered as the ``mira-neck`` console script in ``pyproject.toml``
    (``[project.scripts]``). Parses ``argv`` (or ``sys.argv`` when ``None``),
    loads the CT, runs inference, and writes masks under ``--output-dir``.

    Args:
        argv: Optional argument list for testing; defaults to process CLI args.
    """
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        ct_image = read_image(args.input_image, series_id=args.series_id)
        level_masks = run_inference(
            ct_image,
            weights_path=args.weights,
            debug=args.debug,
            enforce_ib_ii=args.enforce_ib_ii,
            device=args.device,
            resample_to_training_spacing=args.resample,
            fast=args.fast,
            num_threads=args.threads,
        )
    except (InvalidInputError, FileNotFoundError) as exc:
        print(f"mira-neck: error: {exc}", file=sys.stderr)
        sys.exit(2)
    if not isinstance(level_masks, dict):
        raise TypeError("CLI expects SimpleITK mask outputs; disable return_mask")

    save_label_masks(level_masks, output_dir)
    print(f"Wrote {len(level_masks)} neck-level masks to {output_dir}")


if __name__ == "__main__":
    main()
