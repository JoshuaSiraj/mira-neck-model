"""Command-line entry point for neck-level inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from mira_neck.inference import run_inference
from mira_neck.io import read_image, save_label_masks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segment cervical lymph-node levels from a head-and-neck CT."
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
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ct_image = read_image(args.input_image, series_id=args.series_id)

    level_masks = run_inference(
        ct_image,
        weights_path=args.weights,
        debug=args.debug,
        enforce_ib_ii=args.enforce_ib_ii,
        device=args.device,
    )
    if not isinstance(level_masks, dict):
        raise TypeError("CLI expects SimpleITK mask outputs; disable return_mask")

    save_label_masks(level_masks, output_dir)
    print(f"Wrote {len(level_masks)} neck-level masks to {output_dir}")


if __name__ == "__main__":
    main()
