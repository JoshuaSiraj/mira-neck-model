#!/usr/bin/env python3
"""Compare hard-label inference output against a saved baseline mask."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mira_neck.inference import run_inference
from mira_neck.labels import NECK_LEVEL_LABELS


def dice_coefficient(reference: np.ndarray, candidate: np.ndarray, label_id: int) -> float:
    reference_mask = reference == label_id
    candidate_mask = candidate == label_id
    intersection = np.logical_and(reference_mask, candidate_mask).sum()
    denominator = reference_mask.sum() + candidate_mask.sum()

    if denominator == 0:
        return 1.0

    return float(2 * intersection / denominator)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ct",
        type=Path,
        default=ROOT / "data/compare/input/RADCURE-0006_CT.nrrd",
        help="Input CT (NRRD/NIfTI)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "data/compare/old_out/hard_mask.npy",
        help="Baseline hard label map (.npy)",
    )
    parser.add_argument("--device", default=None, help="Torch device (cuda/cpu)")
    args = parser.parse_args()

    baseline = np.load(args.baseline)
    ct_image = sitk.ReadImage(str(args.ct))

    prediction = run_inference(ct_image, return_mask=True, device=args.device)
    if not isinstance(prediction, np.ndarray):
        raise TypeError("Expected numpy label map from return_mask=True")

    print(f"shapes  baseline={baseline.shape}  current={prediction.shape}")
    print(f"identical {np.array_equal(baseline, prediction)}")

    print(f"\n{'label':<16} {'id':>3} {'dice':>8}")
    print("-" * 32)
    dice_scores: list[float] = []

    for label_id, level_name in enumerate(NECK_LEVEL_LABELS, start=1):
        score = dice_coefficient(baseline, prediction, label_id)
        dice_scores.append(score)
        print(f"{level_name:<16} {label_id:>3} {score:>8.6f}")

    print("-" * 32)
    print(f"{'mean dice':<16} {'':>3} {np.mean(dice_scores):>8.6f}")


if __name__ == "__main__":
    main()
