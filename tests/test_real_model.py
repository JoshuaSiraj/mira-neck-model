"""End-to-end with the bundled weights (slow on CPU; run with ``pytest -m slow``)."""

from __future__ import annotations

import pytest

from conftest import assert_same_geometry, synthetic_ct
from mira_neck import run_inference


@pytest.mark.slow
def test_short_volume_with_real_weights():
    image = synthetic_ct(60)
    masks = run_inference(image, device="cpu", fast=True)
    for mask in masks.values():
        assert_same_geometry(mask, image)
