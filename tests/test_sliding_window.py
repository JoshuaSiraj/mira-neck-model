from __future__ import annotations

import pytest
import torch

from conftest import StubModel
from mira_neck.labels import NUM_CLASSES
from mira_neck.sliding_window import sliding_window_inference


@pytest.mark.parametrize(
    ("depth", "fast", "expected_calls"),
    [
        (112, False, 4),  # three identical depth windows collapse to one
        (120, False, 12),
        (120, True, 8),
        (230, True, 12),  # too deep to drop the middle window
    ],
)
def test_window_positions(depth, fast, expected_calls):
    model = StubModel()
    image = torch.zeros((1, depth, 224, 224))
    out = sliding_window_inference(image, model, NUM_CLASSES, show_progress=False, fast=fast)
    assert model.calls == expected_calls
    assert out.shape == (1, NUM_CLASSES, depth, 224, 224)
    assert torch.isfinite(out).all()


def test_uncovered_voxels_raise():
    with pytest.raises(RuntimeError, match="uncovered"):
        sliding_window_inference(torch.zeros((1, 112, 150, 224)), StubModel(), NUM_CLASSES, show_progress=False)
