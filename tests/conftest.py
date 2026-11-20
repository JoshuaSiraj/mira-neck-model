from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk
import torch
from torch import nn

from mira_neck import inference
from mira_neck.labels import NUM_CLASSES


def synthetic_ct(
    depth: int,
    size_xy: tuple[int, int] = (256, 256),
    spacing: tuple[float, float, float] = (1.2, 1.2, 3.0),
    origin: tuple[float, float, float] = (-150.0, -160.0, -400.0),
) -> sitk.Image:
    """Air-filled volume with an off-centre soft-tissue ellipse and a bony core (HU)."""
    width, height = size_xy
    zz, yy, xx = np.mgrid[:depth, :height, :width]
    body = ((xx - width * 0.55) / (width * 0.35)) ** 2 + ((yy - height * 0.5) / (height * 0.3)) ** 2 <= 1
    bone = ((xx - width * 0.55) / 10.0) ** 2 + ((yy - height * 0.6) / 10.0) ** 2 <= 1
    array = np.full((depth, height, width), -1000, dtype=np.int16)
    array[body] = 40
    array[bone] = 700
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    return image


class StubModel(nn.Module):
    """Predicts LEVEL_IB_RT (label 2) everywhere; laterality correction then splits RT/LT."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() < 5:
            x = x.unsqueeze(0)
        self.calls += 1
        out = torch.zeros((x.shape[0], NUM_CLASSES, *x.shape[2:]), dtype=x.dtype)
        out[:, 2] = 5.0
        return out


@pytest.fixture
def stub_model(monkeypatch) -> StubModel:
    model = StubModel()
    monkeypatch.setattr(inference, "_load_model_cached", lambda path, device: model)
    return model


def assert_same_geometry(image: sitk.Image, reference: sitk.Image) -> None:
    assert image.GetSize() == reference.GetSize()
    assert image.GetSpacing() == reference.GetSpacing()
    assert image.GetOrigin() == reference.GetOrigin()
    assert image.GetDirection() == reference.GetDirection()
