"""Output geometry, short volumes, orientation and input validation."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk

from conftest import assert_same_geometry, synthetic_ct
from mira_neck import cli, run_inference, save_label_masks
from mira_neck.geometry import InvalidInputError
from mira_neck.labels import NECK_LEVEL_LABELS


def test_run_inference_reuses_a_loaded_model(stub_model, monkeypatch):
    """A caller that already loaded the network must not read the checkpoint again."""

    def _must_not_load(*_args, **_kwargs):
        raise AssertionError("load_model was called even though model= was passed")

    monkeypatch.setattr("mira_neck.inference.load_model", _must_not_load)
    image = synthetic_ct(20)
    masks = run_inference(image, model=stub_model, device="cpu")
    assert_same_geometry(masks["LEVEL_IB_RT"], image)
    assert sitk.GetArrayViewFromImage(masks["LEVEL_IB_RT"]).any()


@pytest.mark.parametrize("depth", [20, 60, 111, 112, 140, 170, 190])
def test_output_masks_match_input_grid(stub_model, tmp_path, depth):
    """Covers padding (<112), no crop/pad, and both crop_depth branches (>=165, >=180)."""
    image = synthetic_ct(depth)
    masks = run_inference(image, device="cpu")

    assert set(masks) == set(NECK_LEVEL_LABELS)
    for mask in masks.values():
        assert_same_geometry(mask, image)

    save_label_masks(masks, tmp_path)
    combined = sitk.ReadImage(str(tmp_path / "NECK_LEVELS.nii.gz"))
    assert combined.GetSize() == image.GetSize()
    np.testing.assert_allclose(combined.GetSpacing(), image.GetSpacing(), rtol=1e-6)
    np.testing.assert_allclose(combined.GetOrigin(), image.GetOrigin(), atol=1e-4)
    assert sitk.GetArrayViewFromImage(masks["LEVEL_IB_RT"]).any()


def test_short_volume_predicts_every_slice(stub_model):
    image = synthetic_ct(60)
    labels = run_inference(image, device="cpu", return_mask=True)
    assert labels.shape == (60, 256, 256)
    # Padding must be stripped, not pasted shifted: every input slice gets labels.
    assert all(labels[z].any() for z in range(60))


def test_reoriented_input_gives_physically_identical_masks(stub_model):
    """A RAS/inferior-ordered NIfTI must not swap left/right or head/feet."""
    lps = synthetic_ct(80)
    flipped = sitk.DICOMOrient(lps, "RAI")
    assert flipped.GetDirection() != lps.GetDirection()

    lps_labels = run_inference(lps, device="cpu", return_mask=True)
    flipped_masks = run_inference(flipped, device="cpu")
    for mask in flipped_masks.values():
        assert_same_geometry(mask, flipped)

    combined = sitk.GetImageFromArray(
        sum(sitk.GetArrayFromImage(m) for m in flipped_masks.values()).astype(np.uint8)
    )
    combined.CopyInformation(flipped)
    back_to_lps = sitk.GetArrayFromImage(sitk.DICOMOrient(combined, "LPS"))
    np.testing.assert_array_equal(back_to_lps, lps_labels)

    # Patient right (label 2, *_RT) lies at smaller physical x than patient left (label 8).
    rt_index = np.argwhere(sitk.GetArrayFromImage(flipped_masks["LEVEL_IB_RT"]) > 0)[0][::-1]
    lt_index = np.argwhere(sitk.GetArrayFromImage(flipped_masks["LEVEL_IB_LT"]) > 0)[0][::-1]
    rt_x = flipped.TransformIndexToPhysicalPoint([int(i) for i in rt_index])[0]
    lt_x = flipped.TransformIndexToPhysicalPoint([int(i) for i in lt_index])[0]
    assert rt_x < lt_x


def test_resampled_path_keeps_input_geometry(stub_model):
    image = synthetic_ct(50, size_xy=(300, 280), spacing=(0.8, 0.8, 2.0))
    masks = run_inference(image, device="cpu", resample_to_training_spacing=True)
    for mask in masks.values():
        assert_same_geometry(mask, image)


def test_off_centre_body_near_edge_is_clamped(stub_model):
    image = synthetic_ct(40, size_xy=(240, 240))  # body centred at 0.55 * width
    labels = run_inference(image, device="cpu", center_of_mass=(20, 120, 235), return_mask=True)
    assert labels.shape == (40, 240, 240)


@pytest.mark.parametrize(
    ("image", "message"),
    [
        (sitk.Image([256, 256], sitk.sitkInt16), "3D"),
        (synthetic_ct(40, size_xy=(200, 256)), "224"),
        (sitk.Cast(sitk.GetImageFromArray(np.random.randint(0, 4095, (40, 256, 256))), sitk.sitkInt16), "Hounsfield"),
        (synthetic_ct(4), "slices"),
    ],
)
def test_invalid_inputs_fail_fast(monkeypatch, image, message):
    from mira_neck import inference

    def _must_not_load(*_args, **_kwargs):
        raise AssertionError("model loaded before validation")

    monkeypatch.setattr(inference, "_load_model_cached", _must_not_load)
    with pytest.raises(InvalidInputError, match=message):
        run_inference(image, device="cpu")


def test_cli_reports_invalid_input_cleanly(tmp_path, capsys):
    path = tmp_path / "small.nii.gz"
    sitk.WriteImage(synthetic_ct(40, size_xy=(128, 128)), str(path))
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--input-image", str(path), "--output-dir", str(tmp_path / "out"), "--device", "cpu"])
    assert excinfo.value.code == 2
    assert "224" in capsys.readouterr().err
