"""MCP tool behaviour on synthetic NIfTI, plus a stdio tool-listing check.

The full-model case is opt-in: it runs the real network on CPU.

    MIRA_NECK_MCP_SLOW=1 MIRA_NECK_MCP_CT=/path/to/CT.nii.gz \\
        pytest -m slow tests/test_mcp_server.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from mira_neck.labels import NECK_LEVEL_LABELS
from mira_neck.mcp_server import PROVENANCE_NAME, levels_of_structure, segment_neck_levels
from mcp.server.mcpserver.exceptions import ToolError

LEVEL_II_RT = NECK_LEVEL_LABELS.index("LEVEL_II_RT") + 1
LEVEL_III_RT = NECK_LEVEL_LABELS.index("LEVEL_III_RT") + 1
LEVEL_II_LT = NECK_LEVEL_LABELS.index("LEVEL_II_LT") + 1


def _write(array: np.ndarray, path: Path, spacing: tuple[float, float, float], origin=(0.0, 0.0, 0.0)) -> None:
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    sitk.WriteImage(image, str(path), useCompression=True)


def test_levels_of_structure_known_percentages(tmp_path: Path):
    """10 structure voxels of 1 mL: 8 in II-RT, 1 in III-RT, 1 outside the levels."""
    labels = np.zeros((1, 1, 10), dtype=np.uint8)
    labels[0, 0, 0:8] = LEVEL_II_RT
    labels[0, 0, 8] = LEVEL_III_RT
    structure = np.ones((1, 1, 10), dtype=np.uint8)

    label_path = tmp_path / "NECK_LEVELS.nii.gz"
    mask_path = tmp_path / "GTVn.nii.gz"
    _write(labels, label_path, (10.0, 10.0, 10.0))
    _write(structure, mask_path, (10.0, 10.0, 10.0))

    result = levels_of_structure(str(label_path), str(mask_path))

    assert result["structure_volume_ml"] == 10.0
    assert result["outside_percent"] == 10.0
    assert list(result["levels"]) == ["LEVEL_II_RT", "LEVEL_III_RT"]
    assert result["levels"]["LEVEL_II_RT"] == {"volume_ml": 8.0, "percent": 80.0}
    assert result["levels"]["LEVEL_III_RT"] == {"volume_ml": 1.0, "percent": 10.0}
    assert result["centroid_level"] == "LEVEL_II_RT"
    assert result["summary"] == "GTVn 10.00 mL: LEVEL_II_RT 80.0%, LEVEL_III_RT 10.0%, outside levels 10.0%"
    assert "model" not in result
    assert "version" not in result
    assert "weights_sha256" not in result


def test_levels_of_structure_reports_provenance_when_present(tmp_path: Path):
    labels = np.full((1, 1, 4), LEVEL_II_RT, dtype=np.uint8)
    structure = np.ones((1, 1, 4), dtype=np.uint8)
    label_path = tmp_path / "NECK_LEVELS.nii.gz"
    _write(labels, label_path, (1.0, 1.0, 1.0))
    _write(structure, tmp_path / "node.nii.gz", (1.0, 1.0, 1.0))
    (tmp_path / PROVENANCE_NAME).write_text(
        '{"model": "mira-neck", "version": "0.1.1", "weights_sha256": "abc"}\n'
    )

    result = levels_of_structure(str(label_path), str(tmp_path / "node.nii.gz"))

    assert result["model"] == "mira-neck"
    assert result["version"] == "0.1.1"
    assert result["weights_sha256"] == "abc"


def test_levels_of_structure_resamples_a_different_grid(tmp_path: Path):
    """Mask voxels with physical x >= 10 mm land on LEVEL_II_LT and nowhere else.

    Label grid: 4 x 2 x 2 voxels at 5 mm. x = 0,1 are II-RT; x = 2,3 are II-LT.
    Mask grid: 8 x 4 x 4 voxels at 2.5 mm, foreground only at x index >= 4
    (voxel centres at 10, 12.5, 15, 17.5 mm). Nearest-neighbour sampling of the
    label voxel centres (0, 5, 10, 15 mm) keeps only the two II-LT columns.
    """
    labels = np.zeros((2, 2, 4), dtype=np.uint8)
    labels[:, :, 0:2] = LEVEL_II_RT
    labels[:, :, 2:4] = LEVEL_II_LT

    mask = np.zeros((4, 4, 8), dtype=np.uint8)
    mask[:, :, 4:] = 1

    label_path = tmp_path / "NECK_LEVELS.nii.gz"
    mask_path = tmp_path / "node.nii.gz"
    _write(labels, label_path, (5.0, 5.0, 5.0))
    _write(mask, mask_path, (2.5, 2.5, 2.5))

    result = levels_of_structure(str(label_path), str(mask_path))

    assert result["structure_volume_ml"] == 1.0
    assert result["outside_percent"] == 0.0
    assert list(result["levels"]) == ["LEVEL_II_LT"]
    assert result["levels"]["LEVEL_II_LT"] == {"volume_ml": 1.0, "percent": 100.0}
    assert result["centroid_level"] == "LEVEL_II_LT"
    assert "LEVEL_II_RT" not in result["levels"]


def test_levels_of_structure_empty_mask_raises(tmp_path: Path):
    labels = np.full((1, 1, 4), LEVEL_II_RT, dtype=np.uint8)
    empty = np.zeros((1, 1, 4), dtype=np.uint8)
    label_path = tmp_path / "NECK_LEVELS.nii.gz"
    mask_path = tmp_path / "empty.nii.gz"
    _write(labels, label_path, (1.0, 1.0, 1.0))
    _write(empty, mask_path, (1.0, 1.0, 1.0))

    with pytest.raises(ToolError, match="empty"):
        levels_of_structure(str(label_path), str(mask_path))


def test_levels_of_structure_missing_path_raises(tmp_path: Path):
    label_path = tmp_path / "NECK_LEVELS.nii.gz"
    _write(np.ones((1, 1, 2), dtype=np.uint8), label_path, (1.0, 1.0, 1.0))

    with pytest.raises(ToolError, match="not found"):
        levels_of_structure(str(label_path), str(tmp_path / "missing.nii.gz"))
    with pytest.raises(ToolError, match="not found"):
        levels_of_structure(str(tmp_path / "missing.nii.gz"), str(label_path))


def test_segment_neck_levels_rejects_bad_inputs(tmp_path: Path, monkeypatch):
    """Directories, other formats and non-CT intensities fail before the network loads."""

    def _must_not_load():
        raise AssertionError("model loaded for an input the caller can fix")

    monkeypatch.setattr("mira_neck.mcp_server.ensure_runtime", _must_not_load)

    with pytest.raises(ToolError, match="not found"):
        segment_neck_levels(str(tmp_path / "missing.nii.gz"), out_dir=str(tmp_path / "out"))

    dicom_dir = tmp_path / "dicom"
    dicom_dir.mkdir()
    with pytest.raises(ToolError, match="directory"):
        segment_neck_levels(str(dicom_dir), out_dir=str(tmp_path / "out"))

    nrrd = tmp_path / "ct.nrrd"
    nrrd.write_bytes(b"not a volume")
    with pytest.raises(ToolError, match="NIfTI"):
        segment_neck_levels(str(nrrd), out_dir=str(tmp_path / "out"))

    water = np.zeros((16, 256, 256), dtype=np.int16)
    ct_path = tmp_path / "water.nii.gz"
    _write(water, ct_path, (1.0, 1.0, 3.0))
    with pytest.raises(ToolError, match="Hounsfield"):
        segment_neck_levels(str(ct_path), out_dir=str(tmp_path / "out"))


def test_level_stats_are_world_coordinates():
    from mira_neck.mcp_server import _level_stats

    array = np.zeros((4, 2, 2), dtype=np.uint8)
    array[0, 0, 0] = 1
    array[3, 1, 1] = 1
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((1.0, 2.0, 3.0))
    image.SetOrigin((-10.0, 20.0, 100.0))

    stats = _level_stats(image, Path("/tmp/LEVEL_IA.nii.gz"))

    assert stats["found"] is True
    assert stats["voxels"] == 2
    assert stats["volume_ml"] == 0.01
    assert stats["cut_by_scan_edge"] is True
    assert stats["centroid_mm"] == [-9.5, 21.0, 104.5]
    assert stats["superior_mm"] == 109.0
    assert stats["inferior_mm"] == 100.0
    assert stats["mask"] == "/tmp/LEVEL_IA.nii.gz"


def test_stdio_server_lists_tools():
    """Start mira-neck-mcp over stdio and check the tool contract."""
    from mcp import Client, StdioServerParameters

    async def _list() -> dict[str, dict]:
        # The client does not inherit the parent environment. Pass it through so the
        # pixi interpreter can still find its libraries, and stay on CPU for the listing.
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mira_neck.mcp_server"],
            env=env,
        )
        async with Client(parameters) as client:
            listed = await client.list_tools()
        return {tool.name: tool.input_schema for tool in listed.tools}

    schemas = asyncio.run(_list())

    assert set(schemas) >= {"segment_neck_levels", "levels_of_structure"}
    segment_props = schemas["segment_neck_levels"]["properties"]
    assert "image_path" in segment_props
    assert "out_dir" in segment_props
    overlap_props = schemas["levels_of_structure"]["properties"]
    assert "label_map_path" in overlap_props
    assert "mask_path" in overlap_props


@pytest.mark.slow
def test_segment_neck_levels_real_ct(tmp_path: Path):
    """CPU timing for a real head-and-neck CT. Set MIRA_NECK_MCP_SLOW=1 to run."""
    if os.environ.get("MIRA_NECK_MCP_SLOW") != "1":
        pytest.skip("set MIRA_NECK_MCP_SLOW=1 to segment a real CT")

    ct_path = os.environ.get("MIRA_NECK_MCP_CT", "")
    if not ct_path or not Path(ct_path).is_file():
        pytest.skip("set MIRA_NECK_MCP_CT to a head-and-neck CT NIfTI")

    result = segment_neck_levels(ct_path, out_dir=str(tmp_path))

    assert result["model"] == "mira-neck"
    assert result["version"]
    assert len(result["weights_sha256"]) == 64
    assert Path(result["label_map"]).is_file()
    assert any(level["found"] for level in result["levels"].values())
    print(
        f"CPU segment_neck_levels: {result['seconds']}s on {result['device']}\n{result['summary']}",
        file=sys.stderr,
    )
