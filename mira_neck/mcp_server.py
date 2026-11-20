"""MCP server so MedDataOS can call mira-neck as a tool.

The process speaks MCP on stdout, so everything else (logs, errors) goes to stderr.
The network is loaded once, when the server starts, and reused for every call.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import secrets
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from mira_neck import __version__
from mira_neck.geometry import InvalidInputError, resample_labels_to_reference, validate_ct
from mira_neck.inference import default_weights_path, load_model, run_inference
from mira_neck.io import save_label_masks
from mira_neck.labels import NECK_LEVEL_LABELS

logger = logging.getLogger(__name__)

# Written next to NECK_LEVELS.nii.gz so a later levels_of_structure call can cite
# the checkpoint that produced the label map. Absent for maps we did not write.
PROVENANCE_NAME = "provenance.json"

_MODEL_NAME = "mira-neck"

server = MCPServer(
    _MODEL_NAME,
    version=__version__,
    instructions=(
        "Segment cervical lymph-node levels on a head-and-neck CT NIfTI, then ask "
        "which levels a structure occupies. Pass files, not DICOM directories."
    ),
)


@dataclass(frozen=True)
class _Runtime:
    model: torch.nn.Module
    device: torch.device
    weights_path: Path
    weights_sha256: str
    version: str


_RUNTIME: _Runtime | None = None
_RUNTIME_LOCK = threading.Lock()
# One forward pass at a time: the loaded module is shared across tool calls.
_INFERENCE_LOCK = threading.Lock()


def _package_version() -> str:
    try:
        return importlib.metadata.version("mira-neck")
    except importlib.metadata.PackageNotFoundError:
        return __version__


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_runtime() -> _Runtime:
    """Load the bundled checkpoint once and keep it for later tool calls."""
    global _RUNTIME
    if _RUNTIME is not None:
        return _RUNTIME

    with _RUNTIME_LOCK:
        if _RUNTIME is not None:
            return _RUNTIME

        weights_path = default_weights_path().resolve()
        if not weights_path.is_file():
            raise FileNotFoundError(f"Neck-level weights not found: {weights_path}")

        # Same default as the CLI: CUDA when this torch build can see a GPU.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, device = load_model(weights_path=weights_path, device=device)
        _RUNTIME = _Runtime(
            model=model,
            device=device,
            weights_path=weights_path,
            weights_sha256=_sha256(weights_path),
            version=_package_version(),
        )
        logger.info(
            "Loaded %s %s on %s (weights %s)",
            _MODEL_NAME,
            _RUNTIME.version,
            _RUNTIME.device,
            _RUNTIME.weights_sha256[:12],
        )
        return _RUNTIME


def _is_nifti(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(".nii.gz") or name.endswith(".nii")


def _nifti_stem(path: Path) -> str:
    name = path.name
    lowered = name.lower()
    if lowered.endswith(".nii.gz"):
        return name[:-7]
    if lowered.endswith(".nii"):
        return name[:-4]
    return path.stem


def _require_nifti_file(path_text: str, role: str) -> Path:
    """Accept a NIfTI file path and reject the inputs this server must not read."""
    if not str(path_text).strip():
        raise ToolError(f"{role} is empty. Pass a NIfTI file (.nii or .nii.gz).")

    path = Path(path_text).expanduser()
    if path.is_dir():
        raise ToolError(
            f"{role} must be a NIfTI file (.nii or .nii.gz), not a directory ({path}). "
            "Pass a volume that has already been extracted from the case. "
            "This server does not read DICOM folders or series_id."
        )
    if not path.is_file():
        raise ToolError(f"{role} not found: {path}. Pass a NIfTI file (.nii or .nii.gz).")
    if not _is_nifti(path):
        raise ToolError(
            f"{role} must be a NIfTI file (.nii or .nii.gz), got {path.name}. "
            "Convert NRRD or DICOM to NIfTI before calling this tool."
        )
    return path.resolve()


def _read_nifti(path: Path, role: str) -> sitk.Image:
    try:
        image = sitk.ReadImage(str(path))
    except RuntimeError as exc:
        raise ToolError(
            f"Could not read {role} as NIfTI ({path}): {exc}. "
            "The file may be truncated or not a NIfTI volume."
        ) from exc

    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ToolError(
            f"{role} must be a 3D single-channel NIfTI, got dimension {image.GetDimension()} "
            f"with {image.GetNumberOfComponentsPerPixel()} components ({path})."
        )
    return image


def _voxel_volume_ml(image: sitk.Image) -> float:
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    cubic_mm = abs(float(np.linalg.det(direction))) * float(np.prod(spacing))
    return cubic_mm / 1000.0


def _physical_xyz(image: sitk.Image, zyx: np.ndarray) -> np.ndarray:
    """Map (z, y, x) voxel indices to world (x, y, z) millimetres."""
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    index_xyz = np.asarray(zyx[:, ::-1], dtype=np.float64)
    return origin + (index_xyz * spacing) @ direction.T


def _round1(value: float) -> float:
    return round(float(value), 1)


def _round2(value: float) -> float:
    return round(float(value), 2)


def _ml_text(value: float) -> str:
    """Two decimals, dropping a trailing zero so 12.40 reads as 12.4."""
    text = f"{value:.2f}"
    if text.endswith("0") and not text.endswith(".0"):
        text = text[:-1]
    return text


def _level_stats(mask: sitk.Image, mask_path: Path) -> dict:
    array = np.asarray(sitk.GetArrayViewFromImage(mask) > 0)
    voxels = int(array.sum())
    record = {
        "found": voxels > 0,
        "volume_ml": 0.0,
        "voxels": voxels,
        "centroid_mm": None,
        "superior_mm": None,
        "inferior_mm": None,
        "cut_by_scan_edge": False,
        "mask": str(mask_path),
    }
    if voxels == 0:
        return record

    record["volume_ml"] = _round2(voxels * _voxel_volume_ml(mask))
    record["cut_by_scan_edge"] = bool(array[0].any() or array[-1].any())

    zyx = np.argwhere(array)
    physical = _physical_xyz(mask, zyx)
    centroid = physical.mean(axis=0)
    record["centroid_mm"] = [_round1(centroid[0]), _round1(centroid[1]), _round1(centroid[2])]
    # World +z is superior in both LPS and RAS, the orientations this model writes.
    record["superior_mm"] = _round1(float(physical[:, 2].max()))
    record["inferior_mm"] = _round1(float(physical[:, 2].min()))
    return record


def _write_provenance(run_dir: Path, runtime: _Runtime) -> None:
    payload = {
        "model": _MODEL_NAME,
        "version": runtime.version,
        "weights_sha256": runtime.weights_sha256,
    }
    (run_dir / PROVENANCE_NAME).write_text(json.dumps(payload, indent=2) + "\n")


def _read_provenance(label_map_path: Path) -> dict[str, str] | None:
    sidecar = label_map_path.parent / PROVENANCE_NAME
    if not sidecar.is_file():
        return None
    try:
        payload = json.loads(sidecar.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None

    model = payload.get("model")
    version = payload.get("version")
    weights_sha256 = payload.get("weights_sha256")
    if not all(isinstance(value, str) and value for value in (model, version, weights_sha256)):
        return None
    return {"model": model, "version": version, "weights_sha256": weights_sha256}


@server.tool()
def segment_neck_levels(image_path: str, out_dir: str = "out/mira-neck") -> dict:
    """Segment cervical lymph-node levels (IA, and IB, II, III, IV, V, VIIA on each side) on a head-and-neck CT. Returns each level's volume, centroid and extent, and the path of the label map, for levels_of_structure."""
    ct_path = _require_nifti_file(image_path, "image_path")
    if not str(out_dir).strip():
        raise ToolError("out_dir is empty. Pass a directory for the mask NIfTIs.")

    output_root = Path(out_dir).expanduser().resolve()
    if output_root.exists() and not output_root.is_dir():
        raise ToolError(f"out_dir exists and is not a directory: {output_root}")

    ct_image = _read_nifti(ct_path, "image_path")
    try:
        validate_ct(ct_image)
    except InvalidInputError as exc:
        raise ToolError(str(exc)) from exc

    try:
        runtime = ensure_runtime()
    except FileNotFoundError as exc:
        raise ToolError(str(exc)) from exc

    run_dir = output_root / f"run-{secrets.token_hex(4)}"
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        raise ToolError(f"Cannot create {run_dir}: {exc}. out_dir must be writable.") from exc

    started = time.perf_counter()
    try:
        with _INFERENCE_LOCK:
            level_masks = run_inference(ct_image, model=runtime.model, device=runtime.device)
    except InvalidInputError as exc:
        raise ToolError(str(exc)) from exc
    seconds = round(time.perf_counter() - started, 3)

    if not isinstance(level_masks, dict):
        raise ToolError("Inference did not return per-level masks. Re-run without debug or return_mask.")

    save_label_masks(level_masks, run_dir)
    _write_provenance(run_dir, runtime)

    label_map = str((run_dir / "NECK_LEVELS.nii.gz").resolve())
    levels: dict[str, dict] = {}
    for level_name in NECK_LEVEL_LABELS:
        mask_path = (run_dir / f"{level_name}.nii.gz").resolve()
        if level_name not in level_masks or not mask_path.is_file():
            raise ToolError(f"Inference wrote no mask for {level_name} in {run_dir}.")
        levels[level_name] = _level_stats(level_masks[level_name], mask_path)

    found = [f"{name} {_ml_text(info['volume_ml'])} mL" for name, info in levels.items() if info["found"]]
    summary_body = "; ".join(found) if found else "no levels found"
    summary = f"{_MODEL_NAME} {runtime.version}: {summary_body}"

    return {
        "summary": summary,
        "model": _MODEL_NAME,
        "version": runtime.version,
        "weights_sha256": runtime.weights_sha256,
        "device": str(runtime.device),
        "seconds": seconds,
        "label_map": label_map,
        "levels": levels,
    }


@server.tool()
def levels_of_structure(label_map_path: str, mask_path: str) -> dict:
    """Which neck levels a structure (a GTVn, a lymph node) lies in: the share of its volume in each level, and the level holding its centroid. Run segment_neck_levels first and pass its label_map."""
    label_path = _require_nifti_file(label_map_path, "label_map_path")
    structure_path = _require_nifti_file(mask_path, "mask_path")

    label_image = _read_nifti(label_path, "label_map_path")
    structure_image = _read_nifti(structure_path, "mask_path")

    source = np.asarray(sitk.GetArrayViewFromImage(structure_image))
    if not np.any(source > 0):
        raise ToolError(
            f"Mask is empty (no voxel > 0): {structure_path}. "
            "Pass a binary or label NIfTI of the structure."
        )

    # Nearest neighbour in physical space, so a mask on another grid still lands
    # on the label map's voxels without blending label ids.
    resampled = resample_labels_to_reference(structure_image, label_image)
    structure = np.asarray(sitk.GetArrayViewFromImage(resampled) > 0)
    if not structure.any():
        raise ToolError(
            f"Mask {structure_path} has no voxels on the label map grid after resampling. "
            "Check that both files are in the same physical space (origin, spacing, direction)."
        )

    labels = np.asarray(sitk.GetArrayViewFromImage(label_image))
    structure_voxels = int(structure.sum())
    voxel_ml = _voxel_volume_ml(label_image)
    outside_voxels = int(np.count_nonzero(structure & (labels == 0)))

    overlaps: list[tuple[int, str, float, float]] = []
    for label_id, level_name in enumerate(NECK_LEVEL_LABELS, start=1):
        overlap = int(np.count_nonzero(structure & (labels == label_id)))
        if overlap == 0:
            continue
        percent = _round1(100.0 * overlap / structure_voxels)
        volume_ml = _round2(overlap * voxel_ml)
        overlaps.append((overlap, level_name, volume_ml, percent))

    overlaps.sort(key=lambda item: (-item[0], item[1]))
    level_report = {
        level_name: {"volume_ml": volume_ml, "percent": percent}
        for _overlap, level_name, volume_ml, percent in overlaps
    }

    structure_volume_ml = _round2(structure_voxels * voxel_ml)
    outside_percent = _round1(100.0 * outside_voxels / structure_voxels)

    zyx = np.argwhere(structure)
    mean_zyx = zyx.mean(axis=0)
    centroid_index = [int(np.clip(np.rint(mean_zyx[axis]), 0, structure.shape[axis] - 1)) for axis in range(3)]
    centroid_label = int(labels[centroid_index[0], centroid_index[1], centroid_index[2]])
    centroid_level = NECK_LEVEL_LABELS[centroid_label - 1] if 1 <= centroid_label <= len(NECK_LEVEL_LABELS) else None

    shares = [f"{name} {info['percent']:.1f}%" for name, info in level_report.items()]
    shares.append(f"outside levels {outside_percent:.1f}%")
    summary = f"{_nifti_stem(structure_path)} {structure_volume_ml:.2f} mL: " + ", ".join(shares)

    result = {
        "summary": summary,
        "structure_volume_ml": structure_volume_ml,
        "levels": level_report,
        "outside_percent": outside_percent,
        "centroid_level": centroid_level,
    }
    provenance = _read_provenance(label_path)
    if provenance is not None:
        result.update(provenance)
    return result


def main() -> None:
    """Load the network once, then serve tools on stdio."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # Anything printed while the checkpoint loads would corrupt the protocol,
    # which owns stdout only after server.run() diverts it.
    protocol_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        ensure_runtime()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    finally:
        sys.stdout = protocol_stdout
    server.run()


if __name__ == "__main__":
    main()
