# mira-neck

Clean, neck-level-only inference package for MIRA cervical lymph-node level segmentation.

Segments these levels from a head-and-neck CT:

`LEVEL_IA`, `LEVEL_IB_RT/LT`, `LEVEL_II_RT/LT`, `LEVEL_III_RT/LT`, `LEVEL_IV_RT/LT`, `LEVEL_V_RT/LT`, `LEVEL_VIIA_RT/LT`

## Install (pip / GitHub)

The **distribution name is `mira-neck`** (import name `mira_neck`, console script `mira-neck`),
even though the repository is called `mira-neck-model`. Keep depending on `mira-neck`.

Requires Python 3.10–3.13, a PyTorch build matching your CUDA stack (or CPU-only), and ~50 MB for bundled weights.
Works with numpy 1.24+ and numpy 2.x.

```bash
# pin a release tag (recommended)
pip install "mira-neck @ git+https://github.com/JoshuaSiraj/mira-neck-model@v0.1.1"

# editable local checkout
pip install -e .
```

Pixi:

```toml
[pypi-dependencies]
mira-neck = { git = "https://github.com/JoshuaSiraj/mira-neck-model", tag = "v0.1.1" }
```

## Input requirements

| | Expected | Notes |
|---|---|---|
| Image | 3D CT in Hounsfield units (air ≈ −1000) | Validated up front; non-HU, 2D/4D or multi-channel inputs fail immediately with a clear error. |
| Orientation | Any | Reoriented losslessly to LPS (training orientation) and mapped back; masks always match the input grid. |
| In-plane size | ≥ 224 × 224 voxels | The network sees a 224 × 224 crop around the body. Do not downsample in-plane. |
| In-plane spacing | ≈ 1.0 mm (0.6–1.4 mm accepted) | Training data was resampled to 0.96–1.04 mm. At 1 mm the 224-voxel crop covers 22 cm. |
| Slice thickness | 3 mm in training; 1–5 mm accepted | Thin or thick slices change how much anatomy one 112-slice window sees. Use `--resample` to resample to 1 × 1 × 3 mm. |
| z-coverage | Skull base to clavicles (~150–250 mm) | Shorter scans (any depth ≥ 8 slices) run, but levels outside the scan are missing. |

A warning is logged when spacing or coverage is outside these ranges.

Console script and Python API after install:

```bash
mira-neck --input-image CT.nrrd --output-dir ./out
```

```python
from mira_neck import segment_ct

masks = segment_ct("CT.nrrd", output_dir="out/")
# or lower-level:
# from mira_neck import read_image, run_inference, save_label_masks
```

Weights ship inside `mira_neck/weights/necklevel.joe`. Override with `MIRA_NECK_WEIGHTS` or `run_inference(..., weights_path=...)`.

## Setup (Pixi)

```bash
# https://pixi.sh
curl -fsSL https://pixi.sh/install.sh | sh

pixi install
```

## CLI

```bash
# NRRD / NIfTI
pixi run mira-neck \
  --input-image /data/CT_IMAGE.nrrd \
  --output-dir /data/out

# DICOM series directory
pixi run mira-neck \
  --input-image /data/dicom_ct/ \
  --output-dir /data/out
```

Options:

- `--series-id` — DICOM SeriesInstanceUID if the directory contains multiple series
- `--weights` — path to checkpoint (default: bundled `mira_neck/weights/necklevel.joe`, or `$MIRA_NECK_WEIGHTS`)
- `--device cuda|cpu`
- `--debug` — write soft channel maps after contiguity post-processing
- `--enforce-ib-ii` — legacy IB/II contiguity enforcement
- `--resample` — resample to the 1 × 1 × 3 mm training spacing before inference (masks mapped back with nearest neighbour)
- `--fast` — fewer sliding-window positions (~⅓ less compute, results differ slightly in window overlaps)
- `--threads N` — CPU threads (default: CPUs available to the process/container)
- `--quiet` — warnings and errors only

Outputs (unchanged): `LEVEL_*.nii.gz` (one per level; voxel value = label id, uint8) and `NECK_LEVELS.nii.gz`.
Invalid inputs exit with status 2 and a one-line `mira-neck: error: ...` message.

## Python API

```python
from mira_neck import run_inference
from mira_neck.io import read_image, save_label_masks

image = read_image("CT_IMAGE.nrrd")
# or: image = read_image("dicom_ct/", series_id="1.2.840...")
masks = run_inference(image)
save_label_masks(masks, "out/")
```

## Container (pixitainer → Apptainer/SIF)

Install the pixitainer extension once:

```bash
pixi global install -c https://prefix.dev/raphaelribes -c conda-forge pixitainer
```

Build a seamless SIF from this workspace:

```bash
pixi run containerize
# or: bash scripts/containerize.sh mira-neck.sif
```

The helper copies `pyproject.toml` and `mira_neck/` (including bundled weights) into `/opt/conf` so the path dependency installs cleanly inside the image.

Run (GPU via `--nv`):

```bash
# GPU
apptainer run --nv \
  --bind /path/to/data:/data \
  mira-neck.sif \
  mira-neck \
  --input-image /data/CT_IMAGE.nrrd \
  --output-dir /data/out

# CPU
apptainer run \
  --bind /path/to/data:/data \
  mira-neck.sif \
  mira-neck \
  --input-image /data/CT_IMAGE.nrrd \
  --output-dir /data/out \
  --device cpu
```

## MCP server

MedDataOS runs `mira-neck` as a tool. The server speaks MCP over stdio, loads the
bundled checkpoint once at startup, and returns volumes, centroids and file paths
the harness can cite. It accepts NIfTI only (`.nii` / `.nii.gz`): DICOM directories
and `series_id` are rejected, because the harness passes volumes it has already extracted.

Install the extra and start the server (it waits on stdin):

```bash
pip install -e ".[mcp]"
mira-neck-mcp
```

### Tools

`segment_neck_levels(image_path, out_dir="out/mira-neck")` segments levels IA, IB, II, III, IV, V and VIIA (IB–VIIA on each side). It writes one mask per level plus `NECK_LEVELS.nii.gz` under `out_dir/run-<8 hex chars>/`, and returns:

- `summary` — one line, e.g. `mira-neck 0.1.1: LEVEL_II_RT 12.4 mL; LEVEL_II_LT 11.9 mL`
- `model`, `version`, `weights_sha256` of the checkpoint that was loaded
- `device` and `seconds` (inference time)
- `label_map` — absolute path of `NECK_LEVELS.nii.gz`
- `levels` — each level name to `found`, `volume_ml` (2 d.p.), `voxels`, `centroid_mm` (world xyz, 1 d.p.), `superior_mm`, `inferior_mm` (world z, 1 d.p.), `cut_by_scan_edge` (mask touches the first or last slice), and `mask` (absolute path)

`levels_of_structure(label_map_path, mask_path)` reports how a structure (a GTVn, a node) sits in those levels. Any voxel `> 0` counts. A mask on another grid is resampled onto the label map with nearest neighbour in physical space. The result has:

- `summary` — e.g. `GTVn 3.21 mL: LEVEL_II_RT 78.4%, LEVEL_III_RT 19.9%, outside levels 1.7%`
- `structure_volume_ml`, `outside_percent`, `centroid_level` (or null when the centroid voxel is background)
- `levels` — only levels with overlap, sorted by share, each with `volume_ml` and `percent`
- `model`, `version`, `weights_sha256` when `provenance.json` sits beside the label map (written by `segment_neck_levels`); otherwise those keys are omitted

Missing files, a non-NIfTI path, an empty mask, and a volume that is not CT in Hounsfield units (no voxels below −500 HU, or no bone above +300) are raised as `ToolError` so the caller sees the reason.

### Docker image

The image tag is the package version. This tree is `0.1.1`. The build installs CPU torch (`torch>=2.5,<2.6` from `https://download.pytorch.org/whl/cpu`) and the `mcp` extra, and bakes in the weights. Nothing is downloaded at runtime. The process is the entrypoint, so it runs as whatever uid the harness sets, with a read-only root filesystem.

```bash
docker build -t mira-neck-mcp:0.1.1 .
```

For a CUDA base that already provides Python 3.10–3.13 and torch 2.5.x, skip the CPU wheel:

```bash
docker build -t mira-neck-mcp:0.1.1-cu124 \
  --build-arg BASE_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime \
  --build-arg TORCH_INDEX_URL= \
  .
```

MedDataOS starts the container with no network and a read-only root. The only writable mount is the session workspaces directory, at the same absolute path as on the host. The case folder is not mounted: the harness passes NIfTI it has already written into the workspace. Register the tag you built (the package version). For this tree that is `mira-neck-mcp:0.1.1`:

```bash
pixi run mcp add mira-neck --image mira-neck-mcp:0.1.1 --evidence derived --skill dicom --timeout 1200
```

The harness registration command, with the image tag set to the version you built (`mira-neck-mcp:0.1.0` when that is the tag):

```bash
pixi run mcp add mira-neck --image mira-neck-mcp:0.1.0 --evidence derived --skill dicom --timeout 1200
```

On CPU, RADCURE-0006 (512×512×181, 0.89×0.89×2 mm) took **273 s** inside `segment_neck_levels` (`seconds` 272.537, `device` `cpu`). Re-time with:

```bash
MIRA_NECK_MCP_SLOW=1 MIRA_NECK_MCP_CT=/path/to/CT.nii.gz \
  CUDA_VISIBLE_DEVICES= pytest -m slow tests/test_mcp_server.py::test_segment_neck_levels_real_ct
```

## Tests

```bash
pixi run pytest            # fast tests (stub network): geometry, padding, orientation, validation
pixi run pytest -m slow    # end-to-end with the bundled weights on CPU
```

## Regression check

Compares the current pipeline to the saved baseline from the legacy `test_neck` run (RADCURE-0006):

```bash
pixi run python scripts/compare_baseline.py --device cpu
```

Expect **identical** arrays and Dice 1.0 per level when behaviour is unchanged.

## Layout

```
mira_neck/
  constants.py      # crop size, window shape, training spacing, bundled weight paths
  geometry.py       # input validation, orientation, resampling
  inference.py      # model load + run_inference
  mcp_server.py     # MCP tools (optional extra `mcp`)
  masks.py          # numpy → SimpleITK mask export
  weights/          # necklevel.joe checkpoint
tests/              # pytest suite (stub network; `-m slow` uses real weights)
scripts/
  compare_baseline.py
  containerize.sh
Dockerfile          # MCP image (CPU torch by default)
pyproject.toml      # dependencies + package metadata (installed by pixi via pip)
pixi.toml           # Python toolchain, tasks, activation env
```
