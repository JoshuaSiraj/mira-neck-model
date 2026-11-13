# mira-neck

Clean, neck-level-only inference package for MIRA cervical lymph-node level segmentation.

Segments these levels from a head-and-neck CT:

`LEVEL_IA`, `LEVEL_IB_RT/LT`, `LEVEL_II_RT/LT`, `LEVEL_III_RT/LT`, `LEVEL_IV_RT/LT`, `LEVEL_V_RT/LT`, `LEVEL_VIIA_RT/LT`

## Install (pip / GitHub)

Requires Python 3.10+, a PyTorch build matching your CUDA stack (or CPU-only), and ~50 MB for bundled weights.

```bash
# default branch (use @neck-level-only if that is where this package lives)
pip install "mira-neck @ git+https://github.com/jmarsil/mira.git@neck-level-only"

# editable local checkout
pip install -e .
```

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

## Regression check

Compares the current pipeline to the saved baseline from the legacy `test_neck` run (RADCURE-0006):

```bash
pixi run python scripts/compare_baseline.py --device cpu
```

Expect **identical** arrays and Dice 1.0 per level when behaviour is unchanged.

## Layout

```
mira_neck/
  constants.py      # crop size, window shape, bundled weight paths
  inference.py      # model load + run_inference
  masks.py          # numpy → SimpleITK mask export
  weights/          # necklevel.joe checkpoint
scripts/
  compare_baseline.py
  containerize.sh
pyproject.toml      # dependencies + package metadata (installed by pixi via pip)
pixi.toml           # Python toolchain, tasks, activation env
```
