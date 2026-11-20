"""MIRA neck-level CT segmentation for cervical lymph-node levels.

This package exposes a small Python API and the ``mira-neck`` console script
for segmenting 13 neck levels from a head-and-neck CT (see ``NECK_LEVEL_LABELS``).

Install from GitHub::

    pip install "mira-neck @ git+https://github.com/JoshuaSiraj/mira-neck-model@v0.1.1"

Typical library usage::

    from mira_neck import segment_ct

    masks = segment_ct("CT.nrrd", output_dir="out/")

Lower-level pipeline::

    from mira_neck import read_image, run_inference, save_label_masks

    image = read_image("CT.nrrd")
    masks = run_inference(image, device="cuda")
    save_label_masks(masks, "out/")

CLI (same install)::

    mira-neck --input-image CT.nrrd --output-dir out/

Weights default to the bundled ``mira_neck/weights/necklevel.joe`` checkpoint.
Set ``MIRA_NECK_WEIGHTS`` or pass ``weights_path`` to override.

Attributes:
    __version__: Package version string.
"""

from mira_neck.api import segment_ct
from mira_neck.geometry import InvalidInputError
from mira_neck.inference import default_weights_path, load_model, run_inference
from mira_neck.io import read_image, save_label_masks
from mira_neck.labels import NECK_LEVEL_LABELS, NUM_CLASSES

__all__ = [
    "InvalidInputError",
    "NECK_LEVEL_LABELS",
    "NUM_CLASSES",
    "default_weights_path",
    "load_model",
    "read_image",
    "run_inference",
    "save_label_masks",
    "segment_ct",
]
__version__ = "0.1.1"
