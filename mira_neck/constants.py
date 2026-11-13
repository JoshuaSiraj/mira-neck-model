"""Fixed inference hyperparameters (must stay aligned with training)."""

from pathlib import Path

# XY field of view fed to the network after center cropping.
CROP_SIZE_XY = 224

# Base filter width in the 3D U-Net (`f_maps` in the original MIRA checkpoint).
UNET_FEATURE_MAPS = 56

# Sliding-window patch shape (C, D, H, W) expected by `necklevel.joe`.
SLIDING_WINDOW_SHAPE = (1, 112, 176, 176)

# Shipped checkpoint directory inside the installed package.
BUNDLED_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_CHECKPOINT_NAME = "necklevel.joe"
