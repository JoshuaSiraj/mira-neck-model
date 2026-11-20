"""Fixed inference hyperparameters (must stay aligned with training)."""

from pathlib import Path

# XY field of view fed to the network after center cropping.
CROP_SIZE_XY = 224

# Base filter width in the 3D U-Net (`f_maps` in the original MIRA checkpoint).
UNET_FEATURE_MAPS = 56

# Sliding-window patch shape (C, D, H, W) expected by `necklevel.joe`.
SLIDING_WINDOW_SHAPE = (1, 112, 176, 176)

# Volumes shorter than this (in slices) are padded in z before the sliding window.
MIN_NETWORK_DEPTH = SLIDING_WINDOW_SHAPE[1]

# Hard lower bound on input slices (anything shorter is almost certainly not a neck CT).
MIN_DEPTH_SLICES = 8

# Voxel order the network was trained on (SimpleITK DICOM default for axial HFS CT).
CANONICAL_ORIENTATION = "LPS"

# Spacing (x, y, z) in mm used by the original MIRA training transforms
# (`sitkZoom3D`: in-plane jittered 0.96-1.04 mm, 3 mm slices).
TRAINING_SPACING_MM = (1.0, 1.0, 3.0)

# Shipped checkpoint directory inside the installed package.
BUNDLED_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
DEFAULT_CHECKPOINT_NAME = "necklevel.joe"
