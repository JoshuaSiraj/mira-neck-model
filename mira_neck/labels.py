"""Neck level class names (index 0 is background)."""

NECK_LEVEL_LABELS = [
    "LEVEL_IA",
    "LEVEL_IB_RT",
    "LEVEL_III_RT",
    "LEVEL_II_RT",
    "LEVEL_IV_RT",
    "LEVEL_VIIA_RT",
    "LEVEL_V_RT",
    "LEVEL_IB_LT",
    "LEVEL_III_LT",
    "LEVEL_II_LT",
    "LEVEL_IV_LT",
    "LEVEL_VIIA_LT",
    "LEVEL_V_LT",
]

NUM_CLASSES = len(NECK_LEVEL_LABELS) + 1  # include background
