"""
Shared configuration, paths, and helper utilities for the CT classification pipeline.
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Project root = parent of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"

DATASET_FILENAME = "slice_localization_data.csv"

# UCI ML Repository — official source for the UCL CT slice localization benchmark
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/206/"
    "relative+location+of+ct+slices+on+axial+axis.zip"
)
KAGGLE_MIRROR_HINT = (
    "https://www.kaggle.com/datasets (search: "
    "'Relative location of CT slices on axial axis')"
)

# Histogram layout (see UCI dataset documentation)
N_BONE_FEATURES = 240  # value0 – value239
N_AIR_FEATURES = 144  # value240 – value383
N_FEATURES = N_BONE_FEATURES + N_AIR_FEATURES
MISSING_BIN_VALUE = -0.25

# Anatomical regions derived from continuous axial position (reference, 0–180).
# 0 = top of head, 180 = soles of feet (Graf et al., UCI dataset).
REGION_BINS: List[float] = [0.0, 25.0, 55.0, 95.0, 130.0, 180.0]
REGION_LABELS: List[str] = [
    "head_neck",
    "chest",
    "abdomen",
    "pelvis",
    "lower_extremity",
]

# Binary split: upper vs lower body (approx. above/below mid-abdomen)
BINARY_THRESHOLD = 70.0
BINARY_LABELS: List[str] = ["upper_body", "lower_body"]

RANDOM_STATE = 42


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a simple console logger for the pipeline."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("ucl_ct")


def set_seed(seed: int = RANDOM_STATE) -> None:
    """Fix random seeds for reproducibility across numpy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_directories() -> None:
    """Create output folders if they do not exist."""
    for path in (DATA_DIR, MODELS_DIR, FIGURES_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def save_json(data: Dict[str, Any], path: Path) -> None:
    """Write a dictionary to JSON with readable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def get_feature_columns() -> List[str]:
    """Return ordered histogram feature column names."""
    return [f"value{i}" for i in range(N_FEATURES)]
