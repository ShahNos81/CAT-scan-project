"""
Load and validate the UCI / UCL CT slice localization dataset.

The benchmark provides pre-computed polar histograms (bone + air) per slice,
not raw DICOM/NIfTI volumes. See README for download instructions.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils import (
    BINARY_LABELS,
    BINARY_THRESHOLD,
    DATASET_FILENAME,
    DATA_DIR,
    KAGGLE_MIRROR_HINT,
    N_FEATURES,
    PROJECT_ROOT,
    REGION_BINS,
    REGION_LABELS,
    UCI_DATASET_URL,
    get_feature_columns,
)

logger = logging.getLogger("ucl_ct")

TaskType = Literal["multiclass", "binary"]


def _candidate_paths() -> list[Path]:
    """Search common locations for the CSV (project data/, workspace root)."""
    return [
        DATA_DIR / DATASET_FILENAME,
        PROJECT_ROOT.parent / DATASET_FILENAME,
        Path.cwd() / DATASET_FILENAME,
        Path.cwd() / "data" / DATASET_FILENAME,
    ]


def locate_dataset() -> Optional[Path]:
    """Return the first existing path to the dataset CSV, or None."""
    for path in _candidate_paths():
        if path.is_file():
            logger.info("Found dataset at %s", path)
            return path
    return None


def download_from_uci(dest_dir: Optional[Path] = None) -> Path:
    """
    Download the official UCI zip archive and extract slice_localization_data.csv.

    Requires network access. Falls back with instructions if download fails.
    """
    import urllib.request

    dest_dir = dest_dir or DATA_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_csv = dest_dir / DATASET_FILENAME

    logger.info("Downloading from UCI ML Repository: %s", UCI_DATASET_URL)
    try:
        with urllib.request.urlopen(UCI_DATASET_URL, timeout=120) as response:
            zip_bytes = response.read()
    except Exception as exc:
        raise FileNotFoundError(
            "Could not download the dataset automatically.\n"
            f"  Official URL: {UCI_DATASET_URL}\n"
            f"  Kaggle mirror: {KAGGLE_MIRROR_HINT}\n"
            f"  Place '{DATASET_FILENAME}' in: {dest_dir}\n"
            f"Original error: {exc}"
        ) from exc

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_members = [n for n in zf.namelist() if n.endswith(DATASET_FILENAME)]
        if not csv_members:
            raise FileNotFoundError(
                f"Zip archive did not contain {DATASET_FILENAME}. "
                f"Members: {zf.namelist()[:10]}"
            )
        with zf.open(csv_members[0]) as src, dest_csv.open("wb") as dst:
            dst.write(src.read())

    logger.info("Saved dataset to %s", dest_csv)
    return dest_csv


def load_raw_dataframe(csv_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Load the CT slice CSV into a pandas DataFrame.

    Parameters
    ----------
    csv_path : optional path override; if None, search locally then download.
    """
    if csv_path is None:
        csv_path = locate_dataset()
        if csv_path is None:
            logger.warning("Dataset not found locally — attempting UCI download.")
            csv_path = download_from_uci()

    df = pd.read_csv(csv_path)
    _validate_schema(df)
    logger.info("Loaded %d rows × %d columns from %s", *df.shape, csv_path.name)
    return df


def _validate_schema(df: pd.DataFrame) -> None:
    """Basic sanity checks on columns and value ranges."""
    required = {"patientId", "reference", *get_feature_columns()}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {sorted(missing)[:5]} ...")

    if len(df) < 1000:
        logger.warning("Unexpectedly small dataset (%d rows).", len(df))


def assign_anatomical_labels(
    reference: pd.Series,
    task: TaskType = "multiclass",
) -> pd.Series:
    """
    Convert continuous axial position (0–180) into classification labels.

  Multiclass regions (clinically motivated bins along the body axis):
    - head_neck:      0 – 25
    - chest:         25 – 55
    - abdomen:       55 – 95
    - pelvis:        95 – 130
    - lower_extremity: 130 – 180

    Binary: upper_body (< 70) vs lower_body (>= 70)
    """
    if task == "multiclass":
        return pd.cut(
            reference,
            bins=REGION_BINS,
            labels=REGION_LABELS,
            include_lowest=True,
        )
    if task == "binary":
        return pd.Series(
            np.where(reference < BINARY_THRESHOLD, BINARY_LABELS[0], BINARY_LABELS[1]),
            index=reference.index,
            name="region",
        )
    raise ValueError(f"Unknown task: {task}")


def load_dataset(
    task: TaskType = "multiclass",
    csv_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """
    Load features, string labels, and patient IDs for modeling.

    Returns
    -------
    X_df : DataFrame of histogram features only
    y : anatomical region labels (categorical)
    patient_ids : array of patient identifiers (for grouped splits)
    """
    df = load_raw_dataframe(csv_path)
    feature_cols = get_feature_columns()

    X_df = df[feature_cols].copy()
    y = assign_anatomical_labels(df["reference"], task=task)
    patient_ids = df["patientId"].values

    # Drop rows with missing labels (should not occur with valid reference)
    valid = y.notna()
    if not valid.all():
        n_drop = (~valid).sum()
        logger.warning("Dropping %d rows with invalid region labels.", n_drop)
        X_df = X_df.loc[valid]
        y = y.loc[valid]
        patient_ids = patient_ids[valid.values]

    return X_df, y, patient_ids


def dataset_summary(df: Optional[pd.DataFrame] = None) -> dict:
    """Return a dictionary of key dataset statistics for EDA / reporting."""
    if df is None:
        df = load_raw_dataframe()

    feature_cols = get_feature_columns()
    X = df[feature_cols]

    summary = {
        "n_slices": int(len(df)),
        "n_patients": int(df["patientId"].nunique()),
        "n_features": N_FEATURES,
        "n_bone_bins": 240,
        "n_air_bins": 144,
        "reference_min": float(df["reference"].min()),
        "reference_max": float(df["reference"].max()),
        "missing_values_total": int(X.isna().sum().sum()),
        "outside_image_marker_count": int((X == -0.25).sum().sum()),
        "feature_mean": float(X.replace(-0.25, np.nan).mean().mean()),
        "feature_std": float(X.replace(-0.25, np.nan).std().mean()),
    }
    return summary


if __name__ == "__main__":
    setup = __import__("src.utils", fromlist=["setup_logging"]).setup_logging
    setup()
    summary = dataset_summary()
    for key, val in summary.items():
        print(f"{key}: {val}")
