"""
Preprocessing: outlier handling, scaling, patient-level splits, PyTorch datasets.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.utils import (
    MISSING_BIN_VALUE,
    N_AIR_FEATURES,
    N_BONE_FEATURES,
    RANDOM_STATE,
)

logger = logging.getLogger("ucl_ct")


@dataclass
class SplitData:
    """Container for train / validation / test arrays and metadata."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    label_encoder: LabelEncoder
    scaler: StandardScaler
    train_patients: np.ndarray
    val_patients: np.ndarray
    test_patients: np.ndarray


def handle_missing_and_outliers(
    X: pd.DataFrame,
    missing_marker: float = MISSING_BIN_VALUE,
    clip_quantiles: Tuple[float, float] = (0.001, 0.999),
) -> pd.DataFrame:
    """
    Replace outside-image markers (-0.25) with 0 and clip extreme feature values.

    Histogram bins outside the CT field of view are marked -0.25 in the UCI dataset.
    We map these to zero before scaling so they do not distort z-scores.
    """
    X_clean = X.copy()
    X_clean = X_clean.replace(missing_marker, 0.0)

    # Clip per-feature outliers (robust to rare histogram spikes)
    low, high = clip_quantiles
    q_low = X_clean.quantile(low)
    q_high = X_clean.quantile(high)
    X_clean = X_clean.clip(lower=q_low, upper=q_high, axis=1)

    return X_clean


def _patient_stratified_split(
    patient_ids: np.ndarray,
    y: pd.Series,
    test_size: float,
    val_size: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split by patient so slices from the same scan never leak across sets.

    Patient-level majority label is used for stratification.
    """
    patients = np.unique(patient_ids)
    patient_labels = []
    for pid in patients:
        mask = patient_ids == pid
        majority = y[mask].mode().iloc[0]
        patient_labels.append(majority)

    patient_labels = np.array(patient_labels)

    p_train_val, p_test, pl_train_val, _ = train_test_split(
        patients,
        patient_labels,
        test_size=test_size,
        stratify=patient_labels,
        random_state=random_state,
    )

    # Validation fraction relative to train+val portion
    relative_val = val_size / (1.0 - test_size)
    p_train, p_val, _, _ = train_test_split(
        p_train_val,
        pl_train_val,
        test_size=relative_val,
        stratify=pl_train_val,
        random_state=random_state,
    )
    return p_train, p_val, p_test


def preprocess_and_split(
    X_df: pd.DataFrame,
    y: pd.Series,
    patient_ids: np.ndarray,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> SplitData:
    """
    Full preprocessing pipeline with patient-level stratified splits.

    Steps: clean features → encode labels → split by patient → fit scaler on train.
    """
    X_clean = handle_missing_and_outliers(X_df)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y.astype(str))

    p_train, p_val, p_test = _patient_stratified_split(
        patient_ids, y, test_size, val_size, random_state
    )

    train_mask = np.isin(patient_ids, p_train)
    val_mask = np.isin(patient_ids, p_val)
    test_mask = np.isin(patient_ids, p_test)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_clean.loc[train_mask])
    X_val = scaler.transform(X_clean.loc[val_mask])
    X_test = scaler.transform(X_clean.loc[test_mask])

    logger.info(
        "Split sizes — train: %d, val: %d, test: %d (%d patients total)",
        X_train.shape[0],
        X_val.shape[0],
        X_test.shape[0],
        len(np.unique(patient_ids)),
    )

    return SplitData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_encoded[train_mask],
        y_val=y_encoded[val_mask],
        y_test=y_encoded[test_mask],
        label_encoder=label_encoder,
        scaler=scaler,
        train_patients=p_train,
        val_patients=p_val,
        test_patients=p_test,
    )


def features_to_cnn_tensor(X: np.ndarray) -> np.ndarray:
    """
    Reshape flat histograms into 2-channel 'images' for CNN input.

    Channel 0: bone histogram (16×15 = 240)
    Channel 1: air histogram (12×12 = 144), zero-padded to 16×15
    """
    n = X.shape[0]
    bone = X[:, :N_BONE_FEATURES].reshape(n, 1, 16, 15)
    air_flat = X[:, N_BONE_FEATURES : N_BONE_FEATURES + N_AIR_FEATURES]
    air = np.zeros((n, 1, 16, 15), dtype=X.dtype)
    air[:, 0, :12, :12] = air_flat.reshape(n, 12, 12)
    return np.concatenate([bone, air], axis=1)


def get_cv_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Patient-grouped stratified K-fold indices for cross-validation."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return list(sgkf.split(X, y, groups=groups))


class HistogramAugmenter:
    """Light augmentation for histogram features (training only)."""

    def __init__(
        self,
        noise_std: float = 0.02,
        dropout_prob: float = 0.05,
        flip_prob: float = 0.1,
    ) -> None:
        self.noise_std = noise_std
        self.dropout_prob = dropout_prob
        self.flip_prob = flip_prob

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = x.copy()
        if self.noise_std > 0:
            out += np.random.normal(0, self.noise_std, size=out.shape)
        if self.dropout_prob > 0:
            mask = np.random.random(out.shape) > self.dropout_prob
            out = out * mask
        if self.flip_prob > 0 and np.random.random() < self.flip_prob:
            # Flip spatial axes of reshaped histogram (mild geometric jitter)
            tensor = features_to_cnn_tensor(out.reshape(1, -1))[0]
            if np.random.random() < 0.5:
                tensor = tensor[:, :, ::-1]
            if np.random.random() < 0.5:
                tensor = tensor[:, ::-1, :]
            out = np.concatenate(
                [tensor[0].flatten(), tensor[1, :12, :12].flatten()]
            )
        return out.astype(np.float32)
