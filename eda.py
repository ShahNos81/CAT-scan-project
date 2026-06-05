"""
Exploratory data analysis plots for the CT slice localization dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.load_data import assign_anatomical_labels, load_raw_dataframe
from src.utils import FIGURES_DIR, N_AIR_FEATURES, N_BONE_FEATURES, get_feature_columns

logger = logging.getLogger("ucl_ct")


def run_eda(output_dir: Optional[Path] = None) -> dict:
    """
    Generate EDA figures and return summary statistics.

    Produces: class balance, reference distribution, sample histograms,
    feature value histogram, missing-value heatmap summary.
    """
    output_dir = output_dir or FIGURES_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataframe()
    feature_cols = get_feature_columns()
    regions = assign_anatomical_labels(df["reference"], task="multiclass")

    summary = {
        "n_rows": len(df),
        "n_patients": int(df["patientId"].nunique()),
        "n_features": len(feature_cols),
        "missing_cells": int(df[feature_cols].isna().sum().sum()),
        "outside_image_markers": int((df[feature_cols] == -0.25).sum().sum()),
    }

    _plot_class_balance(regions, output_dir / "class_balance.png")
    _plot_reference_distribution(df["reference"], regions, output_dir / "reference_distribution.png")
    _plot_sample_slices(df, feature_cols, output_dir / "sample_ct_histograms.png")
    _plot_feature_histogram(df[feature_cols], output_dir / "feature_value_histogram.png")
    _plot_bone_vs_air_means(df, feature_cols, output_dir / "bone_air_profile.png")

    logger.info("EDA figures saved to %s", output_dir)
    return summary


def _plot_class_balance(regions: pd.Series, path: Path) -> None:
    counts = regions.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=counts.index.astype(str), y=counts.values, ax=ax, palette="muted")
    ax.set_title("Class Distribution — Anatomical Regions")
    ax.set_xlabel("Region")
    ax.set_ylabel("Number of CT slices")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_reference_distribution(
    reference: pd.Series, regions: pd.Series, path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(reference, bins=60, kde=True, ax=ax, color="steelblue", alpha=0.7)
    for label in regions.unique():
        subset = reference[regions == label]
        ax.axvline(subset.median(), linestyle="--", alpha=0.5, label=f"{label} median")
    ax.set_title("Axial Position (reference) Distribution")
    ax.set_xlabel("Reference (0 = head, 180 = feet)")
    ax.set_ylabel("Count")
    ax.legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_sample_slices(
    df: pd.DataFrame, feature_cols: List[str], path: Path, n_samples: int = 6
) -> None:
    """Visualize bone and air polar histograms for random slices."""
    sample = df.sample(n=n_samples, random_state=42)
    fig, axes = plt.subplots(n_samples, 2, figsize=(10, 2.5 * n_samples))
    if n_samples == 1:
        axes = np.array([axes])

    bone_cols = feature_cols[:N_BONE_FEATURES]
    air_cols = feature_cols[N_BONE_FEATURES : N_BONE_FEATURES + N_AIR_FEATURES]

    for i, (_, row) in enumerate(sample.iterrows()):
        bone = row[bone_cols].replace(-0.25, 0).values
        air = row[air_cols].replace(-0.25, 0).values
        axes[i, 0].plot(bone, color="saddlebrown")
        axes[i, 0].set_title(f"Bone hist — ref={row['reference']:.1f}")
        axes[i, 0].set_ylim(0, 1)
        axes[i, 1].plot(air, color="teal")
        axes[i, 1].set_title("Air hist")
        axes[i, 1].set_ylim(0, 1)

    fig.suptitle("Sample CT Slice Histogram Features (not raw pixels)")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_feature_histogram(X: pd.DataFrame, path: Path) -> None:
    values = X.replace(-0.25, np.nan).values.flatten()
    values = values[~np.isnan(values)]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(values, bins=80, ax=ax, color="gray")
    ax.set_title("Distribution of Histogram Feature Values")
    ax.set_xlabel("Feature value")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_bone_vs_air_means(df: pd.DataFrame, feature_cols: List[str], path: Path) -> None:
    bone_mean = df[feature_cols[:N_BONE_FEATURES]].replace(-0.25, 0).mean(axis=0)
    air_mean = df[
        feature_cols[N_BONE_FEATURES : N_BONE_FEATURES + N_AIR_FEATURES]
    ].replace(-0.25, 0).mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(bone_mean.values, color="saddlebrown")
    axes[0].set_title("Mean Bone Histogram (across dataset)")
    axes[1].plot(air_mean.values, color="teal")
    axes[1].set_title("Mean Air Histogram (across dataset)")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
