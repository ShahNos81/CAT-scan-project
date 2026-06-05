"""
Model evaluation metrics, plots, and comparison tables.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_validate
from sklearn.preprocessing import label_binarize

from src.utils import FIGURES_DIR, REPORTS_DIR, save_json

logger = logging.getLogger("ucl_ct")


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    average: str = "weighted",
) -> Dict[str, float]:
    """Compute standard classification metrics."""
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }
    if y_proba is not None and y_proba.ndim == 2 and y_proba.shape[1] > 1:
        n_classes = y_proba.shape[1]
        try:
            if n_classes == 2:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(
                        y_true,
                        y_proba,
                        multi_class="ovr",
                        average=average,
                    )
                )
        except ValueError:
            metrics["roc_auc"] = float("nan")
    return metrics


def run_cross_validation(
    model: ClassifierMixin,
    X: np.ndarray,
    y: np.ndarray,
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    scoring: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Manual CV using precomputed patient-grouped splits."""
    scoring = scoring or ["accuracy", "f1_weighted", "precision_weighted", "recall_weighted"]
    cv = [(train_idx, test_idx) for train_idx, test_idx in cv_splits]
    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        error_score="raise",
    )
    summary = {}
    for key, values in results.items():
        if key.startswith("test_"):
            metric_name = key.replace("test_", "cv_")
            summary[f"{metric_name}_mean"] = float(np.mean(values))
            summary[f"{metric_name}_std"] = float(np.std(values))
    return summary


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[Path] = None,
) -> Path:
    """Plot and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()

    save_path = save_path or FIGURES_DIR / "confusion_matrix.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_roc_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
    title: str = "ROC Curves (One-vs-Rest)",
    save_path: Optional[Path] = None,
) -> Path:
    """Plot per-class and micro-average ROC curves."""
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()

    save_path = save_path or FIGURES_DIR / "roc_curves.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_precision_recall_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    class_names: List[str],
    title: str = "Precision-Recall Curves",
    save_path: Optional[Path] = None,
) -> Path:
    """Plot per-class precision-recall curves."""
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(class_names):
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
        ax.plot(recall, precision, label=name)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()

    save_path = save_path or FIGURES_DIR / "precision_recall_curves.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_training_curves(
    history: Dict[str, List[float]],
    title: str = "CNN Training Curves",
    save_path: Optional[Path] = None,
) -> Path:
    """Plot loss and accuracy curves for deep learning training."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(history["train_acc"], label="Train")
    axes[1].plot(history["val_acc"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.suptitle(title)
    plt.tight_layout()

    save_path = save_path or FIGURES_DIR / "cnn_training_curves.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: Optional[List[str]] = None,
    top_k: int = 30,
    title: str = "Top Feature Importances",
    save_path: Optional[Path] = None,
) -> Path:
    """Bar plot of top-k feature importances (tree-based models)."""
    idx = np.argsort(importances)[::-1][:top_k]
    values = importances[idx]
    names = [feature_names[i] if feature_names else f"f{i}" for i in idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=values, y=names, ax=ax, palette="viridis")
    ax.set_xlabel("Importance")
    ax.set_title(title)
    plt.tight_layout()

    save_path = save_path or FIGURES_DIR / "feature_importance.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def build_comparison_table(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Rank models by F1 score."""
    rows = []
    for name, metrics in results.items():
        row = {"model": name, **metrics}
        rows.append(row)
    df = pd.DataFrame(rows)
    if "f1" in df.columns:
        df = df.sort_values("f1", ascending=False)
    df["rank"] = range(1, len(df) + 1)
    return df


def save_evaluation_report(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    metrics: Dict[str, float],
    y_proba: Optional[np.ndarray] = None,
) -> None:
    """Save metrics JSON, classification report, and standard plots."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = model_name.replace(" ", "_").lower()

    save_json(metrics, REPORTS_DIR / f"{prefix}_metrics.json")

    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )
    (REPORTS_DIR / f"{prefix}_classification_report.txt").write_text(
        report, encoding="utf-8"
    )

    plot_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        title=f"Confusion Matrix — {model_name}",
        save_path=FIGURES_DIR / f"{prefix}_confusion_matrix.png",
    )

    if y_proba is not None:
        plot_roc_curves(
            y_true,
            y_proba,
            class_names,
            save_path=FIGURES_DIR / f"{prefix}_roc.png",
        )
        plot_precision_recall_curves(
            y_true,
            y_proba,
            class_names,
            save_path=FIGURES_DIR / f"{prefix}_pr.png",
        )

    logger.info("Saved evaluation report for %s", model_name)
