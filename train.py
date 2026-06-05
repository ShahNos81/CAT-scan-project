"""
Train classical ML models and a PyTorch CNN on CT histogram features.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from src.evaluate import (
    build_comparison_table,
    compute_metrics,
    plot_feature_importance,
    plot_training_curves,
    run_cross_validation,
    save_evaluation_report,
)
from src.preprocess import SplitData, features_to_cnn_tensor, get_cv_splits
from src.utils import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_STATE, save_json

logger = logging.getLogger("ucl_ct")


@dataclass
class TrainingResult:
    """Results from training a single model."""

    name: str
    model: Any
    metrics: Dict[str, float] = field(default_factory=dict)
    cv_metrics: Dict[str, float] = field(default_factory=dict)
    y_pred: Optional[np.ndarray] = None
    y_proba: Optional[np.ndarray] = None
    history: Optional[Dict[str, List[float]]] = None
    train_time_sec: float = 0.0


def _get_sklearn_models(n_classes: int) -> Dict[str, Any]:
    """Define baseline sklearn / XGBoost classifiers."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            multi_class="multinomial",
            solver="lbfgs",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob" if n_classes > 2 else "binary:logistic",
            eval_metric="mlogloss" if n_classes > 2 else "logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        ),
        "svm": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }


def train_sklearn_model(
    name: str,
    model: Any,
    split: SplitData,
    X_full: np.ndarray,
    y_full: np.ndarray,
    groups: np.ndarray,
    class_names: List[str],
    run_cv: bool = True,
) -> TrainingResult:
    """Fit one classical model and evaluate on the held-out test set."""
    t0 = time.perf_counter()
    model.fit(split.X_train, split.y_train)
    train_time = time.perf_counter() - t0

    y_pred = model.predict(split.X_test)
    y_proba = model.predict_proba(split.X_test) if hasattr(model, "predict_proba") else None

    metrics = compute_metrics(split.y_test, y_pred, y_proba)
    cv_metrics: Dict[str, float] = {}
    if run_cv:
        cv_splits = get_cv_splits(X_full, y_full, groups, n_splits=5)
        cv_metrics = run_cross_validation(model, X_full, y_full, cv_splits)

    result = TrainingResult(
        name=name,
        model=model,
        metrics={**metrics, **cv_metrics},
        cv_metrics=cv_metrics,
        y_pred=y_pred,
        y_proba=y_proba,
        train_time_sec=train_time,
    )

    save_evaluation_report(name, split.y_test, y_pred, class_names, result.metrics, y_proba)
    logger.info(
        "%s — test F1=%.4f, accuracy=%.4f (%.1fs)",
        name,
        metrics["f1"],
        metrics["accuracy"],
        train_time,
    )
    return result


def train_all_classical_models(
    split: SplitData,
    X_full: np.ndarray,
    y_full: np.ndarray,
    groups: np.ndarray,
    class_names: List[str],
) -> Dict[str, TrainingResult]:
    """Train Logistic Regression, Random Forest, XGBoost, and SVM."""
    n_classes = len(class_names)
    models = _get_sklearn_models(n_classes)
    results: Dict[str, TrainingResult] = {}

    for name, model in models.items():
        logger.info("Training %s ...", name)
        results[name] = train_sklearn_model(
            name, model, split, X_full, y_full, groups, class_names
        )

    comparison = build_comparison_table({k: v.metrics for k, v in results.items()})
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    logger.info("Model comparison saved to reports/model_comparison.csv")
    return results


# ---------------------------------------------------------------------------
# PyTorch CNN
# ---------------------------------------------------------------------------

def _build_cnn(n_classes: int, dropout: float = 0.3):
    """Small custom CNN for 2×16×15 histogram tensors (ResNet-style blocks)."""
    import torch
    import torch.nn as nn

    class ConvBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.block(x)

    class HistogramCNN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                ConvBlock(2, 32),
                nn.MaxPool2d(2),
                ConvBlock(32, 64),
                nn.MaxPool2d(2),
                ConvBlock(64, 128),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(128, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout / 2),
                nn.Linear(64, n_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.classifier(self.features(x))

    return HistogramCNN()


def train_cnn(
    split: SplitData,
    class_names: List[str],
    epochs: int = 30,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    patience: int = 7,
    use_augmentation: bool = True,
) -> TrainingResult:
    """Train the histogram CNN with early stopping on validation loss."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset, TensorDataset

    from src.preprocess import HistogramAugmenter

    class AugmentedHistogramDataset(Dataset):
        """Apply light noise augmentation on scaled histogram features."""

        def __init__(self, X_flat: np.ndarray, y: np.ndarray, augment: bool) -> None:
            self.X_flat = X_flat
            self.y = y
            self._aug = HistogramAugmenter() if augment else None

        def __len__(self) -> int:
            return len(self.y)

        def __getitem__(self, idx: int):
            x = self.X_flat[idx]
            if self._aug is not None:
                x = self._aug(x)
            tensor = features_to_cnn_tensor(x.reshape(1, -1))[0]
            return (
                torch.tensor(tensor, dtype=torch.float32),
                torch.tensor(self.y[idx], dtype=torch.long),
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_classes = len(class_names)

    X_val_t = features_to_cnn_tensor(split.X_val)
    X_test_t = features_to_cnn_tensor(split.X_test)

    val_x = torch.tensor(X_val_t, dtype=torch.float32)
    val_y = torch.tensor(split.y_val, dtype=torch.long)
    test_x = torch.tensor(X_test_t, dtype=torch.float32)

    train_loader = DataLoader(
        AugmentedHistogramDataset(split.X_train, split.y_train, use_augmentation),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size)

    model = _build_cnn(n_classes).to(device)
    class_weights = compute_class_weight(
        "balanced", classes=np.arange(n_classes), y=split.y_train
    )
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_loss = float("inf")
    best_state = None
    stale_epochs = 0
    t0 = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(yb)
            train_correct += (logits.argmax(1) == yb).sum().item()
            train_total += len(yb)

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * len(yb)
                val_correct += (logits.argmax(1) == yb).sum().item()
                val_total += len(yb)

        tl = train_loss / max(train_total, 1)
        vl = val_loss / max(val_total, 1)
        ta = train_correct / max(train_total, 1)
        va = val_correct / max(val_total, 1)
        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)
        scheduler.step(vl)

        logger.info(
            "CNN epoch %d/%d — train_loss=%.4f val_loss=%.4f val_acc=%.4f",
            epoch + 1,
            epochs,
            tl,
            vl,
            va,
        )

        if vl < best_val_loss:
            best_val_loss = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                logger.info("Early stopping at epoch %d", epoch + 1)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    train_time = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        logits = model(test_x.to(device))
        y_proba = torch.softmax(logits, dim=1).cpu().numpy()
        y_pred = logits.argmax(1).cpu().numpy()

    metrics = compute_metrics(split.y_test, y_pred, y_proba)
    plot_training_curves(history, save_path=FIGURES_DIR / "cnn_training_curves.png")
    save_evaluation_report("cnn", split.y_test, y_pred, class_names, metrics, y_proba)

    checkpoint = {
        "state_dict": model.state_dict(),
        "n_classes": n_classes,
        "class_names": class_names,
    }
    torch_path = MODELS_DIR / "cnn_histogram.pt"
    import torch as _torch

    _torch.save(checkpoint, torch_path)
    logger.info("Saved CNN weights to %s", torch_path)

    return TrainingResult(
        name="cnn",
        model=model,
        metrics=metrics,
        y_pred=y_pred,
        y_proba=y_proba,
        history=history,
        train_time_sec=train_time,
    )


def tune_best_classical_model(
    best_name: str,
    split: SplitData,
    class_names: List[str],
    use_optuna: bool = True,
    n_trials: int = 25,
) -> TrainingResult:
    """
    Hyperparameter tuning for the best classical model (GridSearchCV or Optuna).
    """
    n_classes = len(class_names)
    logger.info("Tuning hyperparameters for %s ...", best_name)

    if best_name == "random_forest" and use_optuna:
        return _tune_rf_optuna(split, class_names, n_trials)

    param_grids = {
        "logistic_regression": {
            "C": [0.01, 0.1, 1.0, 10.0],
            "solver": ["lbfgs"],
        },
        "random_forest": {
            "n_estimators": [100, 200, 400],
            "max_depth": [10, 20, None],
            "min_samples_leaf": [1, 2, 4],
        },
        "xgboost": {
            "n_estimators": [200, 400],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1],
        },
        "svm": {
            "C": [0.1, 1.0, 10.0],
            "gamma": ["scale", "auto", 0.01, 0.1],
        },
    }

    base_models = _get_sklearn_models(n_classes)
    if best_name not in base_models:
        logger.warning("No tuning grid for %s; skipping.", best_name)
        return TrainingResult(name=best_name, model=base_models.get("random_forest"))

    grid = GridSearchCV(
        base_models[best_name],
        param_grids[best_name],
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
        verbose=1,
    )
    t0 = time.perf_counter()
    grid.fit(split.X_train, split.y_train)
    tuned = grid.best_estimator_
    train_time = time.perf_counter() - t0

    y_pred = tuned.predict(split.X_test)
    y_proba = tuned.predict_proba(split.X_test)
    metrics = compute_metrics(split.y_test, y_pred, y_proba)
    metrics["best_params"] = grid.best_params_  # type: ignore[assignment]

    save_json(
        {"best_params": grid.best_params_, "best_cv_score": float(grid.best_score_)},
        REPORTS_DIR / f"{best_name}_tuning.json",
    )

    if hasattr(tuned, "feature_importances_"):
        plot_feature_importance(
            tuned.feature_importances_,
            title=f"Feature Importance — tuned {best_name}",
            save_path=FIGURES_DIR / f"{best_name}_feature_importance.png",
        )

    tuned_name = f"{best_name}_tuned"
    save_model_bundle(tuned, split, tuned_name)
    save_evaluation_report(tuned_name, split.y_test, y_pred, class_names, metrics, y_proba)

    return TrainingResult(
        name=tuned_name,
        model=tuned,
        metrics=metrics,
        y_pred=y_pred,
        y_proba=y_proba,
        train_time_sec=train_time,
    )


def _tune_rf_optuna(split: SplitData, class_names: List[str], n_trials: int) -> TrainingResult:
    """Optuna search for Random Forest (often strong on tabular histogram data)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500),
            "max_depth": trial.suggest_int("max_depth", 5, 40),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
        model = RandomForestClassifier(
            **params,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(split.X_train, split.y_train)
        y_pred = model.predict(split.X_val)
        return float(f1_score(split.y_val, y_pred, average="weighted"))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    tuned = RandomForestClassifier(
        **best_params,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    tuned.fit(
        np.vstack([split.X_train, split.X_val]),
        np.concatenate([split.y_train, split.y_val]),
    )

    y_pred = tuned.predict(split.X_test)
    y_proba = tuned.predict_proba(split.X_test)
    metrics = compute_metrics(split.y_test, y_pred, y_proba)

    save_json(
        {"best_params": best_params, "best_val_f1": study.best_value},
        REPORTS_DIR / "random_forest_tuning.json",
    )
    plot_feature_importance(
        tuned.feature_importances_,
        title="Feature Importance — tuned Random Forest",
        save_path=FIGURES_DIR / "random_forest_feature_importance.png",
    )

    save_model_bundle(tuned, split, "random_forest_tuned")

    return TrainingResult(
        name="random_forest_tuned",
        model=tuned,
        metrics=metrics,
        y_pred=y_pred,
        y_proba=y_proba,
    )


def save_model_bundle(model: Any, split: SplitData, model_name: str) -> Path:
    """Persist estimator plus scaler and label encoder for inference."""
    bundle = {
        "model": model,
        "model_name": model_name,
        "scaler": split.scaler,
        "label_encoder": split.label_encoder,
    }
    path = MODELS_DIR / "best_model.joblib"
    joblib.dump(bundle, path)
    joblib.dump(bundle, MODELS_DIR / f"{model_name}.joblib")
    logger.info("Saved model bundle to %s", path)
    return path


def save_best_sklearn_model(result: TrainingResult, split: SplitData) -> Path:
    """Persist the best sklearn model with preprocessing artifacts."""
    return save_model_bundle(result.model, split, result.name)


def select_best_model(results: Dict[str, TrainingResult]) -> str:
    """Return the name of the model with highest test F1."""
    best_name = max(results, key=lambda k: results[k].metrics.get("f1", 0))
    return best_name
