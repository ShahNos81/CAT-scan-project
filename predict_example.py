#!/usr/bin/env python3
"""
Example inference script for the trained CT slice region classifier.

Loads the saved best sklearn model (or CNN checkpoint) and predicts anatomical
region for sample slices from the dataset or from a CSV row.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd

from src.load_data import assign_anatomical_labels, load_raw_dataframe
from src.preprocess import features_to_cnn_tensor, handle_missing_and_outliers
from src.utils import MODELS_DIR, get_feature_columns


def load_sklearn_bundle(path: Path):
    """Load joblib artifact (plain estimator or dict bundle)."""
    artifact = joblib.load(path)
    if isinstance(artifact, dict) and "model" in artifact:
        return artifact["model"], artifact.get("model_name", "unknown")
    return artifact, path.stem


def predict_sklearn(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    preds = model.predict(X)
    proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
    return preds, proba


def predict_cnn(X_scaled: np.ndarray, checkpoint_path: Path) -> tuple[np.ndarray, np.ndarray]:
    import torch

    from src.train import _build_cnn

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    n_classes = ckpt["n_classes"]
    class_names = ckpt["class_names"]

    model = _build_cnn(n_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tensor = torch.tensor(features_to_cnn_tensor(X_scaled), dtype=torch.float32)
    with torch.no_grad():
        logits = model(tensor)
        proba = torch.softmax(logits, dim=1).numpy()
        preds = logits.argmax(1).numpy()

    return preds, proba, class_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict anatomical region for CT slices")
    parser.add_argument(
        "--model",
        choices=["sklearn", "cnn", "auto"],
        default="auto",
        help="Which saved model to use",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=5,
        help="Number of random slices to predict (demo)",
    )
    args = parser.parse_args()

    df = load_raw_dataframe()
    feature_cols = get_feature_columns()
    sample = df.sample(n=args.n_samples, random_state=0)

    X_df = handle_missing_and_outliers(sample[feature_cols])

    sklearn_path = MODELS_DIR / "best_model.joblib"
    cnn_path = MODELS_DIR / "cnn_histogram.pt"

    use_cnn = args.model == "cnn" or (
        args.model == "auto" and not sklearn_path.exists() and cnn_path.exists()
    )

    if use_cnn and cnn_path.exists():
        # CNN expects scaled features — fit scaler on full data for demo consistency
        from sklearn.preprocessing import StandardScaler

        full_X = handle_missing_and_outliers(df[feature_cols])
        scaler = StandardScaler().fit(full_X)
        X_scaled = scaler.transform(X_df)

        preds, proba, class_names = predict_cnn(X_scaled, cnn_path)
        label_names = class_names
    elif sklearn_path.exists():
        artifact = joblib.load(sklearn_path)
        model = artifact["model"] if isinstance(artifact, dict) else artifact
        name = artifact.get("model_name", "sklearn") if isinstance(artifact, dict) else "sklearn"
        scaler = artifact.get("scaler") if isinstance(artifact, dict) else None
        label_encoder = artifact.get("label_encoder") if isinstance(artifact, dict) else None
        print(f"Loaded sklearn model: {name}")

        if scaler is not None:
            X_in = scaler.transform(X_df)
        else:
            X_in = X_df.values

        preds, proba = predict_sklearn(model, X_in)
        label_names = (
            list(label_encoder.classes_)
            if label_encoder is not None
            else sorted(assign_anatomical_labels(sample["reference"]).unique())
        )
    else:
        raise FileNotFoundError(
            f"No trained model found. Run `python main.py` first.\n"
            f"  Expected: {sklearn_path} or {cnn_path}"
        )

    print("\n--- Prediction examples ---")
    for i, (_, row) in enumerate(sample.iterrows()):
        pred_idx = int(preds[i])
        pred_label = label_names[pred_idx] if pred_idx < len(label_names) else pred_idx
        true_ref = row["reference"]
        true_region = assign_anatomical_labels(
            pd.Series([true_ref]), task="multiclass"
        ).iloc[0]
        conf = float(proba[i].max()) if proba is not None else float("nan")
        print(
            f"Slice {i + 1}: predicted={pred_label} (conf={conf:.3f}) | "
            f"true_region={true_region} | axial_ref={true_ref:.1f}"
        )


if __name__ == "__main__":
    main()
