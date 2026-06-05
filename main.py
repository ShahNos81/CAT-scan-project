#!/usr/bin/env python3
"""
End-to-end pipeline for UCL / UCI CT slice anatomical region classification.

Usage:
    python main.py                    # full pipeline
    python main.py --eda-only         # exploratory analysis only
    python main.py --task binary      # upper vs lower body
    python main.py --skip-cnn         # classical ML only (faster)
    python main.py --quick            # smaller CNN / fewer Optuna trials
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when running as a script
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from src.eda import run_eda
from src.load_data import load_dataset, load_raw_dataframe
from src.preprocess import handle_missing_and_outliers, preprocess_and_split
from src.train import (
    save_best_sklearn_model,
    select_best_model,
    train_all_classical_models,
    train_cnn,
    tune_best_classical_model,
)
from src.utils import REPORTS_DIR, ensure_directories, save_json, set_seed, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UCL CT slice classification — full ML/DL pipeline"
    )
    parser.add_argument(
        "--task",
        choices=["multiclass", "binary"],
        default="multiclass",
        help="Classification task (default: 5 anatomical regions)",
    )
    parser.add_argument("--eda-only", action="store_true", help="Run EDA and exit")
    parser.add_argument("--skip-cnn", action="store_true", help="Skip PyTorch CNN training")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Faster run: fewer CNN epochs and Optuna trials",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logging()
    set_seed(args.seed)
    ensure_directories()

    logger.info("=== UCL CT Slice Classification Pipeline ===")
    logger.info("Task: %s", args.task)

    # ------------------------------------------------------------------ EDA
    logger.info("--- Step 1: Exploratory Data Analysis ---")
    eda_summary = run_eda()
    save_json(eda_summary, REPORTS_DIR / "eda_summary.json")
    logger.info(
        "Dataset: %d slices, %d patients, %d features",
        eda_summary["n_rows"],
        eda_summary["n_patients"],
        eda_summary["n_features"],
    )

    if args.eda_only:
        logger.info("EDA complete (--eda-only). Figures in outputs/figures/")
        return

    # ---------------------------------------------------------- Load & split
    logger.info("--- Step 2: Load data and create patient-level splits ---")
    X_df, y, patient_ids = load_dataset(task=args.task)
    X_clean = handle_missing_and_outliers(X_df)
    split = preprocess_and_split(X_clean, y, patient_ids)

    class_names = list(split.label_encoder.classes_)
    logger.info("Classes: %s", class_names)

    # Full arrays for grouped cross-validation (scaled, all patients)
    from sklearn.preprocessing import StandardScaler

    scaler_full = StandardScaler()
    X_full = scaler_full.fit_transform(X_clean)
    y_full = split.label_encoder.transform(y.astype(str))

    # ---------------------------------------------------------------- Train
    logger.info("--- Step 3: Train classical ML models ---")
    classical_results = train_all_classical_models(
        split, X_full, y_full, patient_ids, class_names
    )

    if not args.skip_cnn:
        logger.info("--- Step 4: Train CNN on histogram tensors ---")
        cnn_epochs = 10 if args.quick else 30
        cnn_result = train_cnn(
            split,
            class_names,
            epochs=cnn_epochs,
            patience=5 if args.quick else 7,
        )
        classical_results["cnn"] = cnn_result

    # ------------------------------------------------------------- Select best
    logger.info("--- Step 5: Select and tune best model ---")
    best_name = select_best_model(classical_results)
    logger.info("Best model by test F1: %s", best_name)

    n_trials = 10 if args.quick else 25
    if best_name != "cnn":
        tuned = tune_best_classical_model(
            best_name.replace("_tuned", ""),
            split,
            class_names,
            use_optuna=(best_name.startswith("random_forest")),
            n_trials=n_trials,
        )
        save_best_sklearn_model(tuned, split)
    else:
        logger.info("CNN selected — weights saved as models/cnn_histogram.pt")

    # Final summary
    all_metrics = {k: v.metrics for k, v in classical_results.items()}
    save_json(all_metrics, REPORTS_DIR / "all_model_metrics.json")

    logger.info("=== Pipeline complete ===")
    logger.info("Figures: outputs/figures/")
    logger.info("Reports: outputs/reports/")
    logger.info("Models:  models/")
    logger.info("Run predictions: python predict_example.py")


if __name__ == "__main__":
    main()
