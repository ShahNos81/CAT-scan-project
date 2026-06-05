# UCL CT Slice Classification

Reproducible machine learning project for **anatomical region classification** on the [UCI *Relative Location of CT Slices on Axial Axis*](https://archive.ics.uci.edu/dataset/206/relative+location+of+ct+slices+on+axial+axis) benchmark (Graf et al., 2011). This dataset is widely used in medical imaging ML courses and was produced in collaboration with UCL-related radiotherapy research.

> **Note on the data:** The public benchmark provides **384-dimensional histogram features** per slice (bone + air structures in polar space), not raw DICOM images. The pipeline treats these histograms as tabular features for classical ML and as 2-channel tensors for a small CNN—mirroring how the data is distributed for ML benchmarks.

---

## Project overview

| Step | What it does |
|------|----------------|
| **Load** | Finds `slice_localization_data.csv` locally or downloads from UCI |
| **EDA** | Class balance, axial position distribution, sample histograms |
| **Preprocess** | Handle `-0.25` outside-field markers, clip outliers, standardize, **patient-level splits** |
| **Train** | Logistic Regression, Random Forest, XGBoost, SVM, PyTorch CNN |
| **Evaluate** | Accuracy, precision, recall, F1, ROC-AUC, 5-fold grouped CV, plots |
| **Tune** | GridSearchCV or Optuna on the best classical model |
| **Save** | `models/best_model.joblib`, `models/cnn_histogram.pt`, figures, reports |

### Classification tasks

**Multiclass (default)** — five body regions from continuous axial position (`reference`, 0–180):

| Class | Axial range | Clinical meaning |
|-------|-------------|------------------|
| `head_neck` | 0 – 25 | Head / neck |
| `chest` | 25 – 55 | Thorax |
| `abdomen` | 55 – 95 | Abdomen |
| `pelvis` | 95 – 130 | Pelvis |
| `lower_extremity` | 130 – 180 | Legs / feet |

**Binary** — `--task binary`: `upper_body` vs `lower_body` (threshold at 70).

---

## Dataset description

- **53,500** CT slices from **74 patients** (43 male, 31 female)
- **384 features:** 240 bone histogram bins + 144 air histogram bins
- **Target (original):** continuous slice position on the body axis (0 = top of head, 180 = soles)
- **Missing marker:** `-0.25` = histogram bin outside the image field of view

### How to obtain the data

1. **Already included:** If you cloned this repo with `project/data/slice_localization_data.csv`, you are ready to go.
2. **UCI (official):** [Download page](https://archive.ics.uci.edu/dataset/206/relative+location+of+ct+slices+on+axial+axis) — extract `slice_localization_data.csv` into `project/data/`.
3. **Automatic:** `python main.py` will attempt a UCI download if the file is missing.
4. **Kaggle mirror:** Search Kaggle for *"Relative location of CT slices on axial axis"* and place the CSV in `project/data/`.

---

## Installation

Requires **Python 3.9+**.

```bash
cd project
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

---

## Running the pipeline

### Full end-to-end run

```bash
python main.py
```

This executes EDA → preprocessing → all models → hyperparameter tuning → saves artifacts under `outputs/` and `models/`.

### Useful options

```bash
python main.py --eda-only          # Exploratory plots only
python main.py --task binary       # Binary upper/lower body
python main.py --skip-cnn          # Classical ML only (no PyTorch)
python main.py --quick             # Fewer CNN epochs / Optuna trials
```

### Run individual modules

```bash
python -m src.load_data            # Print dataset summary
python -m src.eda                  # Generate EDA figures
python predict_example.py          # Demo predictions on random slices
```

### Jupyter EDA notebook

```bash
jupyter notebook notebooks/eda.ipynb
```

---

## Project structure

```
project/
├── data/                    # slice_localization_data.csv (not in git if large)
├── src/
│   ├── load_data.py         # Load / download / label creation
│   ├── preprocess.py        # Cleaning, scaling, patient splits, CNN tensors
│   ├── eda.py               # EDA visualizations
│   ├── train.py             # Classical ML + CNN + tuning
│   ├── evaluate.py          # Metrics and plots
│   └── utils.py             # Paths, constants, helpers
├── models/                  # Saved best_model.joblib, cnn_histogram.pt
├── notebooks/
│   └── eda.ipynb            # Interactive exploration
├── outputs/
│   ├── figures/             # Confusion matrices, ROC, training curves
│   └── reports/             # JSON metrics, comparison CSV
├── main.py                  # Single entry point
├── predict_example.py       # Inference demo
├── requirements.txt
└── README.md
```

---

## Interpreting results

### Metrics

- **Accuracy** — fraction of correct region labels (can be misleading if classes are imbalanced).
- **F1 (weighted)** — primary ranking metric; balances precision and recall across classes.
- **ROC-AUC (OvR)** — discrimination ability per class; higher is better.
- **5-fold grouped CV** — patients never appear in both train and validation folds (reduces optimistic bias).

### Key plots (`outputs/figures/`)

| File | Meaning |
|------|---------|
| `class_balance.png` | How many slices per anatomical region |
| `*_confusion_matrix.png` | Which regions get confused (e.g. abdomen vs pelvis) |
| `*_roc.png` / `*_pr.png` | Per-class discrimination |
| `cnn_training_curves.png` | DL overfitting check (val loss rising while train drops) |
| `random_forest_feature_importance.png` | Which histogram bins matter most |

### Clinical intuition

Adjacent regions along the body axis (e.g. abdomen ↔ pelvis) often share similar bone/air patterns, so confusion between neighbors is expected. Patient-level splitting gives a more honest estimate of performance on **new scans** than random slice splits.

---

## References

- Graf, R., et al. (2011). *Relative location of CT slices on axial axis* — UCI ML Repository, ID 206.
- Nikolov et al. (2018). Deep learning for radiotherapy planning (DeepMind–UCLH).

---

## License

Code in this repository is provided for educational use. The UCI dataset has its own citation and usage terms—please cite the original authors in academic work.
