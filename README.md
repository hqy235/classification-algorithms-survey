# Reproduction Materials for "A Survey of Classification Algorithms in Pattern Recognition"

This repository contains the code, data, fixed dependencies, and final figures
used in the course paper *A Survey of Classification Algorithms in Pattern
Recognition*. The files in `main` are synchronized with the final submitted
version of the paper.

## Contents

| File | Description |
|------|-------------|
| `gen_figs.py` | Reads the archived Iris snapshot, regenerates both experimental figures, prints the cross-validation accuracies and ARI/NMI values, and writes the final PNG files. |
| `iris.csv` | Self-contained 150-row snapshot of the real Iris dataset used by every experiment. |
| `fig_boundaries.png` | Final decision-boundary figure for four classifiers on the 2-D PCA projection. |
| `fig_clustdr.png` | Final clustering comparison for raw 4-D features, PCA, and t-SNE. |
| `requirements.txt` | Exact Python package versions used to generate the submitted figures and metrics. |

## Reproduce

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python gen_figs.py
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

The script reads `iris.csv` directly and does not use scikit-learn's bundled
copy of the dataset. For visualization only, K-means cluster colors are matched
to the true species by maximum overlap; ARI and NMI are computed from the
original, unaligned cluster labels.

## Reported Values

Five-fold stratified cross-validation accuracy:

| Feature space | Logistic regression | SVM (RBF) | kNN | Decision tree |
|---|---:|---:|---:|---:|
| Standardized 4-D | 0.960 +/- 0.013 | 0.953 +/- 0.016 | 0.960 +/- 0.025 | 0.933 +/- 0.042 |
| 2-D PCA | 0.920 +/- 0.027 | 0.900 +/- 0.037 | 0.887 +/- 0.027 | 0.873 +/- 0.025 |

Cluster agreement with the true Iris species:

| Feature space | ARI | NMI |
|---|---:|---:|
| Raw 4-D | 0.620 | 0.659 |
| PCA 2-D | 0.620 | 0.659 |
| t-SNE 2-D | 0.630 | 0.666 |

The LaTeX source and PDF are intentionally kept outside this reproduction
repository.
