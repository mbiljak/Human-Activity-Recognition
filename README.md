# AISE 4010 Course Project — Human Activity Recognition from Smartphone Inertial Signals (Group 6)

End-to-end deep-learning pipeline for **window-level activity recognition** on the UCI HAR dataset:
traditional baselines → MLP → CNN → RNN/LSTM/GRU → TCN → Transformer, under one controlled,
leakage-free, subject-wise protocol with grid search and Optuna HPO on validation data only, a locked
finalist evaluated once on the untouched test subjects, and time–frequency, failure, uncertainty,
robustness and deployment analyses.

**Final notebook: [`AISE4010_Project_Group06.ipynb`](AISE4010_Project_Group06.ipynb).** All modelling, analysis
and figure-generation code is in this one notebook. It is committed after a full restart-and-run-all, with its outputs.

## Group 6
| Member | GitHub |
|---|---|
| Marcus Biljak | [@mbiljak](https://github.com/mbiljak) |
| Ahmed Wessam Mahmoud | [@ahmedwessam-cell](https://github.com/ahmedwessam-cell) |
| Aditya Mankotia | [@amankot4](https://github.com/amankot4) |
| Pranav Joshi | [@Pranav9786](https://github.com/Pranav9786) |

## Problem
| | |
|---|---|
| Dataset | Human Activity Recognition Using Smartphones, UCI id 240 (verified pool #14) — source: <https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones> |
| Target | activity ∈ {WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING} |
| Inputs | 9 raw inertial channels (body acc xyz [g], gyro xyz [rad/s], total acc xyz [g]) at 50 Hz |
| Lookback / horizon | 128 samples (2.56 s) / h = 0 (label the current window), hop 1.28 s |
| Split | subject-wise, time order preserved: 16 train / 5 validation / 9 official test subjects |
| Selection metric | mean validation macro-F1 over 3 seeds |

## Results
Locked finalist: **CNN-Optuna** (4 conv blocks, 64 filters, kernel 9, dropout 0.58, lr 1.6e-3), selected on
validation only and evaluated once on the 9 held-out test subjects (2,947 windows).

| Model | Val macro-F1 (3-seed mean) | Test accuracy | Test macro-F1 | Test acc. 95% subject-bootstrap CI | Params |
|---|---|---|---|---|---|
| Majority class | 0.057 | 0.182 | 0.051 | – | 0 |
| Logistic regression (features) | 0.922 | **0.921** | **0.922** | [0.850, 0.969] | 1.2 k |
| Random forest (features) | 0.901 | 0.891 | 0.890 | [0.836, 0.938] | 70 k nodes |
| MLP | 0.887 | 0.889 | 0.888 | [0.777, 0.963] | 297 k |
| CNN | 0.923 | 0.901 | 0.902 | [0.802, 0.968] | 80 k |
| RNN | 0.868 | 0.868 | 0.866 | [0.761, 0.945] | 19 k |
| LSTM | 0.921 | 0.884 | 0.885 | [0.778, 0.961] | 72 k |
| GRU | 0.906 | 0.869 | 0.868 | [0.753, 0.958] | 40 k |
| TCN | 0.922 | 0.901 | 0.902 | [0.804, 0.964] | 190 k |
| Transformer (patch) | 0.920 | 0.891 | 0.889 | [0.803, 0.953] | 111 k |
| CNN, Stage-2 refined grid | 0.922 | 0.920 | 0.920 | [0.838, 0.974] | 143 k |
| **CNN-Optuna (finalist)** | **0.930** | **0.902** | **0.902** | [0.804, 0.966] | 117 k |

* **Project target (≥ 80 % accuracy) met:** 90.2 % for the locked finalist; 90.7 ± 0.8 % across 5 seeds.
* The finalist is statistically tied with logistic regression on clean data (paired Δacc CI [−4.6, +0.2] pt) but far
  more robust: at noise 0.25 × channel std it keeps 89.7 % vs 59.7 % for logistic regression, and it loses only 4 pt
  without the gyroscope.
* Failure regimes: SITTING ↔ STANDING (67 % of errors) and two atypical users (subjects 9 and 10: 76 % and 59 %).

Source: notebook Tables 18 and 22a (`artifacts/final_test_table.csv`).

## Repository layout
```
AISE4010_Project_Group06.ipynb   final executed notebook (single source of truth)
requirements.txt                 pinned dependencies (Python 3.12)
data/README.md                   how to obtain / place the dataset (raw data is not committed)
models/                          locked finalist (+config), training-only preprocessing state, best model of every family
artifacts/                       CSV evidence: every grid/HPO trial, stage snapshots, final test table, log of every training run
figures/                         every figure, written by the notebook cells (same Fig. numbers as the report)
AISE4010_Final_Report.pdf        final four-page report
stage1_demo/                     Stage-1 (Lab 6) checkpoint package, as demonstrated
stage2_demo/                     Stage-2 (Lab 9) checkpoint package, as demonstrated
stage3_demo/                     Stage-3 (Lab 11) final demonstration package
```
Each stage folder is self-contained (its own notebook, README, figures, tables and checkpoints) so every
checkpoint stays runnable and reviewable on its own. `data/` contents and `artifacts/cache/` (per-run training
checkpoints) are regenerated locally and are git-ignored.

## Setup
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Data: run the notebook (it downloads the zip from UCI if `data/UCI HAR Dataset/` is missing) or follow
[`data/README.md`](data/README.md).

## Run order
1. Open `AISE4010_Project_Group06.ipynb` with the `.venv` kernel.
2. `Kernel → Restart & Run All` (or headless:
   `jupyter nbconvert --to notebook --execute --inplace AISE4010_Project_Group06.ipynb`).
3. Sections run in lab order: §0 setup → §1–7 Stage 1 → §8–10 Stage 2 → §11–18 Stage 3.
4. For a live demo without retraining, run §0–§4 and then the **smoke test** cell in §17.

## Expected runtime (Apple M5, PyTorch MPS)
| Scenario | Time |
|---|---|
| Re-render with populated `artifacts/cache/` | ≈ 3–5 min (no training; bootstrap, latency and robustness cells run) |
| From scratch (315 neural training runs, 29 min recorded training time) | ≈ 40–45 min |
| Smoke test only (§0–§4 + §17 smoke-test cell) | < 1 min |

On CPU-only machines expect several times longer (recurrent models are the slowest).

## Reproducibility notes
* Seeds are fixed (`SEED = 42`; grid/HPO configurations use seeds 42–44) and recorded with each run.
* Training used the PyTorch MPS backend (Apple silicon). MPS kernels are not bit-wise deterministic, so
  full retraining can move metrics in the third decimal; a populated `artifacts/cache/` reproduces the
  committed outputs exactly. Set `FORCE_RETRAIN = True` in §0 to ignore the cache.
* All paths are relative; no credentials or absolute paths are used.

## Staged development
| Stage | Demo | Commits on `main` | Folder |
|---|---|---|---|
| 1 | Lab 6 (Oct 25) | `55992e9` → `1ed711e` | `stage1_demo/` |
| 2 | Lab 9 (Nov 15–16) | `61eb8d6` → `fa16efd` | `stage2_demo/` |
| 3 | Lab 11 (Nov 25) | `141b4b7` → `b156288` | `stage3_demo/` |
| Final | Submission | the commit adding this README | repository root |

The git hash the notebooks print in §0 is the working-tree state when they were executed, which may differ from the
commit that contains them.

## Final commit
The final notebook, results and report are in commit `c62a43e`. The only later commit adds this section, and its
hash is the one recorded in the course submission (the tip of `main`).

## Report
[`AISE4010_Final_Report.pdf`](AISE4010_Final_Report.pdf) (4 pages).

## Citation
D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity
Recognition Using Smartphones.* ESANN 2013.
