# Stage 1 checkpoint (Lab 6 demo) — Data, baselines, MLP, CNN

Frozen snapshot of the AISE 4010 course project **as it stood for the Stage-1 demo**. It is self-contained: one
executed notebook, its figures, its grid-search tables, its frozen checkpoints and a one-second smoke test.

**Notebook:** [`AISE4010_Project_GroupNN_Stage1.ipynb`](AISE4010_Project_GroupNN_Stage1.ipynb) — committed with all
outputs visible, runs top-to-bottom.

The project continues in the full notebook one level up (`../AISE4010_Project_GroupNN.ipynb`), which adds the
recurrent family, TCN and Transformer under this same protocol. Nothing from Stage 2 or 3 is referenced here.

## Problem
| | |
|---|---|
| Dataset | Human Activity Recognition Using Smartphones, UCI id 240 (verified pool #14) |
| Target | activity ∈ {WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING} |
| Inputs | 9 raw inertial channels (body acc xyz [g], gyro xyz [rad/s], total acc xyz [g]) at 50 Hz |
| Lookback / horizon | 128 samples (2.56 s) / h = 0 — label the current window; one decision every 1.28 s |
| Resampling rule | none — the sensors run at a constant 50 Hz and windows are already uniform (128 × 9) |
| Split | subject-wise, time order preserved: 16 train / 5 validation / 9 official test subjects |
| Selection metric | mean validation macro-F1 over seeds 42–44 |

## Stage-1 results
Every model sees identical windows, split, loss, metrics and validation protocol. Selection used **validation
subjects only**; the test column is the frozen checkpoint snapshot required for the demo and fed back into nothing.

| Model | Val macro-F1 | Test acc. | Test macro-F1 | Params | Train (s) | CPU latency (ms/window) | Err. red. vs majority |
|---|---|---|---|---|---|---|---|
| Majority class | 0.057 | 0.182 | 0.051 | 0 | 0.05 | 0.06 | — |
| Logistic regression (201 features) | 0.922 | **0.921** | **0.922** | 1.2 k | 0.09 | 0.12 | 90.3 % |
| Random forest (201 features) | 0.901 | 0.891 | 0.890 | 70 k nodes | 0.74 | 13.39 | 86.7 % |
| MLP (tuned) | 0.887 | 0.889 | 0.888 | 297 k | 0.58 | 0.013 | 86.5 % |
| **CNN (tuned, Stage-1 selection)** | **0.924** | 0.901 | 0.902 | 80 k | 1.98 | 0.17 | 87.9 % |

*Val macro-F1 is the seed-42 model shown in Table 8a; the CNN's 3-seed mean is 0.9229 ± 0.0102 and the MLP's is
0.8867 ± 0.0003 (Tables 6–7).*

* **Conclusion.** The CNN is the strongest learned model on validation with ~4× fewer parameters than the best MLP —
  local, shift-invariant filters suit 2.56 s inertial windows better than a flattened MLP.
* **Unresolved risk.** 85 % of validation errors are SITTING ↔ STANDING, two static postures separated only by a
  subject-dependent gravity orientation; and with 5 validation subjects, per-subject accuracy ranges 0.69–1.00, so
  rankings between close models are noisy. Stage 2 addresses both.
* **Leakage control, measured.** The same random forest scores 0.978 validation accuracy under a random window split
  but 0.890 under the subject-wise split (Table 4) — the 50 %-overlapping neighbours really do leak.

## Note on the split (expect a question at the demo)
The handout asks for a chronological split. We use a **subject-wise split with time order preserved inside each
subject**, and the notebook (§2.1) justifies it with its own evidence:
1. **There is no global timeline** — the release has no timestamps, only per-subject sessions.
2. **A chronological cut would be class-incomplete** — every subject performs activities in the same fixed protocol
   order (Fig. 3), so the last 20 % of each session contains only the final activities.
3. **A random split leaks** — consecutive windows share 64 of 128 samples (Table 4 quantifies it).

Time is still never shuffled, no future information reaches any model, and the operational target (a *new* user) is
what the split measures.

## Repository layout
```
AISE4010_Project_GroupNN_Stage1.ipynb   executed Stage-1 notebook (single source of truth)
requirements.txt                        pinned dependencies (no HPO library needed at this stage)
data/README.md                          how to obtain / place the dataset (raw data not committed)
models/                                 frozen Stage-1 checkpoints + training-only preprocessing state
  stage1_selected.pt|json                 the Stage-1 neural selection (CNN) + config + lock metadata
  stage1_best_MLP.pt|json                 best MLP configuration
  stage1_best_CNN.pt|json                 best CNN configuration
  preprocessing.json                      median imputer + per-channel scaler fitted on training subjects only
artifacts/                              grid_MLP.csv, grid_CNN.csv, stage1_test_snapshot.csv, stage1_runs_log.csv
figures/                                Figs. 1–7, written by the notebook cells
```
`artifacts/cache/` (one checkpoint per training run) is git-ignored — the notebook regenerates it in ~2.5 minutes.

## Setup and run order
```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
Data: the notebook looks for `../data/UCI HAR Dataset/`, then `data/UCI HAR Dataset/`, and downloads it from UCI if
neither exists. See [`data/README.md`](data/README.md).

1. Open the notebook with that kernel and run `Kernel → Restart & Run All`, or headless:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace AISE4010_Project_GroupNN_Stage1.ipynb
   ```
2. Sections run in lab order: §0 setup → §1 data/EDA → §2 split → §3 baselines → §4 protocol → §5 MLP → §6 CNN →
   §7 comparison → §8 checkpoints and smoke test.

| Scenario | Time |
|---|---|
| Full run from an empty cache (86 training runs) | **2 min 33 s** measured on Apple M5 (MPS) |
| Re-render with a populated `artifacts/cache/` | < 1 min |
| §0–§4 plus the §8 smoke test (demo path, no training) | ~20 s |

## For the TA
* **Verify the pipeline without retraining:** run §0–§4, then the smoke-test cell in §8. It re-reads the raw files,
  rebuilds preprocessing and the selected CNN *from disk only*, reproduces the 64 predictions recorded at save time,
  and takes one optimiser step — about a second.
* **Every exhibit is a notebook cell:** Figs. 1–7 and Tables 1–8 are produced by labelled cells and also written to
  `figures/` and `artifacts/`.
* **Every training run is logged:** `artifacts/stage1_runs_log.csv` has one row per model × configuration × seed with
  config, parameters, epochs, best epoch, training time and validation metrics.
* **Reproducibility:** `SEED = 42`, grid configurations trained with seeds 42–44, environment recorded in §0.
  Training used the PyTorch MPS backend, whose kernels are not bit-wise deterministic, so a full retrain can move
  metrics in the third decimal; the committed cache reproduces the shown outputs exactly.

## Stage-1 commit
Stage-1 work was committed incrementally on `main` (commits `55992e9` → `1ed711e`); the Stage-1 demo state is
commit `1ed711e`. The git hash printed inside the notebook is the working-tree state when it was executed, before
the work was committed to this repository, so it does not match a commit on `main`.
