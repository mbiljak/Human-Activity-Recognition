# Stage 2 checkpoint (Lab 9 demo) — recurrent family, TCN, controlled comparison, grid-search HPO, selection

Frozen snapshot of the AISE 4010 course project **as it stood for the Stage-2 demo**. It is self-contained: one
executed notebook, its figures, its grid tables, its frozen checkpoints and a one-second smoke test.

**Notebook:** [`AISE4010_Project_GroupNN_Stage2.ipynb`](AISE4010_Project_GroupNN_Stage2.ipynb) — committed with all
outputs visible, runs top-to-bottom.

Stage 1 is included in full (data audit, split, baselines, MLP, CNN) because Stage 2 requires those models to stay
in the same comparison; they are **retrained here under the same protocol**, not quoted from the Stage-1 folder.
The project continues in the full notebook one level up (`../AISE4010_Project_GroupNN.ipynb`), which adds the
Transformer, Optuna HPO and the locked final test. Nothing from Stage 3 is referenced here.

**Demo talking points, per marking line:** [`notes.md`](notes.md).

## Problem
| | |
|---|---|
| Dataset | Human Activity Recognition Using Smartphones, UCI id 240 (verified pool #14) |
| Target | activity ∈ {WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING} |
| Inputs | 9 raw inertial channels (body acc xyz [g], gyro xyz [rad/s], total acc xyz [g]) at 50 Hz |
| Lookback / horizon | 128 samples (2.56 s) / h = 0 — label the current window; one decision every 1.28 s |
| Split | subject-wise, time order preserved: 16 train / 5 validation / 9 official test subjects |
| Selection metric | mean validation macro-F1 over seeds 42–44 (tie-break: fewer parameters) |
| Scale of this stage | 9 models · 64 searched configurations (48 family grids + 16 HPO refinement) · **193 training runs** · 21.3 min of recorded training time |

## Where each Stage-2 requirement is answered
| Handout requirement | Section | Exhibit |
|---|---|---|
| Add RNN, LSTM/GRU | §8 | Table 9, Fig. 8 — one causal implementation, only the cell type differs |
| Add TCN | §9 | receptive-field rule + causality assertion, Table 10, Fig. 9 |
| Keep baselines, CNN and MLP in the same comparison | §3, §5, §6, §10.1 | Table 11 — 9 models |
| Same split, windows and metrics for all models | §2, §4 | `SPLIT_ID` + `PROTOCOL`, hashed into every run key |
| Parameter count, training time, inference time | §10.1, §11 | Table 11, Fig. 10, Table 15 |
| HPO space, budget, objective, stopping rule declared **before** results | §10.2 | pre-registered `REFINE_GRIDS` (one grid per possible leader) |
| HPO trials table/plot | §10.2 | Table 12, Fig. 11 |
| Select one model on evidence, not an architecture name | §10.3 | Table 13 — leader and finalist chosen by code |
| Checkpoint model, configuration and preprocessing state | §10.3, §11 | `models/stage2_finalist.pt\|json`, `models/preprocessing.json` |
| Optional Jetson deployment | §11 | **not performed** — CPU latency/throughput reported instead (Table 15) |

## Stage-2 results
Every model sees identical windows, split, loss, metrics and validation protocol. Selection used **validation
subjects only**; the test column is the frozen-checkpoint snapshot required for the demo and is fed back into
nothing.

| Model | Val macro-F1 (3-seed mean) | sd | Test acc. | Test macro-F1 | Params | Train (s) | s/epoch | CPU latency (ms/window) |
|---|---|---|---|---|---|---|---|---|
| Majority class | 0.057 | — | 0.182 | 0.051 | 0 | 0.05 | — | 0.066 |
| Logistic regression (201 features) | 0.922 | — | **0.921** | **0.922** | 1.2 k | 0.10 | — | 0.128 |
| Random forest (201 features) | 0.901 | — | 0.891 | 0.890 | 70 k nodes | 0.85 | — | 13.44 |
| MLP (tuned) | 0.887 | 0.0003 | 0.889 | 0.888 | 297 k | 0.53 | 0.025 | 0.012 |
| RNN (tuned) | 0.868 | 0.040 | 0.868 | 0.866 | 19 k | 27.64 | 0.674 | 0.339 |
| GRU (tuned) | 0.906 | 0.016 | 0.869 | 0.868 | 40 k | 33.75 | 1.875 | 1.306 |
| LSTM (tuned) | 0.921 | 0.025 | 0.884 | 0.885 | 72 k | 8.58 | 0.429 | 0.830 |
| TCN (tuned) | 0.922 | 0.006 | 0.901 | 0.902 | 190 k | 9.62 | 0.801 | 0.796 |
| CNN refined by Stage-2 HPO | 0.922 | 0.013 | 0.920 | 0.920 | 143 k | 2.19 | 0.182 | 0.270 |
| **CNN (tuned, Stage-2 finalist)** | **0.9229** | 0.010 | 0.901 | 0.902 | **80 k** | 2.03 | 0.145 | 0.205 |

*Val macro-F1 is the 3-seed mean used for every decision; the test columns describe the frozen seed-42 model.*

* **Finalist: CNN**, filters 64 / kernel 9 / blocks 3 / dropout 0.3 / lr 1e-3 — 79,878 parameters,
  0.9229 ± 0.0102 validation macro-F1, chosen by code from 7 candidates.
* **Gating matters for 128-step sequences.** RNN 0.868 (seed sd up to 0.097 on its weakest config) → GRU 0.906 →
  LSTM 0.921 under an identical budget: the gates retain information that 128 plain tanh updates lose.
* **The top four are statistically tied.** CNN 0.9229, CNN-HPO2 0.9224, TCN 0.9217 and LSTM 0.9210 span 0.0019,
  less than any one of their seed standard deviations. The pre-declared tie-break (fewer parameters) resolves it to
  the CNN, which is also the cheapest of the four to train (2.0 s vs 8.6–9.6 s) and to run (0.205 ms/window).
* **HPO reported honestly as negative.** The pre-registered 16-configuration CNN refinement (× 3 seeds) reached
  0.9224 against 0.9229 pre-HPO. Fig. 11 shows flat marginals in every searched dimension — the response surface
  around the Stage-1 optimum is a plateau, so extra width, depth or kernel length buys nothing measurable.
* **Recurrent models are the expensive ones.** Same accuracy band, 4–17× the training time of the CNN, because the
  time loop over 128 steps cannot be parallelised.
* **Still open.** Validation → test drops (LSTM 0.937 → 0.884) exceed the gaps between models, so between-subject
  shift and selection noise dominate; SITTING ↔ STANDING remains most of the error. Stage 3 adds the Transformer,
  seed-averaged Optuna HPO, subject-level bootstrap intervals and a failure analysis before claiming a ranking.

## Causality
Both Stage-2 families are strictly causal and the notebook proves it rather than asserting it:

* the recurrent stack is unidirectional and classifies from the **last hidden state**;
* the TCN uses left-padded dilated convolutions, its depth is the smallest L whose receptive field
  `1 + 2(k−1)(2^L − 1)` covers 128 samples (k=3 → 253, k=5 → 249, k=7 → 181), it classifies from the **last time
  step**, and §9 asserts that perturbing the final input sample leaves every earlier activation unchanged.

## Optional Jetson deployment — not performed
No Jetson board was available, so no on-device numbers are claimed. Table 15 (§11) reports the device-independent
proxy instead, measured on one host for all nine models: single-window CPU latency, CPU batch throughput, training
time and time per epoch. The operational budget is one decision per 1.28 s; the finalist needs 0.205 ms
(≈ 6,250× headroom) and 79,878 fp32 parameters (≈ 320 kB), so an embedded port is a packaging exercise rather than a
performance risk.

## Note on the split (expect a question at the demo)
The handout asks for a chronological split. We use a **subject-wise split with time order preserved inside each
subject**, and the notebook (§2.1) justifies it with its own evidence:
1. **There is no global timeline** — the release has no timestamps, only per-subject sessions.
2. **A chronological cut would be class-incomplete** — every subject performs activities in the same fixed protocol
   order (Fig. 3), so the last 20 % of each session contains only the final activities.
3. **A random split leaks** — consecutive windows share 64 of 128 samples; Table 4 measures it (the same random
   forest scores 0.978 validation accuracy under a random window split but 0.890 under the subject-wise split).

Time is still never shuffled, no future information reaches any model, and the operational target (a *new* user) is
what the split measures.

## Repository layout
```
AISE4010_Project_GroupNN_Stage2.ipynb   executed Stage-2 notebook (single source of truth)
notes.md                                demo talking points, mapped to the marking criteria
requirements.txt                        pinned dependencies (no HPO library needed: both searches are plain grids)
data/README.md                          how to obtain / place the dataset (raw data not committed)
models/                                 frozen Stage-2 checkpoints + training-only preprocessing state
  stage2_finalist.pt|json                 the Stage-2 selection (CNN) + config, protocol, lock metadata,
                                          64 locked predictions for the smoke test
  best_MLP|CNN|RNN|LSTM|GRU|TCN.pt|json   best configuration per family
  best_CNN_HPO2.pt|json                   best configuration from the Stage-2 refinement grid
  preprocessing.json                      median imputer + per-channel scaler fitted on training subjects only
artifacts/
  grid_MLP|CNN|RNN|LSTM|GRU|TCN.csv       one row per configuration (3-seed means + sd)
  grid_CNN_refine.csv                     the 16 Stage-2 HPO trials
  stage2_cost_table.csv                   Table 15 — computational cost of all 9 models
  stage1_test_snapshot.csv                Table 8b
  stage2_test_snapshot.csv                Table 14
  stage2_runs_log.csv                     one row per model × config × seed (193 runs)
figures/                                Figs. 1–11, written by the notebook cells
```
`artifacts/cache/` (one checkpoint per training run, 133 MB) is git-ignored — the notebook regenerates it.

## Setup and run order
```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
Data: the notebook looks for `data/UCI HAR Dataset/`, then `../data/UCI HAR Dataset/`, and downloads it from UCI if
neither exists. See [`data/README.md`](data/README.md).

1. Open the notebook with that kernel and run `Kernel → Restart & Run All`, or headless:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace AISE4010_Project_GroupNN_Stage2.ipynb
   ```
2. Sections run in lab order: §0 setup → §1 data/EDA → §2 split → §3 baselines → §4 protocol → §5 MLP → §6 CNN →
   §7 Stage-1 comparison → §8 RNN/LSTM/GRU → §9 TCN → §10 comparison, HPO, selection → §11 checkpoints and smoke
   test.

| Scenario | Time |
|---|---|
| Re-render with the populated `artifacts/cache/` | **22.6 s** measured on Apple M5 (MPS) |
| Full run from an empty cache (193 training runs) | 21.3 min of training time, as summed from the run log |
| §0–§4 plus the §11 smoke test (demo path, no training) | ~20 s |

## For the TA
* **Verify the pipeline without retraining:** run §0–§4, then the smoke-test cell in §11. It re-reads the raw files,
  rebuilds preprocessing and the selected CNN *from disk only*, reproduces the 64 predictions recorded at save time,
  rebuilds all seven per-family checkpoints and takes one optimiser step — **1.4 s** in the committed output.
* **Every exhibit is a notebook cell:** Figs. 1–11 and Tables 1–15 are produced by labelled cells and also written
  to `figures/` and `artifacts/`.
* **Every training run is logged:** `artifacts/stage2_runs_log.csv` has one row per model × configuration × seed
  (193 rows) with config, parameters, epochs, best epoch, training time and validation metrics.
* **Selection is auditable:** the tuned family (§10.2) and the finalist (§10.3) are both picked by `max`/
  `sort_values` over the 3-seed validation mean, so no architecture is chosen by name; `models/*.json` records the
  `split_id`, the full `PROTOCOL` and the run key of the exact cached run behind each checkpoint.
* **Reproducibility:** `SEED = 42`, every grid configuration trained with seeds 42–44, environment recorded in §0.
  Training used the PyTorch MPS backend, whose kernels are not bit-wise deterministic, so a full retrain can move
  metrics in the third decimal; the committed cache reproduces the shown outputs exactly.

## Stage-2 commit
Stage-2 work was committed incrementally on `main` (commits `61eb8d6` → `fa16efd`); the Stage-2 demo state is
commit `fa16efd`. The git hash printed inside the notebook is the working-tree state when it was executed, before
the work was committed to this repository, so it does not match a commit on `main`.
