# Stage 3 — final full-project demonstration (Lab 11)

The **whole project in one executed notebook**: problem definition and data audit, the evaluation contract, three
traditional baselines, all five required deep-learning families under one controlled protocol, grid-search and
Optuna HPO on validation evidence only, the locked finalist evaluated **once** on the untouched test subjects,
time–frequency and failure analysis, uncertainty and robustness evidence, and a reproducibility section with a
working smoke test.

**Notebook:** [`AISE4010_Project_GroupNN_Stage3.ipynb`](AISE4010_Project_GroupNN_Stage3.ipynb) — committed with all
outputs visible, runs top-to-bottom.

Stages 1 and 2 are **re-run here from the same code** (data audit, split, baselines, MLP, CNN, RNN/LSTM/GRU, TCN,
the controlled comparison and the grid-search HPO), not quoted from `../stage1_demo/` or `../stage2_demo/`. This
folder is the Stage-3 presentation; it is identical in content to the project notebook one level up
(`../AISE4010_Project_GroupNN.ipynb`) plus the Stage-3 framing, per-section explanations and demo notes.

**Demo talking points, per marking line and per member:** [`notes.md`](notes.md).

## Problem
| | |
|---|---|
| Dataset | Human Activity Recognition Using Smartphones, UCI id 240 (verified pool #14) |
| Target | activity ∈ {WALKING, WALKING_UPSTAIRS, WALKING_DOWNSTAIRS, SITTING, STANDING, LAYING} |
| Inputs | 9 raw inertial channels (body acc xyz [g], gyro xyz [rad/s], total acc xyz [g]) at 50 Hz |
| Lookback / horizon | 128 samples (2.56 s) / h = 0 — label the current window; one decision every 1.28 s |
| Split | subject-wise, time order preserved: 16 train / 5 validation / 9 official test subjects |
| Selection metric | mean validation macro-F1 over seeds 42–44 (tie-break: fewer parameters); test touched once, in §14 |
| Scale | 12 models · 7 neural families · 102 searched configurations · **315 training runs** · 29.2 min of recorded training time |

## Required Stage-3 presentation sequence → where it is answered
| # | Handout requirement (§6.1) | Section | Exhibits |
|---|---|---|---|
| 1 | Problem and data: source, target, horizon, operational interpretation, audit, representative plots | §1, §1.1 | Table 1, Figs. 1–3 |
| 2 | Evaluation contract: chronological split, window alignment, leakage controls, baselines, metrics | §2, §3 | Table 2, Table 3, **Table 4 (leakage)**, Tables 5–6, Fig. 4 |
| 3 | MLP, CNN, recurrent model, TCN and Transformer under one controlled protocol | §4–§6, §8, §9, §11 | `PROTOCOL`; Tables 6, 7, 9, 10, 15; Figs. 5–9, 12 |
| 4 | HPO and selection: validation evidence, trade-offs, selected configuration and why it won | §6.1, §10.2, §12, §13 | Tables 7, 12, 16, 17; Figs. 7, 10, 11, 13 |
| 5 | Final test: load the locked finalist, evaluate the untouched test set once, compare everything | §14 | **Table 18**, Table 19, Fig. 14 |
| 6 | Additional analysis: time/frequency insight, fairness, at least one failure regime | §15.1, §15.2 | Table 20, Fig. 15; Table 21, per-subject table, Fig. 16 |
| 7 | Reliability and limits: uncertainty/error bands, robustness, deployment limits, next steps | §16.1–§16.3 | Tables 22a/22b, 23a/23b, 24; Figs. 17, 18 |
| 8 | Hardware deployment (optional) | §16.3 | **not attempted** — 1-thread CPU latency reported as a proxy (Table 24) |
| 9 | Reproducibility: commit, environment, run order, saved model, working smoke test | §17 | Table 25, 315-run log, `smoke_test()` ≈ 1 s |

## Final test — the one result that matters
The finalist is **rebuilt from disk** (`models/finalist.json` + `.pt`), the test windows are re-standardised from the
saved training-only statistics, and the untouched test set (2,947 windows, 9 unseen subjects) is scored **once**.

| Model | Val macro-F1 (3-seed) | Test acc. | Test macro-F1 | Params | Train (s) | CPU ms/window |
|---|---|---|---|---|---|---|
| Majority class | 0.057 | 0.182 | 0.051 | 0 | 0.05 | 0.056 |
| Logistic regression (201 features) | 0.922 | **0.921** | **0.922** | 1.2 k | 0.09 | 0.109 |
| Random forest (201 features) | 0.901 | 0.891 | 0.890 | 70 k nodes | 0.73 | 13.45 |
| MLP (tuned) | 0.887 | 0.889 | 0.888 | 297 k | 0.53 | 0.012 |
| CNN (tuned) | 0.923 | 0.901 | 0.902 | 80 k | 2.03 | 0.187 |
| RNN (tuned) | 0.868 | 0.868 | 0.866 | 19 k | 27.64 | 0.354 |
| LSTM (tuned) | 0.921 | 0.884 | 0.885 | 72 k | 8.58 | 0.873 |
| GRU (tuned) | 0.906 | 0.869 | 0.868 | 40 k | 33.75 | 1.437 |
| TCN (tuned) | 0.922 | 0.901 | 0.902 | 190 k | 9.62 | 0.701 |
| Transformer (tuned) | 0.920 | 0.891 | 0.889 | 111 k | 3.06 | 0.265 |
| CNN refined by grid HPO | 0.922 | 0.920 | 0.920 | 143 k | 2.19 | 0.247 |
| **CNN-Optuna (locked finalist ★)** | **0.9298** | **0.9019** | **0.9016** | 117 k | 2.96 | 0.238 |

*Latencies are the committed single-window CPU measurements and move by a few percent between runs; every other
number comes from the cached runs and reproduces exactly.*

* **Locked finalist: CNN-Optuna** — filters 64 / kernel 9 / **4 blocks** / **dropout 0.58** / lr 1.6e-3, 116,934
  parameters. Test accuracy **0.9019**, macro-F1 **0.9016**, κ **0.8822** — above the 80 % project target, an 88 %
  error reduction against the majority class, and a 5-seed mean of **90.7 ± 0.8 %**.
* **The HPO gain did not transfer.** Optuna raised the validation mean from 0.9229 to 0.9298 (+0.0069, half a seed
  sd); on test the finalist (0.9019) is level with the plain CNN (0.9009) and *below* the grid-refined CNN (0.9196)
  and logistic regression (0.9209). That is the expected optimism of taking the maximum over many noisy validation
  estimates from only 5 validation subjects — stated as a finding, not hidden.
* **We cannot claim to beat the hand-crafted baseline on clean data.** The paired subject-bootstrap interval for
  finalist − LogReg is **[−0.046, +0.002]**: it contains zero. RNN, LSTM and the Transformer *are* significantly
  below LogReg (their intervals exclude zero).
* **Where the learned model does win: robustness.** At sensor noise 0.25 × channel std the finalist keeps **89.7 %**
  while LogReg collapses to **59.7 %**; a missing gyroscope costs the finalist 4 pt and LogReg 42 pt.
* **Errors are static postures and particular people.** SITTING recall 0.75, STANDING 0.87 vs ≥ 0.95 for WALKING,
  WALKING_DOWNSTAIRS and LAYING; SIT ↔ STAND alone is 67 % of all errors. Per-subject accuracy runs from
  **0.59 (subject 10)** to 1.00 — the spread *between people* is larger than any gap *between models*.

## Advanced analysis and reliability
* **Time–frequency (§15.1, Fig. 15, Table 20).** Dynamic classes carry a gait fundamental at 1.6–3.5 Hz with
  harmonics and 0.12–0.21 g of body-acceleration std; the static postures sit at ≈0.005 g. LAYING separates on
  gravity tilt (≈88° vs 12–19°), but the SITTING and STANDING tilt histograms **overlap by ≈0.65** — the only cue
  for that pair is a few degrees of subject-dependent phone orientation. This is the mechanism behind the confusion
  matrix, not a restatement of it.
* **Failure regimes (§15.2, Fig. 16, Table 21).** (a) static postures: 77 % of errors, 67 % from SIT/STAND alone;
  (b) particular users: 0.59–1.00 per-subject accuracy, and LogReg fails on the *same* two subjects, so it is
  between-subject shift rather than an architecture artefact; (c) segment edges turned out **not** to be a failure
  regime (0.905 vs 0.899 interior) because the dataset authors removed transitions — our hypothesis, refuted by the
  evidence; (d) confidence is informative: p ≥ 0.9 → 96.5 % accurate, p < 0.6 → 48.6 %, a usable abstain signal.
* **Uncertainty (§16.1, Table 22, Fig. 17).** Subject-level bootstrap (2,000 replicates, resampling *subjects* —
  windows within a person are correlated) gives the finalist accuracy interval [0.804, 0.966]. Seed variability:
  90.7 ± 0.8 % over seeds 42–46. Calibration: ECE 0.041 (LogReg 0.037).
* **Robustness and sensitivity (§16.2, Table 23, Fig. 18).** Evaluation-only stress tests of frozen models: additive
  sensor noise α ∈ {0, 0.1, 0.25, 0.5, 1.0} × channel std, missing gyroscope, missing body acceleration; plus
  lookback sensitivity by retraining the finalist configuration at L ∈ {32, 64, 96, 128}. **L = 64 (1.28 s) matches
  2.56 s** on validation (0.929 vs 0.930) and test (90.6 % vs 90.2 %), so the ring buffer and the decision latency
  could be halved at no measurable cost.

## Hardware deployment (optional) — not attempted
No Jetson board was available, so no on-device numbers are claimed. Table 24 (§16.3) reports the device-independent
proxy for all eight neural models on one host: parameter count, fp32 weight size, single-window CPU latency with all
cores **and with a single thread**, throughput, and the real-time margin. The finalist needs **0.111 ms** per window on
one thread against a 1,280 ms decision budget — a measured **11,547× real-time margin** — and 468 kB of fp32
weights, so an embedded port is a packaging exercise rather than a performance risk.

## Note on the split (expect a question at the demo)
The handout asks for a chronological split. We use a **subject-wise split with time order preserved inside each
subject**, and §2.1 justifies it with the notebook's own evidence:
1. **There is no global timeline** — the release has no timestamps, only per-subject sessions.
2. **A chronological cut would be class-incomplete** — every subject performs the activities in the same fixed
   protocol order (Fig. 3), so the last 20 % of each session contains only the final activities.
3. **A random window split leaks** — consecutive windows share 64 of 128 samples; Table 4 measures it (the same
   random forest scores 0.978 validation accuracy under a random window split but 0.890 subject-wise).

Time is never shuffled, no future information reaches any model, and the operational target — a *new* user — is
exactly what this split measures.

## Figure and table traceability
Every exhibit in the four-page report is produced by a labelled cell in this notebook and keeps the **same
identifier** in both places; `savefig()` writes each figure to `figures/` as it is displayed, so the file and the
notebook output are the same image. No externally assembled result appears in the report. The exhibit index is at
the end of §18 of the notebook:

| Report exhibit | Notebook § | Content |
|---|---|---|
| Fig. 13 | §12 | Optuna HPO history, learning-rate response, fANOVA importance |
| Fig. 14 | §14 | Final test confusion matrix of the locked finalist |
| Fig. 15 | §15.1 | Time–frequency view: spectra, spectrogram, gravity tilt |
| Fig. 16 | §15.2 | Failure regimes: per subject, segment position, confidence |
| Fig. 18 | §16.2 | Robustness to noise / missing sensors, lookback sensitivity |
| Table 18 (+ CIs from Table 22a) | §14, §16.1 | Final test comparison with subject-bootstrap intervals |
| Cited in text | §1–§16 | Tables 1, 2, 4, 11, 17, 20, 21, 22b, 23a, 24; Figs. 3, 4 |

## Repository layout
```
AISE4010_Project_GroupNN_Stage3.ipynb   executed full-project notebook (single source of truth)
notes.md                                demo talking points, per marking line and per member
requirements.txt                        pinned dependencies (torch, sklearn, optuna, ...)
data/README.md                          how to obtain / place the dataset (raw data not committed)
models/
  finalist.pt|json                        THE locked finalist (CNN-Optuna) + config, seq_len, split id,
                                          full PROTOCOL, class names, commit, lock timestamp and the
                                          64 locked CPU predictions the smoke test re-checks
  best_MLP|CNN|RNN|LSTM|GRU|TCN|Transformer.pt|json   best configuration per family
  best_CNN_HPO2.pt|json                   best configuration from the grid refinement (§10.2)
  best_CNN_Optuna.pt|json                 best configuration from the Optuna study (§12)
  stage2_finalist.pt|json                 the Stage-2 selection, kept for continuity
  preprocessing.json                      median imputer + per-channel scaler fitted on training subjects only
artifacts/
  grid_MLP|CNN|RNN|LSTM|GRU|TCN|Transformer.csv   one row per configuration (3-seed means + sd)
  grid_CNN_refine.csv                     the 16 grid-HPO trials (§10.2)
  hpo_optuna_CNN.csv                      all 30 Optuna trials with config, cost and 3-seed scores (§12)
  final_test_table.csv                    Table 18 — the final comparison
  stage1_test_snapshot.csv                Table 8b
  stage2_test_snapshot.csv                Table 14
  all_runs_log.csv                        one row per model × config × seed (315 runs)
figures/                                Figs. 1–18, written by the notebook cells
```
`artifacts/cache/` (one checkpoint per training run, ≈196 MB) is git-ignored — the notebook regenerates it.

## Setup and run order
```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
Data: the notebook looks for `data/UCI HAR Dataset/`, then `../data/UCI HAR Dataset/`, and downloads it from UCI if
neither exists. See [`data/README.md`](data/README.md).

Open the notebook with that kernel and run `Kernel → Restart & Run All`, or headless:

```bash
jupyter nbconvert --to notebook --execute --inplace AISE4010_Project_GroupNN_Stage3.ipynb
```

Sections run in lab order: §0 setup → §1 data/EDA → §2 split → §3 baselines → §4 protocol → §5 MLP → §6 CNN →
§7 Stage-1 comparison → §8 RNN/LSTM/GRU → §9 TCN → §10 comparison, grid HPO, Stage-2 selection → §11 Transformer →
§12 Optuna HPO → §13 lock → §14 **final test** → §15 analysis → §16 reliability → §17 reproducibility →
§18 conclusions.

| Scenario | Time |
|---|---|
| Re-render with the populated `artifacts/cache/` | a few minutes on Apple M5 (MPS) |
| Full run from an empty cache (315 training runs) | 29.2 min of training time, as summed from the run log |
| §0–§4 plus the §17 smoke test (demo path, no training) | ~20 s |

## For the TA
* **Verify the pipeline without retraining:** run §0–§4, then `smoke_test()` in §17. It re-reads the raw inertial
  files, rebuilds preprocessing and the finalist *from disk only*, reproduces the 64 predictions recorded at lock
  time and takes one optimiser step — ≈ 1 s in the committed output.
* **Every exhibit is a notebook cell:** Figs. 1–18 and Tables 1–25 are produced by labelled cells and also written
  to `figures/` and `artifacts/`. Any lightweight cell can be re-run on request; nothing needs a live training run.
* **Every training run is logged:** `artifacts/all_runs_log.csv` has one row per model × configuration × seed (315
  rows) with config, parameters, epochs, best epoch, training time and validation metrics.
* **Selection is auditable:** the HPO target (§12), the tuned family (§10.2) and the finalist (§13) are all picked by
  `max`/`sort_values` over the 3-seed validation mean, so no architecture is chosen by name; `models/*.json` records
  the `split_id`, the full `PROTOCOL` and the run key of the exact cached run behind each checkpoint.
* **The test set was touched once,** in §14, after the lock in §13. Everything before it uses validation subjects
  only; the Stage-1 and Stage-2 test snapshots (Tables 8b, 14) are reporting-only and feed back into nothing.
* **Reproducibility:** `SEED = 42`, every configuration trained with seeds 42–44, environment recorded in §0 and
  Table 25. Training used the PyTorch MPS backend, whose kernels are not bit-wise deterministic, so a full retrain
  can move metrics in the third decimal; the committed cache reproduces the shown outputs exactly.

## Commits
Stage work was committed incrementally on `main`: Stage 1 ends at `1ed711e`, Stage 2 at `fa16efd`, Stage 3 at
`a573d09` (`141b4b7` → `a573d09`). The hash in §0 / Table 25 is the working-tree state at execution time, before the
work was committed to this repository, so it does not match a commit on `main`. The final submission notebook is
[`../AISE4010_Project_Group06.ipynb`](../AISE4010_Project_Group06.ipynb).
