# Stage 3 demo notes (Lab 11) — what to say, in order

Marking: all five model implementations + end-to-end narrative 6.0 · final test comparisons 3.0 · HPO evidence 2.0 ·
advanced analysis 1.0 · reliability + limitations 1.0 · live explanation & reproducibility 2.0.

Demo rules: **the executed notebook and the final commit are the presentation** — no slides, no prerecorded
narration, no separate figure files. **All members attend and speak**, and the instructor may direct any question to
any member, so everyone should be able to answer the four blocks below, not only their own. The TA may ask for a
lightweight cell to be re-run, a displayed example to be changed, or an intermediate object to be inspected; nothing
below needs a live training run.

Numbers are the committed ones (seeds 42–44 for selection, validation only until §14).

---

## Suggested speaking split (15–20 min)

| Block | Sections | Who | Minutes |
|---|---|---|---|
| 1. Problem, data, evaluation contract, baselines | §1–§3 | Member 1 | 4 |
| 2. Protocol and model development: MLP, CNN, RNN/LSTM/GRU, TCN, Transformer | §4–§6, §8, §9, §11 | Members 2 + 3 | 5 |
| 3. HPO, selection and the final test | §10.2, §12, §13, §14 | Member 4 | 5 |
| 4. Analysis, reliability, limits, reproducibility + live smoke test | §15–§17 | Member 4 (+ all for questions) | 4 |

---

## 1 — Problem and data (§1, §1.1)

* UCI HAR, dataset id 240 (verified pool #14): 30 volunteers, waist-mounted Samsung Galaxy S II, 6 activities
  annotated from video, 9 raw inertial channels at a constant 50 Hz.
* **Target and horizon:** activity of the most recent 2.56 s window, **h = 0 (nowcasting)**, hop 1.28 s → one
  decision every 1.28 s. Operationally: a phone keeps a 2.56 s ring buffer and labels it using only samples it has
  already seen.
* **No resampling:** the sampling rate is constant and the release has no timestamps, so re-windowing is impossible;
  we keep the authors' 128-sample / 50 % overlap windows and say so.
* **What we refuse to use:** the released 561-feature vectors were normalised using statistics from train **and**
  test. Using them would be leakage, so every model here consumes only the raw `Inertial Signals`.
* **Audit (Table 1):** no missing or infinite values, no duplicated windows, and every label change coincides with a
  break in window contiguity — which is how we recover segment boundaries (used again in the failure analysis).
* **Plots to show:** Fig. 1 class balance per split and per subject · Fig. 2 one representative window per activity
  (static classes are visibly flat) · Fig. 3 one subject's reconstructed continuous stream, which is the evidence
  for the split argument below.

## 2 — Evaluation contract (§2, §3)

Say these four things in this order:

1. **Split:** subject-wise, 16 train / 5 validation / 9 official test subjects, time order preserved inside every
   subject (`SPLIT_ID` is hashed into every run key). Fig. 4 shows every subject in exactly one partition.
2. **Why not a strict chronological cut** (expect this question): there is no global timeline, only per-subject
   sessions; and every subject follows the same fixed protocol order (Fig. 3), so the last 20 % of a session is
   class-incomplete. Time is still never shuffled and no future sample reaches any model.
3. **Leakage controls, measured not asserted (Table 4):** neighbouring windows share 64 of 128 samples, so a random
   window split leaks. Same random forest, same features, same validation size, same seed — **0.978 accuracy under
   a random window split vs 0.890 subject-wise.** That 8.8-point gap is the leakage we avoided.
4. **Preprocessing is a learned statistic, fitted on training subjects only** (median imputer + per-channel scaler,
   §2.2) and saved to `models/preprocessing.json`; §14 re-standardises the test set from that file, not from memory.

**Baselines (Tables 5–6):** majority class (0.182 test accuracy), logistic regression and random forest on 201
hand-crafted per-window statistics. Logistic regression with the *strongest* regularisation wins its grid — and
stays competitive to the very end, which is the honest headline of this project.

**Metrics:** macro-F1 is primary (6 classes, imbalanced); also accuracy, balanced accuracy, macro precision/recall,
Cohen's κ, error reduction vs both baselines, parameters, training time and CPU latency.

---

## 3 — Model development under one controlled protocol (§4–§6, §8, §9, §11)

**One `PROTOCOL` dict for every neural model** (§4): cross-entropy, AdamW, weight decay 1e-4, grad clip 1.0,
batch 128, max 60 epochs, early stopping on validation loss with patience 10, ReduceLROnPlateau, no augmentation.
Every configuration is trained with **seeds 42–44** and selected on the **3-seed validation mean**. `SPLIT_ID` and
`PROTOCOL` are hashed into each run key, so changing a rule invalidates the cache instead of silently mixing results.

| Family | § | Best 3-seed val macro-F1 | sd | Params | Train (s) |
|---|---|---|---|---|---|
| MLP (Lab 3) | §5 | 0.8867 | 0.0003 | 296,710 | 0.53 |
| CNN (Lab 5) | §6 | **0.9229** | 0.0102 | 79,878 | 2.03 |
| RNN (Lab 7) | §8 | 0.8679 | 0.0399 | 18,566 | 27.64 |
| LSTM (Lab 7) | §8 | 0.9210 | 0.0251 | 71,942 | 8.58 |
| GRU (Lab 7) | §8 | 0.9057 | 0.0163 | 39,750 | 33.75 |
| TCN (Lab 8) | §9 | 0.9217 | 0.0064 | 190,150 | 9.62 |
| Transformer (Lab 10) | §11 | 0.9202 | 0.0139 | 110,854 | 3.06 |

Points worth making out loud:

* **MLP → CNN is a pure inductive-bias experiment.** The MLP sees 1,152 unordered numbers; the CNN slides local
  filters along time. Same protocol, same data, +3.6 points of macro-F1 and 3.7× fewer parameters.
* **RNN < GRU < LSTM is the gating story.** One class, `RecurrentNet`, three cell types, everything else frozen, so
  the comparison isolates gating rather than confounding it. The vanilla RNN carries information through 128 tanh
  updates with no gate; its worst configuration scores 0.790 with a seed sd of **0.097** — unstable, not just weak.
* **The TCN's depth is derived, not guessed, and causality is asserted.** Levels = smallest L with receptive field
  `1 + 2(k−1)(2^L − 1) ≥ 128` (k=3 → 253, k=5 → 249, k=7 → 181), and §9 perturbs the final input sample by +5 and
  asserts every earlier activation is unchanged. If the padding were symmetric, that assert fails.
* **Transformer (§11, Table 15, Fig. 12).** Patch Transformer: strided `Conv1d` cuts the window into
  non-overlapping patches, learnable `[CLS]` + positional embeddings, pre-norm encoder, classify from `[CLS]`.
  Best 0.9202 ± 0.0139 at patch 16 / 3 layers / lr 1e-3. **Patch size dominates depth** — every patch-16 config
  beats its patch-8 twin — and it reaches its best epoch after ≈2.7 epochs then overfits. The honest reading:
  2.56 s of a periodic gait signal has no long-range dependency for attention to find, and 16 training subjects is
  a small dataset for an architecture with no built-in locality. That is a *dataset-scale* result, not a verdict on
  Transformers.
* **The one architectural asymmetry, said before being asked:** the MLP, CNN, TCN and the recurrent stacks all read
  the same window, but the plain CNN pools over the whole 2.56 s and is not causal *within* the window. That is
  legitimate at h = 0 — the window *is* the past — and it is worth stating rather than hiding.

---

## 4 — HPO and selection (§10.2, §12, §13)

Two searches, both with the space, budget, objective and stopping rule written in markdown **above** the results.

**Search A — pre-registered grid refinement (§10.2).** The model to refine is the family with the highest 3-seed
validation mean, chosen by `max(FAMILY_BEST, key=…)`; one refinement grid is pre-registered **per possible leader**
(`REFINE_GRIDS`) so the plan cannot be fitted to the winner. The leader was the CNN → 16 configs × 3 seeds = 48
runs. **Result: 0.9224 vs 0.9229 pre-HPO — no improvement.** Fig. 11's marginals are flat in every dimension: the
response surface around the Stage-1 optimum is a plateau. A negative HPO result reported as negative *is* the
evidence.

**Search B — Optuna TPE (§12, Table 16, Fig. 13).**

| | |
|---|---|
| model to tune | highest 3-seed validation mean among all seven family winners, chosen by code → **CNN** |
| space | pre-registered per family in `HPO_SPACES`: filters {32,64,96,128} × kernel {5,7,9,11,15} × blocks 2–4 × dropout 0.1–0.6 × lr 1e-4–3e-3 (log) |
| sampler | TPE, seed 42, `multivariate=True`; **trial 0 warm-started with the grid optimum** |
| budget | 30 trials × 3 seeds = **90 training runs**, no time limit |
| objective | maximise mean validation macro-F1 — test data never enters it |
| stopping | per run: §4 early stopping; study: 30 completed trials, **no pruning** (runs are short and pruning would bias against slow-starting low-lr trials) |

**Result: trial 3 wins — filters 64, kernel 9, 4 blocks, dropout 0.58, lr 1.6e-3 → 0.9298 ± 0.0144**, against 0.9229
for the warm-started grid optimum. The direction is interpretable: *deeper and much more strongly regularised*.
Fig. 13 shows the history (the gain arrives at trial 3 and nothing beats it in 26 further trials), the lr response,
and fANOVA importance.

**Selection and lock (§13, Table 17).** Nine candidates (seven family winners + grid-refined CNN + Optuna CNN),
ranked by `sort_values` on the 3-seed validation mean with fewer parameters as tie-break — **the finalist is picked
by code, never by architecture name**. CNN-Optuna wins by **+0.0069**, i.e. *half a seed standard deviation*; say
that out loud, because §14 is about that margin not surviving. The trade-off columns justify letting accuracy
decide: 117 k params / 0.24 ms for the finalist vs 80 k / 0.19 ms for the runner-up, both negligible against a
1,280 ms budget — whereas the GRU would cost 1.44 ms and 34 s to train for a *lower* score.

The lock writes `finalist.pt` plus `finalist.json` with family, config, `seq_len`, split id, the full `PROTOCOL`,
class names, commit, timestamp **and the CPU predictions for the first 64 validation windows** — the hook the smoke
test pulls on later.

---

## 5 — Final test (§14, Table 18, Table 19, Fig. 14) — once, and only once

The cell deletes the in-memory model, rebuilds the finalist from `models/finalist.json` + `.pt`, re-standardises the
test windows from `models/preprocessing.json`, asserts the rebuilt predictions equal the recorded ones, and then
scores the untouched 2,947 windows of 9 unseen subjects.

**LOCKED FINALIST CNN-Optuna — test accuracy 0.9019, macro-F1 0.9016, κ 0.8822.** Target ≥ 0.80: **MET**; 88 % error
reduction against the majority class.

| model | val macro-F1 (3-seed) | test acc. | test macro-F1 |
|---|---|---|---|
| LogReg (201 features) | 0.9221 | **0.9209** | **0.9220** |
| CNN-HPO2 (grid-refined) | 0.9224 | 0.9196 | 0.9201 |
| **CNN-Optuna ★ finalist** | **0.9298** | 0.9019 | 0.9016 |
| CNN | 0.9229 | 0.9009 | 0.9016 |
| TCN | 0.9217 | 0.9006 | 0.9018 |
| Transformer | 0.9202 | 0.8914 | 0.8891 |
| RandomForest | 0.9014 | 0.8911 | 0.8899 |
| MLP | 0.8867 | 0.8894 | 0.8882 |
| LSTM | 0.9210 | 0.8843 | 0.8846 |
| GRU | 0.9057 | 0.8690 | 0.8682 |
| RNN | 0.8679 | 0.8680 | 0.8658 |
| Majority | 0.0573 | 0.1822 | 0.0514 |

Three things to say, in this order:

1. **The finalist clears the target and every trained model clears 86 %.** The top five span ~2 points.
2. **The HPO gain did not transfer, and we say so.** +0.0069 on validation → level with the plain CNN on test and
   below the grid-refined CNN. Cause: the maximum of many noisy validation estimates from only **5** validation
   subjects is optimistically biased. We did not go back and re-pick a winner after seeing this table.
3. **We do not claim to beat the hand-crafted baseline on clean data.** LogReg 0.9209 vs finalist 0.9019, and §16.1
   shows the paired interval contains zero. Where the learned model *does* win is robustness (§16.2).

**Per class (Table 19, Fig. 14):** WALKING F1 0.979, LAYING 0.970, WALKING_DOWNSTAIRS 0.926, WALKING_UPSTAIRS 0.900,
**STANDING 0.844, SITTING 0.790**. SITTING recall is 0.75. Errors are overwhelmingly the static pair.

---

## 6 — Advanced analysis (§15)

**Time–frequency (§15.1, Fig. 15, Table 20)** — this explains *why* the confusion matrix looks like that:

| | dominant freq | energy share 1–3 Hz | median \|body acc\| std | gravity tilt (mean ± sd) |
|---|---|---|---|---|
| WALKING | 1.56 Hz | 0.296 | 0.123 g | 13.2° ± 5.7° |
| WALKING_UPSTAIRS | 1.95 Hz | 0.418 | 0.143 g | 20.5° ± 7.1° |
| WALKING_DOWNSTAIRS | 3.52 Hz | 0.286 | 0.212 g | 12.0° ± 5.8° |
| SITTING | 0.78 Hz | 0.195 | **0.0051 g** | 18.8° ± **13.2°** |
| STANDING | 0.39 Hz | 0.202 | **0.0056 g** | 12.2° ± 5.8° |
| LAYING | 0.78 Hz | 0.165 | **0.0057 g** | **87.8°** ± 8.0° |

Dynamic classes have a gait fundamental with harmonics; the three static postures have essentially no dynamic
signal at all. LAYING is trivially separated by gravity tilt (≈88°), but the **SITTING/STANDING tilt histograms
overlap by ≈0.65** — the only available cue for that pair is a few degrees of phone orientation that depends on body
shape and how the phone sits on the belt. Panel (b) is a spectrogram of one reconstructed subject stream with the
activity track overlaid, so the 1–3 Hz bands switching on and off are visible directly.

**Failure regimes (§15.2, Fig. 16, Table 21):**

| regime | windows | accuracy | share of all errors |
|---|---|---|---|
| all | 2,947 | 0.9019 | 100 % |
| dynamic (WALK/UP/DOWN) | 1,387 | 0.9517 | 23 % |
| **static (SIT/STAND/LAY)** | 1,560 | 0.8577 | **77 %** |
| **SIT + STAND only** | 1,023 | 0.8094 | **67 %** |
| interior windows | 2,433 | 0.8993 | 85 % |
| edge next to activity change | 222 | 0.9054 | 7 % |
| confidence ≥ 0.9 | 2,496 | **0.9651** | 30 % |
| confidence < 0.6 | 107 | **0.4860** | 19 % |

* **Failure regime 1 — static postures:** two thirds of all errors are one class pair, for the physical reason above.
* **Failure regime 2 — particular users (fairness):** per-subject accuracy is ≥ 0.94 for six of nine test subjects
  but **0.76 for subject 9 and 0.585 for subject 10**. LogReg fails on the *same* two people (0.81, 0.68), so this
  is between-subject shift, not an artefact of one architecture. A model that averages 90 % can serve an individual
  user at 59 % — the single most important caveat in the whole project.
* **A refuted hypothesis, kept in:** we expected segment edges to be worse (phone still settling after a change).
  They are not — 0.905 at edges next to an activity change vs 0.899 interior — because the dataset authors cut the
  transition periods out. Real continuous streams would behave differently; this is a limitation of the data, and we
  report the negative result rather than deleting the experiment.
* **Confidence is usable:** p ≥ 0.9 → 96.5 % accurate (85 % of windows), p < 0.6 → 48.6 %. That is a deployable
  abstain/defer rule.

---

## 7 — Reliability and limits (§16)

**Uncertainty (§16.1, Table 22, Fig. 17).** Windows from one person are strongly correlated, so bootstrapping
*windows* would understate the uncertainty — we resample the **9 test subjects** with replacement, 2,000 replicates.

* finalist accuracy **0.9019, 95 % CI [0.804, 0.966]** — wide, because it is dominated by *which* nine people you test
* **paired** difference finalist − LogReg: **[−0.046, +0.002]**, P(finalist > LogReg) = 0.04 → **no significant
  difference**; RNN, LSTM, MLP and Transformer *are* significantly below LogReg (their intervals exclude zero)
* seed variability: retraining the finalist configuration with seeds 42–46 gives **0.9072 ± 0.0083** test accuracy,
  so the locked seed-42 model (0.9019) is a typical draw, not a cherry-picked one
* calibration: **ECE 0.0413** (LogReg 0.0371) — close enough to the diagonal to be used for abstention

**Robustness (§16.2, Table 23a, Fig. 18)** — evaluation-only, frozen models, nothing selected:

| model | clean | noise 0.25× | noise 1.0× | gyro missing | body-acc missing |
|---|---|---|---|---|---|
| **CNN-Optuna ★** | 0.9019 | **0.8972** | 0.6702 | 0.8622 | 0.6471 |
| LogReg | 0.9209 | **0.5972** | 0.2260 | 0.4961 | 0.4306 |
| MLP | 0.8894 | 0.8873 | **0.8629** | 0.8324 | 0.7329 |
| LSTM | 0.8843 | 0.8850 | 0.8249 | 0.8219 | 0.5355 |
| TCN | 0.9006 | 0.8975 | 0.6271 | 0.7849 | 0.5277 |

* **This is the argument for the deep model.** At 0.25 × channel noise the finalist keeps 89.7 % while LogReg
  collapses to 59.7 %; a missing gyroscope costs the finalist 4 points and LogReg **42**. Hand-crafted
  zero-crossings, skewness and band-energy shares are fragile; learned filters are not.
* At extreme noise (1.0 ×) the MLP and LSTM degrade most gracefully — worth mentioning as an unexpected result.
* **The accelerometer is the critical sensor:** losing body acceleration drops every model to ≤ 73 %.

**Lookback sensitivity (Table 23b).** Retraining the finalist configuration at L ∈ {32, 64, 96, 128}: **L = 64
(1.28 s) matches L = 128** on validation (0.9294 vs 0.9298) and test (0.9063 vs 0.9019); L = 32 loses ~1 point.
So the ring buffer and the decision latency could be **halved at no measurable cost** — a concrete deployment
recommendation that came out of the analysis.

**Deployment view (§16.3, Table 24) — the optional hardware bonus was not attempted.** No Jetson board, so no
on-device numbers are claimed. The proxy, measured on one host for all neural models: the finalist is 116,934
parameters / 468 kB fp32 and needs **0.111 ms per window on a single CPU thread** — an **11,547×** margin against
the 1.28 s decision interval. Recurrent models are 8–13× slower per window because their time loop is sequential.
Compute is not the constraint; sensors, users and labels are.

**Limitations (§16.3), stated plainly:** laboratory protocol (one phone model, fixed waist position, 30 adults aged
19–48 — free living, other placements and other populations untested); transitions removed by the dataset authors,
so postural transitions are never evaluated; only 5 validation subjects, so selection among close models is noisy
(and demonstrably so); the authors' body/gravity separation was applied over whole recordings and may not be exactly
reproducible causally on-device; MPS training is not bit-wise deterministic; no Jetson numbers.

**Next steps:** subject-grouped cross-validation for selection; per-user calibration or test-time adaptation for
outlier users (subjects 9, 10); noise and sensor-dropout augmentation; fusing learned with hand-crafted features;
causal smoothing across consecutive windows; quantised on-device deployment with measured energy.

---

## 8 — Live explanation & reproducibility (§17) — run this, in this order

1. Open the notebook: every table and figure is already visible. Nothing needs retraining.
2. **§14 Table 18** → "one table, 12 models, same 2,947 windows, the test set touched once."
3. **§13 Table 17** → "the finalist was picked by code on validation, and the margin was half a seed sd."
4. **§15.2 Fig. 16a** → "per-subject accuracy 0.59 to 1.00 — bigger than any gap between models."
5. **§16.2 Fig. 18a** → "and this is why we still prefer the learned model."
6. **§17 Table 25** → environment, commit, **315 logged training runs**, 29.2 min of recorded training time.
7. **Run `smoke_test()` live — ≈1 s.** It re-reads the raw files from disk, rebuilds the imputer/scaler from
   `models/preprocessing.json` and the finalist from `models/finalist.json` + `.pt`, asserts **64/64 locked
   predictions reproduce**, then takes one optimiser step on a tiny CNN. Committed output: *SMOKE TEST PASSED in
   1.1s · 64/64 locked predictions reproduced · mini-step loss 1.963*.
8. Offer `artifacts/all_runs_log.csv` (315 rows, one per model × config × seed) and `artifacts/hpo_optuna_CNN.csv`
   (all 30 trials) if asked for the raw evidence.

### Anticipated questions

**"Your Optuna model is worse than your grid model on test. Why is it the finalist?"**
Because selection has to be made before seeing the test set, and on validation it was the best by the pre-declared
rule. Re-picking CNN-HPO2 *after* reading Table 18 would make the test set a selection set and the reported number
meaningless. The right conclusion is the one in §14: with 5 validation subjects a +0.007 lead is inside the noise,
and we quantified that rather than quietly swapping models.

**"So deep learning lost to logistic regression?"**
On clean test data it is a tie, not a loss — the paired subject-bootstrap interval is [−0.046, +0.002]. On noisy or
incomplete sensors it is not close: at 0.25 × channel noise the finalist keeps 89.7 % and LogReg drops to 59.7 %;
without the gyroscope, 86.2 % vs 49.6 %. LogReg is also given the 201 hand-crafted features as a head start; the
networks had to infer them from raw signals.

**"Why does the Transformer underperform?"**
Sequence length and dataset size. 128 samples of a periodic gait signal contain no long-range dependency for
attention to exploit, and with 16 training subjects an architecture without a locality prior overfits — it peaks
after ≈2.7 epochs. Patch 16 beats patch 8 consistently, which is the same finding from the other direction: it wants
more context per token, i.e. more convolution.

**"Show me that your HPO protocol was fixed in advance."**
The markdown cell above §12's code states the model-choice rule, the space, the sampler and seed, the 30 × 3 budget,
the objective and the stopping rule; `HPO_SPACES` is written for all seven families, not just the one that won, and
trial 0 is the warm start from the grid optimum. Same pattern in §10.2 with `REFINE_GRIDS`.

**"The handout said chronological split."**
Subject-wise with time order preserved inside each subject, justified in §2.1 with our own evidence: no global
timeline exists in this release; a chronological tail is class-incomplete because every subject follows the same
fixed protocol order (Fig. 3); and a random window split leaks — Table 4 measures it (RF 0.978 random-split vs 0.890
subject-wise). Time is never shuffled, and the operational target is a *new user*, which is what this split measures.

**"Did you do the hardware deployment bonus?"**
No. No board was available, and we did not want to claim numbers we had not measured. Table 24 gives the
device-independent proxy instead, including the single-thread latency that stands in for an embedded core.

**"Can you re-run something?"**
Yes — any cell from §13 onward re-renders from the locked artefacts and the cache; §15 and §16 recompute from the
saved predictions. `smoke_test()` is the fastest end-to-end check at ≈1 s. Figures redraw from in-memory results, so
a displayed example (subject, class, confidence threshold) can be changed on the spot.

---

## Numbers worth memorising

* 12 models · 7 neural families · 102 searched configurations · **315 runs** · 29.2 min recorded training
* finalist **CNN-Optuna**: filters 64 / kernel 9 / 4 blocks / dropout 0.58 / lr 1.6e-3 · 116,934 params
* validation **0.9298 ± 0.0144** (+0.0069 over the grid CNN) → test **0.9019 acc / 0.9016 macro-F1 / κ 0.8822**
* 5-seed test accuracy **0.9072 ± 0.0083** · ECE 0.0413 · bootstrap CI [0.804, 0.966]
* finalist − LogReg paired CI **[−0.046, +0.002]** → tie on clean data
* SIT ↔ STAND = **67 %** of all errors · per-subject accuracy **0.585 → 1.000**
* confidence ≥ 0.9 → 96.5 % accurate; < 0.6 → 48.6 %
* noise 0.25×: finalist **0.897** vs LogReg **0.597**; gyro missing: **0.862** vs **0.496**
* L = 64 matches L = 128 → the buffer could be halved
* 0.111 ms per window on 1 CPU thread = **11,547×** real-time margin · 468 kB of weights
* smoke test **1.1 s**, 64/64 locked predictions reproduced
