Section 2
when we don't split by person there is overlapping windows causing leakage also there 

Section 7
comparing all stage 1 models 

logistic regression and CNN performed the best.

logistic regression is much simpler but does well because it is given hand crafted features where as CNN has to infer them. 

Also, most heavily regularised configuration won in both grids because there are only 16 subjects to go off of 

Section 8
The MLP flattens the window while the CNN works better by actually identifying the patterns. The RNN works as a rolling summary of the data

This should help because things like walking is a temporal activity so reading it left to right should help the model better understand it. 

Plain RNN has a hard time decideing what to keep and an obvious vanishing gradient problem. 

We add gates with LSTM and GRU to help with this

LSTM>GRU>RNN

RNN is super weak and unstable 

one layer LSTM beats 2 layers because it starts losing the capacity for regulization 

CNN is till way faster to train for a very similar score costing 4x less

We think the reason for this is because there isn't enough walking strides in each window. memory archietectures work better when there is a longer horizon period

it also doesnt help the differentiation of sitting and standing because those depend on a gravity vector not anything memory based and its static  















































# Stage 2 demo notes (Lab 9) — what to say, in order

Marking: models 4.0 · controlled comparison 2.0 · HPO evidence 1.0 · model selection 1.5 · live explanation 1.5.
Each heading below is one marking line. Numbers are the committed ones (seeds 42–44, validation only).

---

## Models implementations (4.0)

### RNN / LSTM / GRU — §8, Table 9, Fig. 8
One class, `RecurrentNet`, three cell types. Only the gate mechanism changes, so the comparison isolates gating
rather than confounding it with a different head, depth or optimiser.

* reads `(N, T, C)` = 128 steps × 9 channels, **unidirectional** → causal by construction
* classifies from the **last hidden state** only — nothing after the decision point is visible
* grid: hidden {64, 128} × layers {1, 2}, dropout 0.2, lr 1e-3 → 4 configs × 3 cells × 3 seeds = **36 runs**

What the result shows:

| cell | best mean val macro-F1 | sd over 3 seeds | params |
|---|---|---|---|
| LSTM | 0.9210 | 0.0251 | 71,942 |
| GRU | 0.9057 | 0.0163 | 39,750 |
| RNN | 0.8679 | 0.0399 | 18,566 |

* the vanilla RNN carries information through 128 tanh updates with no gate — the gradient from the final step
  vanishes before it reaches the early samples, so the beginning of the window is effectively unused
* worst config of all 193 runs is RNN hidden 64 / 1 layer: 0.7903 with sd **0.0974** — unstable, not just weak
* LSTM/GRU gates fix exactly that, and the ranking RNN < GRU < LSTM is the expected one
* recurrent models are the **slowest to train** (RNN 27.6 s, GRU 33.8 s vs CNN 2.0 s) — the time loop cannot be
  parallelised over the 128 steps, and this is a property of the architecture, not of our implementation

### TCN — §9, Table 10, Fig. 9
Residual blocks of two **causal dilated** convolutions, dilation 1, 2, 4, … Depth is not a hyper-parameter we
guessed: levels = smallest L with receptive field `1 + 2(k−1)(2^L − 1) ≥ 128`, so the field provably covers the
whole window (k=3 → 253, k=5 → 249, k=7 → 181).

* **causality is asserted, not claimed** — the cell perturbs the last input sample by +5 and asserts every earlier
  activation is unchanged (`torch.allclose`, atol 1e-5). If padding were symmetric this assert fails.
* grid: channels {32, 64} × kernel {3, 5} × dropout {0.1, 0.3}, lr 1e-3 → 8 configs × 3 seeds = **24 runs**
* best: channels 64, kernel 5, dropout 0.1 → **0.9217 ± 0.0064**, the *most stable* of the strong models
* it matches the CNN's accuracy with 2.4× the parameters (190 k vs 80 k) and 5× the training time

### Point to make
The TCN and the recurrent stack are both causal and both read the same window; the Stage-1 CNN is not causal (it
pools over the whole 2.56 s). That is legitimate here because h = 0 — the window *is* the past — but it is the one
architectural asymmetry in the comparison, and it is worth saying out loud before being asked.

---

## Controlled comparison (2.0) — §10.1, Table 11, Fig. 10, Table 15

Nothing moves except the architecture:

* same split (`SPLIT_ID`: 16 train / 5 val / 9 official test subjects, subject-wise, time order preserved)
* same windows (L = 128, hop 64, h = 0), same preprocessing fitted on **training subjects only**
* same `PROTOCOL` dict: cross-entropy, AdamW, wd 1e-4, grad clip 1.0, batch 128, max 60 epochs, patience 10 on
  val loss, ReduceLROnPlateau, no augmentation
* same metric and same decision rule: **mean validation macro-F1 over seeds 42–44**
* `SPLIT_ID` and `PROTOCOL` are **hashed into every run key**, so changing either invalidates the cache instead of
  silently mixing runs trained under different rules

Leaderboard (validation, 3-seed mean):

| model | val macro-F1 | sd | params | train s | CPU ms/window |
|---|---|---|---|---|---|
| CNN | **0.9229** | 0.0102 | 79,878 | 2.03 | 0.205 |
| LogReg (201 features) | 0.9221 | — | 1,212 | 0.10 | 0.128 |
| TCN | 0.9217 | 0.0064 | 190,150 | 9.62 | 0.796 |
| LSTM | 0.9210 | 0.0251 | 71,942 | 8.58 | 0.830 |
| GRU | 0.9057 | 0.0163 | 39,750 | 33.75 | 1.306 |
| RandomForest | 0.9014 | — | 70,476 nodes | 0.85 | 13.44 |
| MLP | 0.8867 | 0.0003 | 296,710 | 0.53 | 0.012 |
| RNN | 0.8679 | 0.0399 | 18,566 | 27.64 | 0.339 |
| Majority | 0.0573 | — | 0 | 0.05 | 0.066 |

Three things to say about this table:

1. **The top four are statistically tied.** CNN 0.9229, TCN 0.9217, LSTM 0.9210 and the refined CNN 0.9224 span
   0.0019 — smaller than the seed sd of any one of them (0.006–0.025). Anyone claiming "the CNN beats the LSTM"
   from this data is reading noise.
2. **Cost is not tied.** Same accuracy band, 1 order of magnitude apart in training time (2 s vs 34 s) and
   4× in latency. That is where the decision actually gets made.
3. **The baselines are still in the comparison and still competitive.** Logistic regression on 201 hand-crafted
   per-window statistics sits second at 0.9221 with 1,212 parameters. The deep models have not yet earned their
   complexity on this dataset — Table 11 says so explicitly rather than hiding the baseline.

Cost table (§11, Table 15) adds time per epoch, throughput and a real-time factor: the budget is one decision per
1.28 s and the finalist needs 0.205 ms, so **6,250× headroom** on a laptop CPU.

---

## HPO evidence (1.0) — §10.2, Table 12, Fig. 11

Declared **before** any refined result is shown, in the markdown cell above the code:

| | |
|---|---|
| which model | the family with the highest 3-seed validation mean in Table 11, tie-break fewer parameters — **selected by code**, `max(FAMILY_BEST, key=…)` |
| search space | one pre-registered refinement grid **per possible leader** (`REFINE_GRIDS` dict, all six written down) so the plan cannot be fitted to the winner |
| budget | every config of that grid (≤ 16) × 3 seeds (42–44) |
| objective | mean validation macro-F1, tie-break fewer parameters |
| stopping rule | per run: §4 early stopping, patience 10 on val loss, max 60 epochs. Search: stops when the grid is exhausted — no adaptive peeking |

The leader came out as CNN, so the executed grid was filters {64, 128} × kernel {7, 11} × blocks {3, 4} ×
dropout {0.3, 0.5}, lr fixed at the selected 1e-3 → 16 configs × 3 seeds = **48 runs**.

**The honest result: HPO did not help.** Best refined config (64 / 11 / 4 / 0.3) = 0.9224 ± 0.0130, against 0.9229
pre-HPO. Fig. 11 shows why: the per-hyper-parameter marginals are flat and every one of the 16 trials sits within
0.007 of the others — the response surface around the Stage-1 optimum is a plateau, so extra width, depth or kernel
length buys nothing measurable. A negative HPO result reported as negative is the evidence; replacing the finalist
with a 142 k-parameter model to gain −0.0005 macro-F1 would be the mistake.

---

## Model selection (1.5) — §10.3, Table 13

* candidates: the six family winners **plus** the refined CNN = 7
* rule: highest 3-seed validation mean macro-F1, tie-break fewer parameters — evaluated by `sort_values`, so the
  name of the architecture never enters the decision
* finalist: **CNN, filters 64 / kernel 9 / blocks 3 / dropout 0.3 / lr 1e-3, 79,878 parameters, 0.9229 ± 0.0102**
* tie-break actually mattered: CNN-HPO2 (0.9224, 142 k) and TCN (0.9217, 190 k) are within noise, and the rule
  resolves it toward the cheapest model instead of toward whichever architecture sounds newest
* checkpointed: `models/stage2_finalist.pt|json` (weights + config + seed + run key + `SPLIT_ID` + full `PROTOCOL`
  + class names + channels + 64 locked predictions), one `best_<family>.pt|json` per family, and
  `models/preprocessing.json` — the median imputer and per-channel scaler **fitted on training subjects only**
* `artifacts/stage2_runs_log.csv` = one row per model × config × seed, all **193 runs**, 21.3 min of recorded
  training time
* the test set was not consulted for any of this. Table 14 reports a test snapshot **after** the models were
  frozen, for the demo only, and it is fed back into nothing.

---

## Live explanation (1.5) — run this, in this order

1. Open the notebook — every table and figure is already visible, no retraining needed.
2. §10.1 Table 11 → "nine models, one protocol, four of them tied."
3. §10.2 markdown → "space, budget, objective, stopping rule — written above the results" → Table 12 / Fig. 11 →
   "and it bought nothing, which is the finding."
4. §10.3 Table 13 → "the code picks the finalist, tie-break on parameters."
5. §11 Table 15 → "this is the cost half of the comparison."
6. Run `smoke_test()` live: **1.4 s**, rebuilds the finalist and all 7 family checkpoints from disk, reproduces
   64/64 locked predictions, takes one optimiser step.

### Anticipated questions

**"Why is the CNN still winning after you added sequence models?"**
It is not winning by a margin — it is tied with the TCN, the LSTM and its own refinement, and the tie is broken on
cost. Also: 2.56 s of a periodic gait signal is short. Gating and long-range dilation pay off when the dependency
is longer than the window the convolution already covers; at 128 samples a 3-block kernel-9 CNN already sees the
whole thing.

**"Why does the LSTM look best on the test snapshot's seed-42 column (0.9392 val / 0.8843 test)?"**
Seed noise — its seed sd is 0.0251, the largest of the strong models. That is exactly why selection uses a 3-seed
mean and not a single lucky run, and why we did not let the test column reorder anything.

**"The handout said chronological split."**
We use subject-wise with time order preserved inside each subject, justified in §2.1 with our own evidence: there
is no global timeline in this release; every subject follows the same fixed protocol order (Fig. 3) so a
chronological tail is class-incomplete; and a random window split leaks because neighbours share 64 of 128 samples
— Table 4 measures it (RF 0.978 random-split val accuracy vs 0.890 subject-wise). Time is never shuffled.

**"Did you do the Jetson deployment?"**
No board, so no on-device numbers are claimed — stated plainly in §11. The stand-in is CPU latency, throughput and
the real-time factor in Table 15, measured on the same host for all nine models, plus the finalist's 80 k
parameters (≈ 320 kB fp32). The budget is 1.28 s per decision and the measured cost is 0.205 ms.

**"What's still open going into Stage 3?"**
SITTING ↔ STANDING is still most of the error (two static postures separated by a subject-dependent gravity tilt,
which the hand-crafted features hand to LogReg explicitly and the networks have to infer). And validation → test
drops (LSTM 0.937 → 0.884) are larger than the gaps between models, so between-subject shift, not architecture, is
the dominant term. Stage 3 adds the Transformer, seed-averaged Optuna HPO, subject-level bootstrap intervals and a
failure analysis before any ranking is claimed.

---

## Numbers worth memorising

* 9 models · 1 protocol · 64 searched configurations (48 family grids + 16 HPO) · **193 runs** · 21.3 min recorded training
* finalist CNN **0.9229 ± 0.0102** val macro-F1, 79,878 params, 2.0 s train, 0.205 ms/window
* HPO: 16 × 3 runs → 0.9224, i.e. **no improvement**, plateau
* top four within **0.0019**, seed sd 0.006–0.025 → tied
* test snapshot (frozen, reporting only): CNN-HPO2 0.9196 acc · LogReg 0.9209 · CNN 0.9009 · TCN 0.9006
* smoke test **1.4 s**, 64/64 predictions reproduced, 7 checkpoints rebuilt from disk
