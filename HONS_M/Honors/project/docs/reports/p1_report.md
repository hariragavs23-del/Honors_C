# P1 — Centralized non-private ceiling (BLOCKING PHASE)

**Status: complete. Verdict: D1 is CONFIRMED. The paper's non-private ceiling is
broken, and the cause is now identified precisely.**

Artifacts: `p1_centralized_ceiling.csv`, `p1_raw.json`,
`p1_centralized_ceiling.log`. 3 seeds {42, 123, 456}, identical fixed held-out
test set (31,563 rows), encoder-derived class order.

---

## 1. Headline numbers

| Model | Train rows | Accuracy | Macro-F1 | Weighted-F1 | Δacc vs fed-NoDP |
|---|---:|---|---|---:|---:|
| RF-old-repro (n=20, depth 20, 10k subsample) | 10,000 | 0.9217 ± 0.0008 | 0.8449 ± 0.0010 | 0.9205 | **+0.1862** |
| RF-20-full (n=20, depth 20, all data) | 126,237 | 0.9302 ± 0.0007 | 0.8516 ± 0.0007 | 0.9286 | **+0.1947** |
| **RF-100-full (n=100, no depth cap)** | 126,237 | **0.9347 ± 0.0002** | **0.8558 ± 0.0002** | 0.9336 | **+0.1992** |
| MLP-sgd-fed (SGD lr=0.5, mom=0.9) | 126,237 | 0.3135 ± 0.0000 | 0.0955 ± 0.0000 | 0.1496 | −0.4220 |
| **MLP-adam (Adam lr=1e-3)** | 126,237 | **0.8596 ± 0.0016** | **0.7874 ± 0.0025** | 0.8569 | **+0.1241** |
| *federated NoDP (v2 reference)* | 126,237 | *0.7355 ± 0.0117* | *0.6719 ± 0.0134* | *0.7281* | — |

## 2. The retired pipeline's RF number reproduces exactly

`RF-old-repro` uses the retired `train_multi_run.py` configuration verbatim
(`n_estimators=20, max_depth=20`, 10,000-row subsample) and yields
**0.9217 accuracy / 0.8449 macro-F1**. The retired pipeline reported 0.9223 /
0.8461 for seed 42; we measure 0.9223 / 0.8461 for seed 42. That artifact was
genuine, and it is reproducible on the current data.

Removing the arbitrary 10k subsample and using a properly sized forest raises
this to **0.9347 / 0.8558**. This is the real centralized ceiling for this data.

## 3. Two distinct losses, not one

The 19.9-point gap between the best centralized model and federated NoDP
decomposes into two separate causes:

| Step | Δ accuracy | Δ macro-F1 | Attributable to |
|---|---:|---:|---|
| RF-100-full → MLP-adam (centralized) | −0.0751 | −0.0684 | **model class**: a 4-layer MLP on 42 standardized tabular flow features is simply weaker than a random forest on this data |
| MLP-adam (centralized) → federated NoDP | −0.1241 | −0.1155 | **federation + non-IID + training budget + optimizer** — none of it privacy |
| federated NoDP → DP rows | −0.005 to −0.08 | −0.01 to −0.15 | privacy (the only part the paper currently attributes) |

**Neither of the first two losses is privacy, and together they are ~2.5× larger
than the largest privacy cost we measured.** The claim "correctly implemented
DP-SGD is nearly free" is therefore measured against a ceiling that is ~19.9
accuracy points below what this dataset supports. D1 is confirmed as stated.

## 4. The federated hyperparameters are catastrophically wrong without noise

This is the most consequential finding, and it was not anticipated in the
diagnosis.

`MLP-sgd-fed` uses exactly the configuration the v2 experiments selected
(SGD, lr=0.5, momentum=0.9). Trained centrally it **diverges to NaN in the
first epoch** and stays at 0.3135 accuracy (a degenerate single-class
predictor) for all 80 epochs, across all 3 seeds. Its per-class F1 is
`{DDoS 0.477, MITM 0.000, Malware 0.000, Normal 0.000, Reconnaissance 0.000}` —
it predicts essentially one class.

The same architecture with Adam at lr=1e-3 reaches 0.8596. So the architecture
is fine; the learning rate is not.

**Why this matters for the whole v2 result set.** In the federated DP pipeline,
lr=0.5 did not diverge — because per-example gradient clipping to C=1.0 bounds
every update. Clipping was silently acting as a stabiliser for a learning rate
that is otherwise divergent. That is exactly the confound D3 predicted: the
hyperparameters were selected under noise (at ε_t=1.0) where clipping masks
their instability, then applied to the non-private baseline, where nothing
masks it. The v2 NoDP row is not a fair ceiling — it is a run kept alive by
gradient clipping.

Note this also explains an anomaly observed during v2: at lr=1.0 the *NoDP*
control diverged while the *DP* rows trained fine. That was the same effect,
one notch further along, and it was read at the time as a reason to prefer
lr=0.5 rather than as evidence that the whole lr region was unsafe.

## 5. The rare-class ceiling is ~0.52, not 1.0

Per-class F1 (mean over 3 seeds):

| Model | DDoS | MITM | Malware | Normal | Reconnaissance |
|---|---|---|---|---|---|
| RF-100-full | 0.9543 | **0.5212** | 0.9209 | 0.9822 | 0.9002 |
| MLP-adam | 0.9010 | **0.5030** | 0.8471 | 0.9119 | 0.7740 |
| MLP-sgd-fed | 0.4773 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

MITM saturates near **0.52 even for an unconstrained centralized random
forest**. So the rare-class story needs restating: DP does degrade MITM sharply
(0.10 at ε_t=0.1 in v2), but the headroom it is being compared against is 0.52,
not 1.0. MITM is partly irreducible on this data (970 training rows,
244 test rows) — which is also a direct input to P7 (the collision/label-noise
question).

## 6. Answer to the question P1 was asked to settle

> "If the centralized RF reproduces ~0.92 while your federated NoDP MLP sits at
> 0.7355, you've found a 19-point gap that has nothing to do with privacy."

Confirmed: the gap is **+0.1992 accuracy / +0.1839 macro-F1** (RF-100-full vs
federated NoDP). It is not attributable to privacy, and it splits into a
model-class component (7.5 pts) and a federation/optimizer component (12.4 pts).

> "If instead the centralized MLP also lands near 0.73, then the loss is
> inherent and your current results are honest as they stand."

This branch is ruled out. The centralized MLP reaches 0.8596, not ~0.73.

**Consequence: the rest of the plan is required.** P2 (retune for NoDP on its own
terms) is not optional cleanup — the current NoDP configuration is divergent
without clipping, so every "cost of privacy" delta in v2 is measured from the
wrong origin and must be recomputed after P2. P3's attribution ladder now has a
concrete, quantified target to decompose.

## 7. What I did not do

- Did not change any hyperparameter to improve any DP result. The two MLP
  optimizer settings were fixed in advance: one to replicate the federated
  configuration, one as a standard centralized default.
- Did not report best-observed-along-trajectory values as results. Final-epoch
  values are reported; best-observed is recorded in `p1_raw.json` under
  `best_observed_*_testpeek` and used nowhere.
- Did not touch any v2 artifact. All new output is under `results/tables/v3/`.

## 8. Recommended P2 scope (for approval)

P2 as specified sweeps optimizer × learning rate × local steps for federated
NoDP. Given P1, two additions are warranted:

1. **Include Adam** in the federated sweep with real weight — P1 shows Adam is
   the only optimizer that trains this architecture reliably without clipping.
   The v2 pilot rejected Adam based on a comparison at ε_t=1.0 only.
2. **Sweep local steps upward.** 20 steps/round × 50 rounds = 1,000 steps per
   client; the centralized MLP needed ~20 epochs over 126k rows (≈9,800 steps at
   batch 256) to reach 0.86. The federated NoDP row is very likely also
   *undertrained*, independently of the optimizer problem.

Both are already in the P2 specification; P1 just makes clear they are the
decisive axes rather than secondary ones.

**Stopping here for review, as directed.**
