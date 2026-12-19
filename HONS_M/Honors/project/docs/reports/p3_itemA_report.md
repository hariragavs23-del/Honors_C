# P3 item A (BLOCKING) — Validation shard and configuration re-ranking

**Status: complete. The declared configuration CHANGES. Stopping here as the
directive requires. Items B, C, D and E are not run to completion; D was run
opportunistically because it needs no compute and its findings are recorded
separately in `p3_reference_audit.md`.**

Scripts: `experiments/p3_validation_shard.py` (A1),
`experiments/p3_validation_rerank.py` (A2/A3),
`experiments/p3_search_privacy.py` (A3 agreement + A4),
`experiments/p3_paired_tests.py` (paired tests, used here for the decision).

Outputs: `p3_validation_shard_spec.md`, `p3_validation_split.npz`,
`p3_validation_reranking.csv`, `p3_validation_rerank_raw.json`,
`p3_search_privacy_cost.md`, `p3_paired_tests.csv`,
`p3_regeneration_list.md`, 192 per-run artifacts in `p3_runs/`.

Instrumentation added to the runner (secondary evaluation set, per-example norm
probe) is read-only; `verify_dpsgd_v2.py` still passes all 48 checks.

---

## 0. Headline

1. **The test-split selection was NOT optimistic.** Scoring the *same* trained
   models on the validation shard and on the test set gives Spearman
   $\rho = 0.9968$ over 64 cells, mean gap $-0.0002$, and the argmax over $C$
   agrees at **all four** privacy levels. The optimizer selection also agrees.
   The problem item A was built to detect is not present.
2. **But the audit found two real errors in P2.5, both from the grid rather than
   the scoring set, and both fatal to a headline claim.**
   - **There is no interior optimum in $C$ without privacy.** P2.5 declared
     $C^\star=16$ "interior" by comparing it to $C=32$ across a difference
     inside seed noise. Extending the ladder to 64 and 128 shows macro-F1 rising
     monotonically toward the unclipped ceiling. This was also logically
     necessary and I missed it: at $z=0$ the total cost *is* the clipping bias,
     which P2.5 itself reported as monotone decreasing in $C$.
   - **$C=4$ and $C=8$ are statistically indistinguishable at every DP level**,
     in both scorings. The argmax flips between the 85%-data and 100%-data runs
     for exactly that reason. The declared $C=8$ is therefore not established,
     and the monotone ordering $16\to8\to4$ in the abstract is unsupported at
     both ends.
3. **The reported $\epsilon$ does not cover the search, and the search has no
   finite $\epsilon$ at all** — 198 of 453 runs were non-private. §A4.

---

## 1. A1 — the validation shard

Per-client stratified holdout, 15%, drawn *inside* the unchanged
Dirichlet($\alpha{=}0.5$, seed 42) partition so client membership is
bit-for-bit identical to every P1/P2/P2.5 run. Full justification, sizes and
class distributions in `p3_validation_shard_spec.md`.

| | rows | MITM | notes |
|---|---|---|---|
| training (85% of each client) | 107,325 | 828 | client sizes 1,278–18,872 |
| validation shard (union of holdouts) | 18,912 | 142 | 0.75% MITM |
| test set (untouched) | 31,563 | 244 | 0.77% MITM |

Index-level disjointness verified by assertion. Row-level overlap audit:
validation↔training feature-vector collisions **4.06%**, validation↔test 3.30%,
training↔test 3.16% (the previously known rate). The validation rate is slightly
higher because the shard is drawn from the same clients; it is the same
coarse-standardisation artifact, not a new one.

**The confound and its control.** A selection run differs from the runs it
audits in two ways at once: it trains on 85% of the data *and* it is scored on
validation. So every run scores the same global model on **both** sets each
round. Comparing the two scorings of an identical model isolates the
scoring-set effect, which is the quantity A3 needs.

---

## 2. A2 — what was run

64 configuration cells, 3 seeds each (the same seeds as the original selection,
so every comparison is paired), 192 runs.

- **V1, optimizer sweep at $C{=}1$** (the value in force when P2 chose the
  optimizer): Adam $lr\in\{10^{-3},3{\times}10^{-3},10^{-2},3{\times}10^{-2}\}$
  and SGD $lr\in\{0.1,0.5,1.0,2.0\}$ at momentum 0.9, each at NoDP and
  $\epsilon_t\in\{0.1,0.5,1.0\}$. Both grids closed **interior**
  (Adam $10^{-2}$, SGD $0.5$).
- **V2, clipping sweep at Adam $lr{=}10^{-2}$**: $C\in\{0.5,1,2,4,8,16,32\}$,
  extended by boundary closure to **64 and 128** because NoDP kept optimising at
  the top of the grid.

---

## 3. A3 — validation versus test

### The rankings agree

| quantity | value |
|---|---|
| cells compared | 64 |
| Spearman $\rho$ (validation vs test macro-F1) | **0.9968** ($p=9.9\times10^{-70}$) |
| Kendall $\tau$ | 0.9653 |
| Pearson $r$ | 0.9986 |
| mean(validation − test) | **−0.0002** |
| sd of the gap | 0.0069 |
| max absolute gap | 0.0195 |
| privacy levels where the argmax over $C$ agrees | **4 of 4** |

| level | argmax $C$ on validation | argmax $C$ on test | agree |
|---|---|---|---|
| NoDP | 128 | 128 | yes |
| $\epsilon_t=0.1$ | 4 | 4 | yes |
| $\epsilon_t=0.5$ | 4 | 4 | yes |
| $\epsilon_t=1.0$ | 8 | 8 | yes |

**Verdict on optimistic selection: not detected.** Validation and test rank the
64 cells almost identically and pick the same $C$ at every level. Validation
sits $0.0002$ below test on average, which is unremarkable given the smaller
shard and its marginally higher collision rate.

**Optimizer: AGREES with the incumbent.** Averaged over the four levels,
validation selects Adam $lr{=}10^{-2}$, the declared configuration. The
per-level winners also reproduce the *inversion* found on the test split: Adam
best at NoDP and at $\epsilon_t=0.1$, SGD best at $\epsilon_t=0.5$ and $1.0$.

### But the C declaration does not survive

Macro-F1 on the 85%-data runs (validation / test):

| $C$ | NoDP | $\epsilon_t{=}0.1$ | $\epsilon_t{=}0.5$ | $\epsilon_t{=}1.0$ |
|---|---|---|---|---|
| 0.5 | 0.6614 / 0.6685 | 0.5608 / 0.5456 | 0.6347 / 0.6376 | 0.6430 / 0.6500 |
| 1 | 0.6925 / 0.7010 | 0.5658 / 0.5538 | 0.6458 / 0.6451 | 0.6627 / 0.6678 |
| 2 | 0.7079 / 0.7185 | 0.5740 / 0.5612 | 0.6533 / 0.6563 | 0.6709 / 0.6741 |
| 4 | 0.7074 / 0.7150 | **0.5811 / 0.5718** | **0.6632 / 0.6699** | 0.6805 / 0.6864 |
| 8 | 0.7276 / 0.7355 | 0.5648 / 0.5635 | 0.6565 / 0.6605 | **0.6840 / 0.6902** |
| 16 | 0.7357 / 0.7426 | 0.5540 / 0.5527 | 0.6561 / 0.6556 | 0.6809 / 0.6789 |
| 32 | 0.7517 / 0.7566 | 0.5491 / 0.5358 | 0.6286 / 0.6316 | 0.6455 / 0.6457 |
| 64 | 0.7579 / 0.7647 | 0.5131 / 0.5037 | 0.6033 / 0.6044 | 0.6164 / 0.6197 |
| 128 | **0.7590 / 0.7663** | 0.4661 / 0.4625 | 0.5833 / 0.5862 | 0.5930 / 0.5981 |

**Finding A3.1 — NoDP has no interior optimum in $C$.** Macro-F1 rises
monotonically from $C{=}1$ to $C{=}128$ (validation $0.6925\to0.7590$; test
$0.7010\to0.7663$), with one inversion at $C{=}2\to4$ of $0.0005$, i.e. noise.
This is forced: at $z=0$ there is no noise term, the whole cost is clipping bias,
and bias decreases in $C$. P2.5 asserted *both* "clipping bias falls
monotonically in $C$" *and* "the NoDP optimum is interior at $C{=}16$", which
cannot both hold. Its boundary closure compared $C{=}16$ (0.7581 ± 0.0156) to
$C{=}32$ (0.7521 ± 0.0128) — a $0.0060$ difference against sds of $0.013$–$0.016$
— and read a noise-level inversion as a turning point. **The claim of a
non-private optimum at $C{=}16$ is withdrawn.**

**Finding A3.2 — $C{=}4$ and $C{=}8$ are not separable.** Paired over the same
seeds, $C{=}8$ minus $C{=}4$:

| level | scoring | mean diff | $d_z$ | paired $t$ $p$ | same sign |
|---|---|---|---|---|---|
| $\epsilon_t{=}0.1$ | validation | −0.0164 | −0.45 | 0.518 | 1/3 |
| $\epsilon_t{=}0.1$ | test | −0.0083 | −0.31 | 0.646 | 1/3 |
| $\epsilon_t{=}0.5$ | validation | −0.0067 | −0.97 | 0.236 | 0/3 |
| $\epsilon_t{=}0.5$ | test | −0.0093 | −1.34 | 0.147 | 0/3 |
| $\epsilon_t{=}1.0$ | validation | +0.0035 | +0.71 | 0.346 | 2/3 |
| $\epsilon_t{=}1.0$ | test | +0.0038 | +0.83 | 0.286 | 3/3 |

Nothing here reaches significance and the sign is not even consistent across
seeds at $\epsilon_t{=}0.1$. The argmax flip relative to the 100%-data runs
($C{=}8$ won at $\epsilon_t{=}0.5$ there, $C{=}4$ wins here) is what an
unresolved comparison looks like under a 15% change in training data — it is
*not* evidence that one value is right and the other wrong.

**Finding A3.3 — what the data does establish, robustly.** The *interaction* is
enormous and unambiguous even though the argmax is not. At NoDP, $C{=}128$ is
the best value tested; at $\epsilon_t{=}0.1$ the same $C{=}128$ is
catastrophic, costing $0.115$ macro-F1 relative to $C{=}4$ (validation
$0.4661$ vs $0.5811$). So:

> Without privacy, utility is monotone increasing in $C$ and there is no
> interior optimum. Under privacy an interior optimum appears, and it is small
> — in the region $C\in[2,8]$ at every budget tested. Its exact location, and
> the ordering of the optima across budgets, is not resolved at 3 seeds.

That is weaker than "the optimum shrinks $16\to8\to4$" and it is what survives.

---

## 4. A4 — search privacy cost, reported separately

Full detail in `p3_search_privacy_cost.md`. Summary:

- **Reported training $\epsilon$ (unchanged, exact):** $0.79$ / $3.48$ / $5.97$
  at $\epsilon_t = 0.1$ / $0.5$ / $1.0$ for one 50-round run.
- **Runs that touched the training data: 453** — 255 private, **198
  non-private**.
- **Our search admits no finite $\epsilon$.** Papernot and Steinke's sub-linear
  bounds require the *number* of candidates to be randomised; ours was a fixed
  grid. More decisively, 198 runs had $z=0$, and a selection informed by a
  non-private run has no finite guarantee at all — the exact failure mode their
  paper opens with. Our optimizer, learning-rate and step-budget choices were
  all made partly from NoDP runs.
- **Naive composition, had the whole search been private** (upper bound, our own
  accountant): at $\epsilon_t{=}1.0$, $\epsilon = 5.97$ for one run, $85.11$ for
  64 candidates, $414.17$ for 453. The search dominates training by two orders
  of magnitude.

This is reported beside the training $\epsilon$, never folded into it.

---

## 5. Decision

Per the A3 gate: **validation selects the incumbent optimizer (Adam
$lr{=}10^{-2}$) but does not confirm $C{=}8$.** The configuration declaration
therefore changes, and the stop condition applies.

**Revised declaration, provisional pending item B:**

- Optimizer **Adam $lr{=}10^{-2}$, momentum 0** — confirmed on validation,
  unchanged.
- Budget 20 steps/round × 50 rounds, $q{=}0.05$, $\delta{=}10^{-5}$ —
  unchanged.
- Clip norm: **$C\in\{4,8\}$ both defensible; not decidable at 3 seeds.**
  Item B's 10-seed run at $C\in\{2,4,8,16\}$ decides it. Until then no single
  value is declared.
- **The non-private reference is the unclipped run, not a clipped one at some
  $C^\star$** — there being no non-private optimum to declare.

**I am stopping here and not regenerating anything.** The regeneration list is
in `p3_regeneration_list.md`.

---

## 6. Two process notes

**On the directive's premise for item B.** The directive argued from marginal
standard deviations that only the NoDP comparison resolves. Paired testing
changes that reading substantially: seed variance is largely common-mode and
cancels in the pairing, so several differences with large marginal sds have
small paired sds. Running the full paired audit (`p3_paired_tests.csv`, 21
claims from the paper) gives a different and worse answer than either informal
reading: **with 3 seeds and Holm correction across 21 claims, only 2 survive at
$\alpha{=}0.05$** — and one of those two survives on a $d_z$ of 13.8 from three
points, which is a small-sample artifact rather than evidence. The seed-count
problem is bigger than item B assumed; it affects nearly every claim in the
paper, not just the monotone-$C$ one.

**On my own error.** The P2.5 internal contradiction (monotone bias *and* an
interior NoDP optimum) was visible in P2.5's own tables and I did not notice it.
The grid-closure rule was applied mechanically to an argmax without asking
whether an interior optimum was possible in that column at all. Boundary closure
needs a sanity check on the *shape* the mechanism predicts, not only on where the
argmax lands.
