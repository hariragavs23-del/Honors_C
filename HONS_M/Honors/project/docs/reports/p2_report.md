# P2 (BLOCKING) — Federated NoDP baseline, tuned on its own terms

**Status: complete. Stop point reached. P3 not started.**

Scripts: `experiments/p2_hyperparameter_sweep.py` (stages A–D),
`experiments/p2b_grid_closure.py` (grid closure),
`experiments/p2c_family_best_dp.py` (SGD ladder + DP at family bests),
`experiments/p2_consolidate.py` (table assembly).

Artifacts: `p2_hyperparameter_sweep.csv`, `p2b_grid_closure.csv`,
`p2c_family_best_dp.csv`, `p2_consolidated.csv`/`.json`, `p2_raw.json`,
`p2b_raw.json`, `p2c_raw.json`, per-run traces in `p2_runs/` (123 files),
logs `p2_hyperparameter_sweep.log`, `p2b_grid_closure.log`,
`p2c_family_best_dp.log`.

Every number below is recomputed from the per-run artifacts by
`p2_consolidate.py`; nothing is transcribed by hand. `+/-` is the sample
standard deviation over 3 seeds {42, 123, 456}. All v2 artifacts are untouched.

**Total: 41 configurations, 123 runs, 5.35 h of training wall-clock.**

Fixed throughout: MLP (42 inputs -> 5 classes), dropout disabled, 10 clients,
Dirichlet alpha=0.5 partition seed 42, Poisson sampling q=0.05 **held fixed**,
clip norm C=1.0, delta=1e-5, weight decay 1e-4, weighted FedAvg, exact
subsampled-Gaussian RDP accounting with max-over-disjoint-clients composition.
Local steps per round are varied through `local_epochs` (steps = local_epochs/q)
so that expected batch size and DP accounting stay comparable across budgets.

---

## 1. Why this phase existed

P1 established that the v2 configuration (SGD lr=0.5, momentum=0.9) **diverges
to NaN when trained centrally without gradient clipping** — it survived in v2
only because per-example clipping was silently stabilising a divergent learning
rate. That configuration had been selected from an eps_t=1.0 pilot and then
applied unchanged to the NoDP baseline. Every "cost of privacy" delta in v2 was
therefore measured from a broken origin.

P2 re-tunes the federated NoDP baseline on its own terms, with three additions
required by the directive: Adam as a first-class candidate, training budget as
its own swept axis, and a clipping-disabled diagnostic.

**Selection discipline.** The NoDP winner was selected on NoDP macro-F1 and
printed to the log *before any DP run started*. Every configuration tested is
reported below, including the ones that embarrass the winner. Nothing was added
or removed after seeing a DP number. The two places where a selection was made
on DP performance are flagged explicitly in §7.

---

## 2. Stage A + closure — optimizer and learning rate at NoDP, 1,000 steps

The directive asked for Adam and SGD to be swept *equally*. Stage A as first run
did not achieve that: it covered 8 SGD configurations but only 2 Adam learning
rates, and **the best configuration in both families landed on its grid
boundary** (Adam lr=0.01 was the top of {1e-3, 1e-2}; SGD lr=0.5 was the top of
{0.01…0.5}). An optimum on a boundary is not an optimum. Both grids were
extended until the selected point was interior (`p2b`, `p2c` part 1).

Budget: 20 local steps/round x 50 rounds = 1,000 gradient steps. Clipping on,
no noise. `dead` = mean number of classes with F1 < 0.01.

| config | optimizer | lr | mom | accuracy | macro-F1 | dead | s/run |
|---|---|---|---|---|---|---|---|
| A2_adam_lr0.003 | adam | 0.003 | – | 0.7703 +/- 0.0027 | **0.7135 +/- 0.0042** | 0 | 85 |
| A_adam_lr0.01 | adam | 0.01 | – | **0.7718 +/- 0.0091** | **0.7134 +/- 0.0091** | 0 | 90 |
| A2_adam_lr0.03 | adam | 0.03 | – | 0.7556 +/- 0.0169 | 0.6911 +/- 0.0244 | 0 | 63 |
| A3_sgd_lr2.0_m0.9 | sgd | 2.0 | 0.9 | 0.7564 +/- 0.0080 | 0.6890 +/- 0.0104 | 0 | 66 |
| A2_sgd_lr1.0_m0.9 | sgd | 1.0 | 0.9 | 0.7446 +/- 0.0080 | 0.6845 +/- 0.0030 | 0 | 67 |
| A_sgd_lr0.5_m0.9 | sgd | 0.5 | 0.9 | 0.7347 +/- 0.0144 | 0.6730 +/- 0.0144 | 0 | 78 |
| A_adam_lr0.001 | adam | 0.001 | – | 0.7252 +/- 0.0044 | 0.6609 +/- 0.0044 | 0 | 86 |
| A3_sgd_lr4.0_m0.9 | sgd | 4.0 | 0.9 | 0.7056 +/- 0.0199 | 0.6499 +/- 0.0199 | 0 | 66 |
| A_sgd_lr0.1_m0.9 | sgd | 0.1 | 0.9 | 0.6847 +/- 0.0030 | 0.5192 +/- 0.0030 | 1 | 86 |
| A_sgd_lr0.5_m0.0 | sgd | 0.5 | 0.0 | 0.6808 +/- 0.0029 | 0.5142 +/- 0.0029 | 1 | 76 |
| A_sgd_lr0.05_m0.9 | sgd | 0.05 | 0.9 | 0.6509 +/- 0.0003 | 0.4897 +/- 0.0003 | 1 | 77 |
| A2_adam_lr0.1 | adam | 0.1 | – | 0.6554 +/- 0.0125 | 0.4857 +/- 0.0152 | 1 | 71 |
| A_sgd_lr0.1_m0.0 | sgd | 0.1 | 0.0 | 0.6216 +/- 0.0063 | 0.4636 +/- 0.0063 | 1 | 76 |
| A_sgd_lr0.01_m0.9 | sgd | 0.01 | 0.9 | 0.6098 +/- 0.0063 | 0.4416 +/- 0.0063 | 1 | 82 |
| A_sgd_lr0.05_m0.0 | sgd | 0.05 | 0.0 | 0.5987 +/- 0.0177 | 0.4146 +/- 0.0177 | 1 | 75 |
| A_sgd_lr0.01_m0.0 | sgd | 0.01 | 0.0 | 0.5209 +/- 0.0009 | 0.2571 +/- 0.0009 | 3 | 84 |

No configuration produced a NaN update (see §8 for why that detector is not
sufficient).

**Both grids are now closed with interior optima.**

- Adam, macro-F1 vs lr: 0.001 -> 0.6609, **0.003 -> 0.7135**, **0.01 -> 0.7134**,
  0.03 -> 0.6911, 0.1 -> 0.4857. A flat plateau over 0.003–0.01 (the two differ
  by 0.0001, far inside seed noise — they are tied, not ranked), falling off
  sharply above.
- SGD (momentum 0.9), macro-F1 vs lr: 0.01 -> 0.4416, 0.05 -> 0.4897,
  0.1 -> 0.5192, 0.5 -> 0.6730, 1.0 -> 0.6845, **2.0 -> 0.6890**,
  4.0 -> 0.6499. Broad plateau over 0.5–2.0, interior peak at 2.0.

**Finding A1 — Adam's NoDP advantage over SGD is not a learning-rate artifact.**
Best Adam 0.7135 vs best SGD 0.6890 macro-F1: a gap of **0.0245**, and it
survives a 400x sweep of the SGD learning rate (0.01 to 4.0) crossed with
momentum. v2's rejection of Adam was not a close call decided badly; it was
decided on the wrong evidence (an eps_t=1.0 pilot reading the divergent-lr
symptom) and in the wrong direction at NoDP.

**Finding A2 — momentum is worth roughly one order of magnitude of learning
rate for SGD.** At every shared lr, m=0.9 beats m=0.0 (lr=0.1: 0.5192 vs
0.4636; lr=0.5: 0.6730 vs 0.5142). All 6 configurations at macro-F1 < 0.53
have at least one class fully dead, so the low end of the sweep is not merely
weaker — it is degenerate.

---

## 3. Stage B — training budget as its own axis

The centralized MLP in P1 needed ~9,800 steps to reach 0.8596. Federated NoDP
in v2 was given 1,000. Stage B varies local steps per round and total rounds
independently, for the top config in each family, with q fixed.

| config | steps/round | rounds | total steps | accuracy | macro-F1 | s/run |
|---|---|---|---|---|---|---|
| A_adam_lr0.01 | 20 | 50 | 1,000 | 0.7718 | 0.7134 | 90 |
| B_adam_lr0.01_s100_r50 | 100 | 50 | 5,000 | 0.7918 +/- 0.0114 | 0.7282 +/- 0.0114 | 400 |
| B_adam_lr0.01_s20_r250 | 20 | 250 | 5,000 | 0.7995 +/- 0.0045 | 0.7345 +/- 0.0045 | 440 |
| **B_adam_lr0.01_s100_r100** | 100 | 100 | 10,000 | **0.8048 +/- 0.0023** | **0.7403 +/- 0.0013** | 806 |
| A_sgd_lr0.5_m0.9 | 20 | 50 | 1,000 | 0.7347 | 0.6730 | 78 |
| B_sgd_lr0.5_s100_r50 | 100 | 50 | 5,000 | 0.7670 +/- 0.0035 | 0.7080 +/- 0.0035 | 380 |
| B_sgd_lr0.5_s20_r250 | 20 | 250 | 5,000 | 0.7596 +/- 0.0036 | 0.6988 +/- 0.0036 | 384 |
| B_sgd_lr0.5_s100_r100 | 100 | 100 | 10,000 | 0.7887 +/- 0.0188 | 0.7241 +/- 0.0188 | 744 |

**NoDP winner, selected on NoDP macro-F1 before any DP run:**
`B_adam_lr0.01_m0.0_s100_r100` — accuracy **0.8048 +/- 0.0023**, macro-F1
**0.7403 +/- 0.0013**, 10,000 steps, 806 s/run.

**Finding B1 — v2's federated NoDP baseline was undertrained by 3.3 accuracy
points.** Going from 1,000 to 10,000 steps buys +0.0330 accuracy / +0.0269
macro-F1 at the same optimizer, with no privacy cost at NoDP. The gap between
federated and centralized was partly a budget artifact, not a property of
federation.

**Finding B2 — at equal total gradient steps, the round/local-step split
matters for SGD and not for Adam.** Paired over the same three seeds (5,000
steps, moving from 100x50 to 20x250):

| optimizer | seed 42 | seed 123 | seed 456 | mean d(macro-F1) | sd | same sign |
|---|---|---|---|---|---|---|
| SGD lr=0.5 | −0.0090 | −0.0109 | −0.0079 | **−0.0093** | 0.0015 | yes (3/3) |
| Adam lr=0.01 | +0.0204 | +0.0002 | −0.0017 | +0.0063 | 0.0122 | no (2/3) |

For SGD, concentrating work into fewer rounds with more local steps is better in
all three seeds by a margin 6x its own spread — a small but real effect, and the
*opposite* of the usual "more communication rounds help" intuition. For Adam the
mean difference is smaller than its seed spread and the sign is not consistent;
the honest statement is that **Adam is insensitive to the split**, not that it
prefers more rounds. Mechanistically, optimizer state is reconstructed at the
start of every client-round in this implementation (`train_client_round`
constructs the optimizer), so longer local runs give SGD's momentum buffer more
time to be useful before it is discarded.

**Finding B3 — deployment cost.** The winner needs 100 communication rounds at
100 local steps: 10x the gradient work and 2x the communication rounds of the v2
baseline, for +0.027 macro-F1. The 5,000-step Adam point at 20x250 reaches
0.7345 (99.2% of the winner's macro-F1) for half the gradient work but 2.5x the
communication rounds. In a bandwidth-constrained IIoT deployment the 100x100
point is the better trade; in a compute-constrained one, 20x250 is. Wall-clock
scales close to linearly in total gradient steps (806 s vs 90 s for 10x the
steps), so gradient work, not synchronisation, dominates cost at this scale.

**Privacy cost of each budget** (analytical, exact RDP composition, printed
before any DP run):

| steps/round x rounds | eps_t=0.1 | eps_t=0.5 | eps_t=1.0 |
|---|---|---|---|
| 20 x 50 (1,000) | z=8.030, cum eps=0.79 | z=2.241, cum=3.48 | z=1.520, cum=5.97 |
| 100 x 50 (5,000) | z=17.186, cum=0.82 | z=4.079, cum=4.11 | z=2.320, cum=8.30 |
| 20 x 250 (5,000) | z=8.030, cum=1.90 | z=2.241, cum=8.72 | z=1.520, cum=15.26 |
| 100 x 100 (10,000) | z=17.186, cum=1.20 | z=4.079, cum=6.16 | z=2.320, cum=12.53 |

This is why the winner's budget is not automatically the right budget for the DP
work: at eps_t=1.0 it costs cumulative eps=12.53 against 5.97 for the baseline
budget. More local steps per round is the cheaper way to buy steps (cum eps 0.82
vs 1.90 at eps_t=0.1 for the same 5,000 steps) because within-round composition
benefits from subsampling amplification, while rounds compose across disjoint
client sets.

---

## 4. Stage C — DP at both families, eps_t in {0.1, 0.5, 1.0}

Baseline budget (1,000 steps) for all DP runs, 3 seeds. Reported for the top two
configurations per family from stage A, plus each family's post-closure best
(`p2c`). Cumulative eps is measured by the accountant, not assumed.

| config | NoDP | eps_t=0.1 (cum 0.79) | eps_t=0.5 (cum 3.48) | eps_t=1.0 (cum 5.97) |
|---|---|---|---|---|
| SGD lr=2.0 m=0.9 | **0.6890** | **0.1646 +/- 0.0571** | 0.6138 +/- 0.0245 | **0.6701 +/- 0.0202** |
| SGD lr=0.5 m=0.9 | 0.6730 | 0.5125 +/- 0.0273 | **0.6600 +/- 0.0121** | 0.6690 +/- 0.0163 |
| SGD lr=0.1 m=0.9 | 0.5192 | 0.5228 +/- 0.0055 | 0.5182 +/- 0.0034 | 0.5180 +/- 0.0031 |
| Adam lr=0.01 | 0.7134 | **0.5461 +/- 0.0416** | 0.6328 +/- 0.0100 | 0.6596 +/- 0.0118 |
| Adam lr=0.003 | **0.7135** | 0.4846 +/- 0.0040 | 0.5420 +/- 0.0244 | 0.5904 +/- 0.0025 |
| Adam lr=0.001 | 0.6609 | 0.4461 +/- 0.0076 | 0.4821 +/- 0.0041 | 0.4875 +/- 0.0011 |

(macro-F1; accuracy in `p2_consolidated.csv`.)

### Finding C1 — the best configuration depends on the privacy budget, and the ranking inverts

Column-wise winners: **NoDP → Adam** (0.7135); **eps_t=0.1 → Adam lr=0.01**
(0.5461); **eps_t=0.5 → SGD lr=0.5** (0.6600); **eps_t=1.0 → SGD lr=2.0/0.5**
(0.6701/0.6690, tied).

This is the reportable trade-off the directive asked to be stated explicitly
rather than resolved silently: **Adam wins at NoDP by 0.0245 macro-F1 and loses
at eps_t >= 0.5 by 0.027 (eps_t=0.5, consistent in 3/3 paired seeds) and 0.010
(eps_t=1.0, 2/3 seeds, inside noise).** At the tightest budget the order flips
back to Adam. There is no single configuration that is best across the privacy
spectrum.

v2's conclusion "SGD beats Adam under DP" was therefore *directionally correct
at eps_t=1.0 and wrong everywhere else*, including at NoDP where it was applied.
The error was not the ranking, it was generalising a single-eps pilot to the
whole spectrum.

### Finding C2 — tuning at NoDP is actively dangerous under DP

`SGD lr=2.0` is the NoDP-best SGD configuration and the **worst config in the
entire study** at eps_t=0.1: macro-F1 0.6890 -> **0.1646**, a loss of 0.524,
consistent across all three seeds (0.1953 / 0.0987 / 0.1997). Diagnostics show
why: mean per-example gradient norm reaches 1.75e4 and mean client loss 2.25e4
(against 4.18 and 0.71 at NoDP) with a noise-to-signal ratio of 43.6. The high
learning rate multiplies the injected noise, and **three of five classes end at
F1 = 0.0000** (MITM 0.0000, Reconnaissance 0.0000, Normal 0.0400). The same
config at eps_t=1.0 is fine (0.6701). This is a single, clean, quantified
demonstration that DP-FL hyperparameters must be selected per privacy budget —
worth a figure in the paper.

### Finding C3 — a NoDP tie is broken decisively by DP

Adam lr=0.003 and lr=0.01 are tied at NoDP (0.7135 vs 0.7134). Under DP,
lr=0.01 wins at **every** eps: +0.0615 (0.1), +0.0908 (0.5), +0.0692 (1.0). A
NoDP-only protocol would have had no basis for choosing between them and a coin
flip would have cost up to 9 macro-F1 points.

### Finding C4 — an underfit config is noise-immune, and that is not a virtue

`SGD lr=0.1` is flat across the entire privacy range (0.5228 / 0.5182 / 0.5180)
and its DP results equal its NoDP result (0.5192). Its learning rate, not the
noise, is the binding constraint. A paper reporting only this configuration
would conclude "DP is free" — at a macro-F1 22 points below the achievable
baseline, with one class permanently dead. Robustness to noise is meaningless
without a utility ceiling to compare against.

### Finding C5 — the v2 claim of "collapse below eps ~ 2" is falsified

At the properly tuned SGD config, eps_t=1.0 (cumulative eps = 5.97) reaches
macro-F1 0.6690 against a NoDP baseline of 0.6730 — a cost of **0.0039**. The
real collapse happens at eps_t=0.1 (cumulative eps = 0.79), an order of
magnitude tighter than v2 claimed.

---

## 5. Stage D — clipping-disabled diagnostic

`D_noclip_adam_lr0.01_m0.0_s100_r100`, NoDP, clipping removed entirely, 3 seeds,
at the selected winner's configuration. Permitted only for z=0; the code raises
if noise is requested without clipping, so the DP guarantee cannot be voided by
this switch.

| | accuracy | macro-F1 | NaN divergence | mean per-example grad norm | clipped fraction |
|---|---|---|---|---|---|
| with clipping (C=1.0) | 0.8048 +/- 0.0023 | 0.7403 +/- 0.0013 | no | 7.95 | 24.7% |
| **without clipping** | **0.8617 +/- 0.0013** | **0.7918 +/- 0.0013** | **no** | 0.675 | 0% |

Paired over seeds: d(accuracy) = **+0.0569 +/- 0.0021**, d(macro-F1) =
**+0.0515 +/- 0.0003**, same sign in 3/3.

### Verdict on the Section III-B claim

**The claim survives, but it needs one added sentence.**

1. **Clipping is not doing optimization work at Adam lr=0.01.** Removing it
   trains stably — no NaN, no degradation, monotone improvement. So the NoDP
   baseline is genuinely "the identical algorithm with sigma = 0", and
   DP-vs-NoDP deltas in this paper isolate the *noise* term cleanly. That
   sentence in Section III-B can stand.
2. **But clipping alone costs 5.7 accuracy / 5.2 macro-F1 points**, with 24.7%
   of per-example gradients clipped at a mean norm of 7.95 against C=1.0. The
   NoDP baseline is therefore *not* the unconstrained-FL ceiling: it already
   pays a substantial clipping bias. Section III-B must say so, because
   otherwise every "cost of privacy" number in the paper understates the true
   cost of the mechanism by ~5 points. **The paper should report both deltas:
   cost of noise (DP vs clipped NoDP) and cost of the full mechanism (DP vs
   unclipped FL).**
3. **At the v2 configuration the claim would have failed.** P1 showed SGD
   lr=0.5/m=0.9 diverges to NaN centrally without clipping. So clipping *was*
   doing optimization work in v2 — a second, independent reason to retire that
   configuration beyond its lower utility.
4. **Clipping costs more than noise does at moderate budgets.** Clipping alone:
   −0.0515 macro-F1. Noise at eps_t=1.0 on top of clipping: −0.0039. At
   eps_t=1.0 the utility cost of DP-SGD in this setting is dominated by the
   clipping bias, not by the Gaussian noise. That is a genuinely useful
   practitioner finding and belongs in the paper.

---

## 6. Revised gap decomposition (supersedes P1 §5)

Stage D changes P1's conclusion. P1 measured a −0.1241 accuracy gap from
centralized MLP to federated NoDP and attributed it to "federation/optimizer".
With budget matched (10,000 steps) *and* clipping removed, federated NoDP
reaches **0.8617** against the centralized MLP's **0.8596** — federation itself
costs nothing measurable here. Per-seed federated no-clip: 0.8586 / 0.8630 /
0.8635.

| step | accuracy | d(acc) | macro-F1 | d(mF1) | attributable to |
|---|---|---|---|---|---|
| Centralized RF, 100 trees, full pool | 0.9347 | — | 0.8558 | — | ceiling |
| Centralized MLP (Adam, ~9,800 steps) | 0.8596 | **−0.0751** | 0.7874 | **−0.0684** | model class |
| Federated NoDP, 10,000 steps, **no clipping** | 0.8617 | **+0.0021** | 0.7918 | **+0.0044** | **federation ≈ free** |
| Federated NoDP, 10,000 steps, clipping C=1.0 | 0.8048 | **−0.0569** | 0.7403 | **−0.0515** | per-example clipping bias |
| Federated NoDP, 1,000 steps, Adam lr=0.01 | 0.7718 | **−0.0330** | 0.7134 | **−0.0269** | training budget |
| Federated NoDP, 1,000 steps, SGD lr=0.5 m=0.9 (v2) | 0.7347 | **−0.0371** | 0.6730 | **−0.0404** | optimizer misselection |
| Federated DP, eps_t=1.0, SGD lr=0.5 (v2) | 0.7378 | **+0.0030** | 0.6690 | **−0.0039** | Gaussian noise |

Both columns telescope exactly to the final row. **The single largest
controllable loss in the v2 pipeline was not privacy — it was clipping bias
(−0.057), followed by optimizer misselection (−0.037) and undertraining
(−0.033). The DP noise at eps_t=1.0 contributed −0.004.**

**MITM restated against its real ceiling.** Centralized RF on the full pool
reaches MITM F1 = 0.5212 (P1); that is the ceiling, not 1.0. Federated NoDP
unclipped reaches 0.5156 — essentially at ceiling. Federated NoDP clipped:
0.4949. Under DP at eps_t=1.0: 0.4744 (SGD lr=0.5) / 0.4661 (Adam lr=0.01). At
eps_t=0.1: 0.0449 / 0.1171, and 0.0000 for SGD lr=2.0. So MITM is not a
federation or DP failure at moderate budgets — it is near-irreducible in the
features (P7 will test whether label collisions explain the 0.52), and it is DP
at tight budgets that destroys it. Any rare-class claim in the paper must be
stated relative to 0.52.

---

## 7. Configuration declared for P3–P8

Fixed for every subsequent phase, declared now, before those phases run:

- **Data / model / partition:** unchanged — MLP 42->5, dropout disabled, 10
  clients, Dirichlet alpha=0.5 seed 42, q=0.05, C=1.0, delta=1e-5, wd=1e-4,
  weighted FedAvg, exact subsampled-Gaussian RDP, max-over-disjoint-clients.
- **Budget: 20 local steps/round x 50 rounds (1,000 steps)** as the *primary*
  setting, with steps-per-round carried forward as a **swept axis in P4** rather
  than a fixed choice. Two technical reasons for the primary setting: at the
  same eps_t it keeps cumulative eps <= 5.97 instead of 12.53, so it is a
  genuinely different (and tighter) privacy regime rather than a strictly worse
  one; and at ~90 s/run it makes 5-seed multi-budget matrices affordable where
  806 s/run would not be. **Whether the value of allocation timing survives at a
  larger step budget is measured in P4, not assumed here.**

  > **Correction (P2.5, item C).** An earlier version of this section also
  > justified the 1,000-step choice on the grounds that a larger budget
  > "saturates the curve, which would pre-empt P4's whole hypothesis." That
  > reasoning was wrong and has been removed. Choosing an experimental condition
  > because it keeps a hypothesis testable is selecting conditions to protect a
  > desired result. If properly budgeted training saturates the privacy-utility
  > curve and leaves nothing for allocation to exploit, **that is the finding**
  > and the paper must report it. P4 accordingly runs at two step budgets so the
  > interaction between training budget and the value of allocation is measured.
- **Primary optimizer arm: Adam, lr=0.01, momentum 0.** It is the interior NoDP
  optimum, the best configuration at eps_t=0.1, and does not depend on clipping
  for stability.
- **Secondary optimizer arm: SGD, lr=0.5, momentum 0.9**, carried through P3 and
  P4 so the eps >= 0.5 SGD advantage is documented rather than hidden.
  **Disclosure: this arm is selected on DP performance, not NoDP.** SGD's
  NoDP-best is lr=2.0, but lr=2.0 loses 0.52 macro-F1 at eps_t=0.1 and would
  misrepresent the SGD family's behaviour under DP. Both facts are reported
  (§4, Findings C1–C2) rather than one being used to quietly pick the other.

**Reference ceilings to be cited in every subsequent table** (so no result is
ever presented without its achievable maximum):

| reference | accuracy | macro-F1 |
|---|---|---|
| Centralized RF, 100 trees | 0.9347 | 0.8558 |
| Centralized MLP | 0.8596 | 0.7874 |
| Federated NoDP, 10k steps, unclipped | 0.8617 | 0.7918 |
| Federated NoDP, 10k steps, clipped | 0.8048 | 0.7403 |
| **Federated NoDP at the canonical budget (Adam lr=0.01, 1k steps)** | **0.7718** | **0.7134** |
| ~~v2 federated NoDP (SGD lr=0.5, 1k steps)~~ | ~~0.7355~~ | ~~0.6719~~ |

**v2's NoDP baseline is superseded: macro-F1 0.6719 -> 0.7134 at the same
budget (+0.0415, purely from optimizer selection), and -> 0.7403 with a 10x
budget.** Every v2 "cost of privacy" delta measured against 0.6719 is
overstated and will be recomputed.

---

## 8. Methodological notes for the paper

1. **A NaN-based divergence detector is insufficient.** `SGD lr=2.0` at
   eps_t=0.1 completed all 50 rounds with finite update norms and was flagged
   `diverged=False`, while sitting at macro-F1 0.1646 with three dead classes
   and a loss of 2.25e4. Runs can be functionally destroyed without producing a
   NaN. The consolidation script therefore also reports a `dead_classes` count,
   and the paper should report per-class F1, not only macro averages.
2. **Reproduces the v2 number exactly.** `A_sgd_lr0.5_m0.9` gives
   0.7347/0.6730 against v2's 0.7355/0.6719 — the corrected pipeline reproduces
   the v2 configuration, so the v2->v3 differences are attributable to
   configuration, not to code changes.
3. **Boundary optima must be closed.** Both families' first-pass winners were on
   grid edges; closing the grids moved SGD's optimum by 4x in lr and confirmed
   Adam's. Reporting a boundary point as an optimum would have been a real
   defect, and it is the kind of thing the paper's practitioner checklist
   (replacing the "we fixed five defects" framing) should list.

---

## 9. Limitations of P2, stated plainly

- **3 seeds.** Adequate for the large effects (clipping −0.052, budget +0.027,
  the lr=2.0 collapse −0.52, all same-sign in 3/3) and *not* adequate for
  differences under ~0.01 macro-F1. Every such comparison above is labelled as
  inside noise rather than resolved. P3 onward uses 5 seeds.
- **DP comparisons were run only at the 1,000-step budget.** The eps-dependent
  ranking in §4 is established at that budget. Whether the same inversion holds
  at 10,000 steps is untested; the analytical privacy cost (12.53 at eps_t=1.0)
  is why it was not run, and the claim is scoped accordingly.
- **The unclipped run is a diagnostic, not a baseline.** It provides no privacy
  guarantee whatsoever and appears in this report and in the gap decomposition
  only as an upper reference point.
- **Single dataset (Edge-IIoTset) and single partition seed.** Partition
  sensitivity is not assessed in P2. The CICIDS2017 arm remains in the state P8
  will address.
- **q held fixed at 0.05 by design**, so all "steps" variation is via
  `local_epochs`. Sampling-rate effects on the utility/privacy trade-off are not
  explored.

---

## 10. Bottom line

The federated NoDP baseline is fixed and is now a real baseline: **0.7134
macro-F1 at the canonical 1,000-step budget** (from 0.6719), **0.7403 at 10,000
steps**, and **0.7918 with clipping removed** — the last of which sits at the
centralized MLP's level, showing federation itself is not what this pipeline was
losing to.

Three findings from P2 are publishable in their own right, independent of
anything the DQN does later:

1. **The optimal DP-FL configuration depends on the privacy budget and the
   ranking inverts** (Adam best at NoDP and at eps_t=0.1, SGD best at
   eps_t>=0.5), with a clean worst case: the NoDP-best SGD config loses 0.52
   macro-F1 at eps_t=0.1 and kills three of five classes.
2. **Clipping bias, not Gaussian noise, dominates the utility cost of DP-SGD at
   moderate budgets** here: −0.0515 macro-F1 from clipping alone versus −0.0039
   from noise at eps_t=1.0.
3. **At equal gradient budget, SGD prefers fewer rounds with more local work
   while Adam is indifferent** — a communication-cost result with direct
   deployment consequences.

**Stopping here as directed. P3 not started.**
