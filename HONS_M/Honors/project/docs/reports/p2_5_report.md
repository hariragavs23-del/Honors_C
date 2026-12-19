# P2.5 (BLOCKING) — Clipping norm, centralized ceiling, and a corrected justification

**Status: complete. Stop point reached. P3 not started.**

**P3's scope is affected: item A materially changed the utility numbers, so the
attribution ladder must be rebuilt at C=8, not C=1.** See §5.

Scripts: `experiments/p2_5_grad_norms.py` (A1),
`experiments/p2_5_clipping_sweep.py` (A2/A3/A4),
`experiments/p2_5_centralized_retuned.py` + `p2_5_centralized_closure.py` (B),
`experiments/p2_5_ladder.py` (ladder assembly, asserts the decomposition
telescopes).

Outputs: `p2_5_gradient_norm_distribution.csv`, `p2_5_clipping_sweep.csv`,
`p2_5_clipping_decomposition.csv`, `p2_5_centralized_retuned.csv`,
`p2_5_centralized_closure.csv`, `p2_5_attribution_ladder.csv`, raw JSON for
each, per-run traces in `p2_5_runs/`, and four logs.

All prior artifacts preserved. Instrumentation added for A1 is read-only;
`verify_dpsgd_v2.py` still passes all 48 checks and reproduces bitwise, and the
instrumented NoDP run reproduces P2's `A_adam_lr0.01` exactly (0.7718 / 0.7134).

---

## 0. Headline

1. **C=1.0 was wrong, and it was wrong in the direction nobody expected.** The
   over-clipping diagnosis was right; the *reason* given for it was not. The
   median per-example gradient norm is **0.077**, i.e. C=1.0 sits 13x *above*
   the median, not 8x below it. The distribution is extremely heavy-tailed, and
   the "mean norm 7.95" figure from P2 is produced entirely by a ~30% tail.
2. **Tuning C is worth +0.031 macro-F1 under DP and +0.045 at NoDP**, and it
   nearly **doubles rare-class (MITM) F1 at the tightest budget** (0.117 ->
   0.238). The last untuned axis is now closed.
3. **The optimal C depends on the privacy budget**: 16 at NoDP, 4 at
   eps_t=0.1, 8 at eps_t=0.5 and 1.0. All interior after boundary closure.
4. **My own P2 claim that clipping outcosts noise 13:1 was an artifact of an
   apples-to-oranges comparison and is withdrawn.** Measured consistently, the
   ratio is **~1:1**. Details and the cause in §3.3 — this is the most important
   correction in this phase.
5. **Federation costs 0.4 accuracy points, not zero** — but the criticism that
   motivated re-running it turned out to be wrong in an interesting way: the
   centralized run was not under-tuned in *learning rate* (lr=1e-3 is near
   centrally optimal; lr=0.01 is much worse centrally), it was under-tuned in
   *step budget*. §4.

---

## 1. Item A1 — the gradient-norm distribution

Adam lr=0.01, 20 steps/round x 50 rounds, 3 seeds. Exact unclipped per-example
norms captured across all 10 clients at rounds 1, 5, 10, 25, 40, 50 (~126k
norms per round per seed).

### On the C=1.0 trajectory (NoDP)

| round | median | mean | p90 | p99 | max | % > 1 | % > 4 | % > 8 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.5550 | 8.8978 | 28.60 | 80.89 | 854 | 57.7 | 35.1 | 26.1 |
| 5 | 0.2076 | 4.9936 | 17.75 | 39.96 | 2080 | 39.0 | 28.6 | 21.1 |
| 10 | 0.1472 | 5.3323 | 19.26 | 43.68 | 1728 | 35.5 | 28.0 | 22.6 |
| 25 | 0.0991 | 6.6137 | 24.88 | 60.23 | 2437 | 33.2 | 26.8 | 23.0 |
| 40 | 0.0810 | 7.0834 | 27.08 | 66.54 | 5615 | 32.1 | 26.1 | 22.5 |
| 50 | **0.0770** | **7.2033** | 27.39 | 71.13 | 4441 | **31.9** | 25.6 | 22.0 |

### On the unclipped trajectory (NoDP, C=1e9)

| round | median | mean | p90 | p99 | max | % > 1 | % > 4 | % > 8 |
|---|---|---|---|---|---|---|---|---|
| 1 | 2.7456 | 3.8891 | 8.66 | 18.25 | 333 | 79.1 | 36.7 | 11.9 |
| 10 | 1.6504 | 3.1985 | 8.63 | 17.98 | 981 | 58.2 | 28.9 | 11.6 |
| 25 | 1.3226 | 3.5984 | 10.05 | 25.77 | 1223 | 53.7 | 29.2 | 14.1 |
| 50 | **0.8277** | **4.0158** | 10.99 | 39.28 | 1311 | **48.0** | 27.5 | 14.8 |

With noise (C=1.0, eps_t=1.0) the C=1.0 pattern is slightly worse: median 0.0926
and mean 7.86 at round 50.

### What this says, and where the P2 reading was wrong

**The mean is the wrong statistic and it misled the diagnosis.** P2 reported a
mean per-example norm of 7.95 against C=1.0 and read that as "C is ~8x below the
typical gradient norm, i.e. severe over-clipping by the median-siting
heuristic." The distribution shows that is not what is happening:

- the **median is 0.077** at round 50, so C=1.0 is about **13x above** the
  median, not below it;
- **68% of examples are never clipped at all**;
- the mean of 7.2 sits above the **p75** of the distribution, dragged there by a
  tail reaching 4441.

So by the standard "site C near the median" heuristic, C=1.0 is if anything
*too large*. The distribution is effectively **bimodal**: a well-fit bulk with
tiny gradients, and a persistent ~30% subpopulation with very large ones.

**The over-clipping conclusion still holds, but for a different reason.** What
clipping damages is not the median example, it is that ~30% tail — and that tail
is not noise, it is the examples the model has not yet fitted. Clipping them at
C=1.0 divides their gradients by up to 4000x, so they never get fixed, which
keeps their gradients large, which keeps them clipped. The mechanism is visible
in the two tables: on the C=1.0 trajectory the median *falls* to 0.077 while the
mean *rises* from 5.0 to 7.2 between rounds 5 and 50 — the bulk converges while
the tail diverges. On the unclipped trajectory no such split occurs: the median
stays at 0.83 and the mean is flat around 3.2–4.0.

This is a self-reinforcing failure mode created by the clipping threshold, and
it predicts that raising C should disproportionately help the hard, rare classes.
§3.4 confirms it: MITM F1 roughly doubles at eps_t=0.1.

**Consequence for the paper:** siting C by the mean gradient norm is bad advice,
and siting it by the median would have chosen C ~ 0.08, which the sweep shows is
far worse than C=8. Neither common heuristic finds the optimum here. That is a
concrete, transferable practitioner finding.

---

## 2. Item A2 — the clipping-norm sweep

Adam lr=0.01, 20x50, q=0.05 fixed, 3 seeds, delta=1e-5, same partition. Note
**sigma = z*C**, so C is not a free-utility knob: raising it reduces clipping
bias and scales injected noise by exactly the same factor.

Macro-F1 (mean over 3 seeds):

| C | NoDP | eps_t=0.1 | eps_t=0.5 | eps_t=1.0 |
|---|---|---|---|---|
| 0.5 | 0.6805 | 0.5393 | 0.6322 | 0.6507 |
| **1.0** (setting used in all prior work) | 0.7134 | 0.5461 | 0.6328 | 0.6596 |
| 2.0 | 0.7090 | 0.5460 | 0.6363 | 0.6723 |
| 4.0 | 0.7172 | **0.5724** | 0.6498 | 0.6860 |
| 8.0 | 0.7320 | 0.5689 | **0.6629** | **0.6911** |
| 16.0 | **0.7581** | 0.5551 | 0.6538 | 0.6842 |
| 32.0 | 0.7521 | – | – | – |
| unclipped | 0.7731 | (no DP guarantee) | | |

Accuracy, injected noise, and rare-class F1:

| C | level | z | sigma = zC | accuracy | macro-F1 | clipped | noise:signal | MITM F1 | dead |
|---|---|---|---|---|---|---|---|---|---|
| 1 | NoDP | 0 | 0 | 0.7718 +/- 0.0108 | 0.7134 +/- 0.0091 | 30.5% | 0 | 0.4969 | 0 |
| 8 | NoDP | 0 | 0 | 0.7940 +/- 0.0135 | 0.7320 +/- 0.0105 | 16.2% | 0 | 0.5101 | 0 |
| 16 | NoDP | 0 | 0 | 0.8204 +/- 0.0200 | 0.7581 +/- 0.0156 | 7.5% | 0 | 0.5182 | 0 |
| unclip | NoDP | 0 | 0 | 0.8385 +/- 0.0063 | 0.7731 +/- 0.0040 | 0% | 0 | 0.5182 | 0 |
| 1 | 0.1 | 8.030 | 8.03 | 0.6878 +/- 0.0022 | 0.5461 +/- 0.0416 | 42.3% | 76.9 | 0.1171 | 0.7 |
| 4 | 0.1 | 8.030 | 32.12 | 0.6921 +/- 0.0021 | 0.5724 +/- 0.0508 | 38.2% | 83.2 | **0.2381** | 0.3 |
| 1 | 1.0 | 1.520 | 1.52 | 0.7319 +/- 0.0141 | 0.6596 +/- 0.0118 | 34.0% | 19.1 | 0.4661 | 0 |
| 8 | 1.0 | 1.520 | 12.16 | 0.7536 +/- 0.0028 | 0.6911 +/- 0.0087 | 24.2% | 21.8 | 0.4790 | 0 |

Full table in `p2_5_clipping_sweep.csv` (25 swept cells plus 2 unclipped
references = 27 rows).

**Boundary closure.** NoDP's best was C=16 at the top of the base grid, so the
grid was extended to C=32; C=32 is worse (0.7521 vs 0.7581, within seed noise),
making C=16 interior. eps_t=0.1 (best C=4), eps_t=0.5 and eps_t=1.0 (best C=8)
were interior in the base grid. **Every reported optimum is interior.**

**Unclipped reference validated by two independent code paths.** `C=1e9` (where
the clipping factor is always clamped to 1) and `clip_enabled=False` (the
separate P2 stage-D path) give *identical* results: 0.8385 / 0.7731 in both.
The reference is not an implementation artifact.

---

## 3. Item A3/A4 — decomposition, crossover, and a withdrawn claim

With U = unclipped NoDP (macro-F1 0.7731, accuracy 0.8385):

```
clipping_bias_cost(C)  = U        - NoDP(C)
noise_cost(C, eps_t)   = NoDP(C)  - DP(C, eps_t)
total_cost(C, eps_t)   = U        - DP(C, eps_t)   = bias + noise   (exactly)
```

| C | bias | noise @0.1 | total @0.1 | noise @0.5 | total @0.5 | noise @1.0 | total @1.0 |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.0927 | 0.1411 | 0.2338 | 0.0483 | 0.1409 | 0.0297 | 0.1224 |
| 1.0 | 0.0598 | 0.1672 | 0.2270 | 0.0805 | 0.1403 | 0.0538 | 0.1135 |
| 2.0 | 0.0641 | 0.1629 | 0.2271 | 0.0727 | 0.1368 | 0.0367 | 0.1008 |
| 4.0 | 0.0559 | 0.1448 | **0.2007** | 0.0674 | 0.1233 | 0.0312 | 0.0871 |
| 8.0 | 0.0411 | 0.1631 | 0.2042 | 0.0690 | **0.1102** | 0.0409 | **0.0821** |
| 16.0 | 0.0150 | 0.2030 | 0.2180 | 0.1043 | 0.1193 | 0.0739 | 0.0889 |

### 3.1 The trade-off is real and the total cost is U-shaped

Clipping bias falls monotonically in C (0.0927 -> 0.0150); noise cost is
U-shaped-to-rising; the **total** has a clear interior minimum at every privacy
level. This is a textbook bias–variance trade-off measured directly rather than
asserted, and it is the strongest single result in this phase.

### 3.2 The optimal C depends on the privacy budget (A4)

| level | best C | macro-F1 | macro-F1 at C=1 | gain (mF1) | gain (acc) |
|---|---|---|---|---|---|
| NoDP | **16** | 0.7581 | 0.7134 | **+0.0448** | +0.0486 |
| eps_t=1.0 | **8** | 0.6911 | 0.6596 | **+0.0315** | +0.0217 |
| eps_t=0.5 | **8** | 0.6629 | 0.6328 | **+0.0301** | +0.0210 |
| eps_t=0.1 | **4** | 0.5724 | 0.5461 | **+0.0263** | +0.0042 |

The optimum shrinks monotonically as the budget tightens (16 -> 8 -> 8 -> 4),
exactly as sigma = zC predicts: the tighter the budget, the larger z, and the
more each unit of C costs in injected noise. **This is a budget-dependent
hyperparameter interaction of the same class as the optimizer inversion found in
P2, and it is reported as a finding, not resolved silently.** It also means a C
tuned at NoDP (16) is *not* the right C under DP, and would cost 0.017 macro-F1
at eps_t=0.1 relative to the correct choice.

### 3.3 Withdrawn: "clipping outcosts noise 13:1"

**The P2 report claimed clipping bias costs 5.2 macro-F1 points against 0.39
from noise at eps_t=1.0, a 13:1 ratio. That claim is withdrawn.** It compared
two quantities measured under different conditions:

- the clipping cost (0.0515) was measured at **10,000 steps with Adam lr=0.01**;
- the noise cost (0.0039) was measured at **1,000 steps with SGD lr=0.5,
  momentum 0.9** — a configuration that P2's own Finding C4 identified as
  *underfit and therefore nearly noise-insensitive*.

Using an underfit configuration's noise cost as "the" noise cost understated it
by an order of magnitude. Measured consistently, at 1,000 steps with Adam
lr=0.01:

| C | metric | clipping bias | noise @ eps_t=1.0 | ratio noise:bias |
|---|---|---|---|---|
| 1.0 | macro-F1 | 0.0598 | 0.0538 | **0.90** |
| 1.0 | accuracy | 0.0667 | 0.0399 | 0.60 |
| 8.0 | macro-F1 | 0.0411 | 0.0409 | **0.99** |
| 8.0 | accuracy | 0.0445 | 0.0403 | 0.91 |

**Clipping bias and Gaussian noise cost approximately the same** at eps_t=1.0 —
roughly 1:1, not 13:1. At the tuned C=8 the two terms are equal to three decimal
places, which is what an interior optimum of a bias–variance trade-off should
look like.

The correct version of the finding is therefore *stronger and more defensible*
than the withdrawn one: **the clipping norm is a first-order hyperparameter for
DP-FL utility, on par with the noise itself, and it has an interior optimum that
moves with the privacy budget.** It does not require claiming that noise is
negligible — which was never true.

**Consequence for the adaptive story.** P2's 13:1 reading implied that
optimising *when* to spend epsilon was optimising a negligible term. With noise
costing ~0.04–0.17 macro-F1 depending on budget, that concern is removed: noise
is a first-order term at every budget studied, and it is the dominant term at
eps_t <= 0.5 (ratios 1.35–3.96 at C=1–8). The allocation question in P4 is
targeting a real effect.

### 3.4 Crossover, and the rare-class payoff

Smallest tested C at which noise cost exceeds clipping-bias cost:
eps_t=0.1 at or below C=0.5; eps_t=0.5 at or below C=1.0; eps_t=1.0 only at
C=16. So the bias-dominated regime is narrow and confined to loose budgets —
another reason the withdrawn 13:1 claim was misleading.

Raising C helps the rare classes most, as §1 predicted:

| | MITM F1 | Reconnaissance F1 | dead classes |
|---|---|---|---|
| eps_t=0.1, C=1 | 0.1171 | 0.5405 | 0.7 |
| eps_t=0.1, C=4 | **0.2381** | 0.5410 | 0.3 |
| eps_t=1.0, C=1 | 0.4661 | 0.6029 | 0 |
| eps_t=1.0, C=8 | 0.4790 | 0.6175 | 0 |
| NoDP, C=1 | 0.4969 | 0.6949 | 0 |
| NoDP, C=16 | 0.5182 | 0.7402 | 0 |
| NoDP, unclipped | 0.5182 | 0.7646 | 0 |

**MITM F1 doubles at the tightest budget** when C is tuned, and the number of
fully dead classes falls. MITM saturates at 0.5182 for C >= 16 — matching the
centralized RF's 0.5212 ceiling, so MITM is at its irreducible level whenever
clipping is not binding.

---

## 4. Item B — the centralized ceiling, re-tuned

### The premise of the criticism was half right

The objection was that P1's centralized MLP used Adam lr=1e-3 while P2 proved
lr=0.01 is better, making the comparison unfair. Measured centrally, lr=0.01 is
**much worse**:

| centralized config | steps | accuracy | macro-F1 | tail range |
|---|---|---|---|---|
| Adam lr=0.03, 80 ep | 39,520 | 0.5015 +/- 0.0224 | 0.2795 +/- 0.0536 | 0.0164 |
| Adam lr=0.01, 80 ep | 39,520 | 0.8255 +/- 0.0064 | 0.7576 +/- 0.0094 | 0.0080 |
| Adam lr=0.003, 80 ep | 39,520 | 0.8565 +/- 0.0026 | 0.7839 +/- 0.0023 | 0.0036 |
| Adam lr=0.001, 80 ep | 39,520 | 0.8599 +/- 0.0024 | 0.7868 +/- 0.0021 | 0.0029 |
| Adam lr=3e-4, 80 ep | 39,520 | 0.8615 +/- 0.0010 | 0.7874 +/- 0.0013 | 0.0003 |
| Adam lr=1e-4, 160 ep | 79,040 | 0.8615 +/- 0.0002 | 0.7875 +/- 0.0001 | 0.0012 |
| Adam lr=3e-4, 160 ep | 79,040 | 0.8637 +/- 0.0007 | 0.7891 +/- 0.0010 | 0.0016 |
| Adam lr=1e-4, 320 ep | 158,080 | 0.8647 +/- 0.0003 | 0.7908 +/- 0.0014 | 0.0014 |
| **Adam lr=3e-4, 320 ep** | **158,080** | **0.8655 +/- 0.0013** | **0.7902 +/- 0.0003** | 0.0024 |
| Adam lr=3e-4, b=640, 80 ep | 15,840 | 0.8602 +/- 0.0002 | 0.7871 +/- 0.0019 | 0.0027 |
| RF, 100 trees | – | 0.9347 +/- 0.0002 | 0.8558 +/- 0.0002 | – |

**So the optimal learning rate differs between centralized (3e-4) and federated
(0.01) training by a factor of ~33.** That is itself a reportable finding, and it
means P1's lr=1e-3 choice was nearly centrally optimal, not badly under-tuned.
What *was* under-tuned was the **step budget**: 80 epochs -> 320 epochs moved
accuracy from 0.8615 to 0.8655.

Boundary closure: lr=3e-4 is interior (lr=1e-4 at matched and doubled budget is
worse; lr=1e-3 is worse). Convergence: accuracy varies by 0.0024 over the final
20% of 320 epochs. Batch 640 (matching the federated mean expected batch of 631)
gives 0.8602, so the comparison is not confounded by batch size.

### Restated federation cost

| | accuracy | macro-F1 |
|---|---|---|
| Centralized MLP ceiling (tuned, converged, grid closed) | 0.8655 +/- 0.0013 | 0.7902 +/- 0.0003 |
| Federated NoDP, unclipped, 10,000 steps | 0.8617 +/- 0.0013 | 0.7918 +/- 0.0010 |
| **federated − centralized** | **−0.0038** | **+0.0016** |

**Federation costs 0.38 accuracy points and nothing in macro-F1.** P2's stronger
phrasing ("federation costs nothing measurable") is revised to this. The
accuracy difference is small but larger than the seed spread, so it is real; the
macro-F1 difference favours federated and is inside noise.

**A caveat P2 did not state.** This parity is not free in compute. The
centralized ceiling used 158,080 steps at batch 256 = 40.4M example-gradients;
the federated run used 10 clients x 10,000 steps at mean expected batch 631 =
63.1M, about **1.6x more**. Federation matches centralized *final utility* when
given more total gradient work, which is the honest statement.

---

## 5. Configuration declared for P3–P8 (revised)

Item A materially changed the numbers, so **P3's attribution ladder is rebuilt
at the retuned configuration**, as the directive requires.

- **Clip norm C = 8.0** for all DP work, replacing C=1.0. It is the interior
  optimum at eps_t=0.5 and eps_t=1.0 and is statistically indistinguishable from
  the optimum at eps_t=0.1 (0.5689 vs 0.5724, difference 0.0035 against a seed
  spread of 0.051). **Disclosure: C=8 is selected on DP performance, not NoDP
  performance.** This is deliberate — the study is about DP — and the NoDP-optimal
  C=16 is reported alongside it everywhere rather than hidden.
- **Optimizer: Adam lr=0.01, momentum 0** (unchanged from P2); SGD lr=0.5
  m=0.9 retained as the secondary arm.
- **Budget: 20 local steps/round x 50 rounds primary, with steps-per-round as a
  swept axis in P4** (item C2).
- **NoDP baseline = the same algorithm at C=8 with sigma=0**: accuracy 0.7940,
  macro-F1 0.7320. This replaces both v2's 0.7355/0.6719 and P2's 0.7718/0.7134.

Reference ladder to be cited in every subsequent table:

| reference | accuracy | macro-F1 |
|---|---|---|
| Centralized RF, 100 trees | 0.9347 | 0.8558 |
| Centralized MLP ceiling | 0.8655 | 0.7902 |
| Federated NoDP, unclipped, 10k steps | 0.8617 | 0.7918 |
| Federated NoDP, unclipped, 1k steps | 0.8385 | 0.7731 |
| Federated NoDP, C=16, 1k steps (NoDP-optimal C) | 0.8204 | 0.7581 |
| **Federated NoDP, C=8, 1k steps (canonical baseline)** | **0.7940** | **0.7320** |
| Federated NoDP, C=1, 1k steps (old setting) | 0.7718 | 0.7134 |
| ~~v2 federated NoDP~~ | ~~0.7355~~ | ~~0.6719~~ |

### Revised attribution ladder

Assembled and arithmetically verified by `p2_5_ladder.py` (asserts it
telescopes exactly in both metrics):

| stage | accuracy | d(acc) | macro-F1 | d(mF1) | attributable to |
|---|---|---|---|---|---|
| Centralized RF, 100 trees | 0.9347 | — | 0.8558 | — | ceiling |
| Centralized MLP, tuned + converged | 0.8655 | **−0.0692** | 0.7902 | **−0.0656** | model class (RF -> MLP) |
| Federated NoDP, unclipped, 10k steps | 0.8617 | **−0.0038** | 0.7918 | **+0.0016** | federation itself |
| Federated NoDP, unclipped, 1k steps | 0.8385 | **−0.0232** | 0.7731 | **−0.0187** | training budget |
| Federated NoDP, C=8, 1k steps | 0.7940 | **−0.0445** | 0.7320 | **−0.0411** | clipping bias at the tuned C |
| Federated DP, C=8, eps_t=1.0, 1k steps | 0.7536 | **−0.0403** | 0.6911 | **−0.0409** | Gaussian noise |

The largest single loss is the **model class** (RF beats the MLP by 0.069
accuracy). After that, clipping bias and noise are **equal partners** at ~0.041
macro-F1 each, the step budget costs 0.019–0.023, and federation itself costs
0.004 or less. Leaving C at 1.0 would add a further 0.019–0.032 macro-F1 of
avoidable loss on top of the clipping row.

---

## 6. Item C — corrected reasoning

**C1 done.** The P2 report's step-budget justification has been rewritten to
keep only the technical privacy-regime argument (cumulative eps 5.97 vs 12.53 at
the same eps_t, plus run cost). The sentence claiming a larger budget "saturates
the curve, which would pre-empt P4's whole hypothesis" is removed, and a visible
`> **Correction (P2.5, item C).**` block records that the change was made and
why, rather than deleting the history. Selecting an experimental condition to
keep a hypothesis testable is selecting conditions to protect a desired result;
if properly budgeted training saturates the curve, that is the finding.

**C2 recorded in the P2 report and carried into the P4 plan.** P4 runs the
multi-budget allocation study at **two step budgets** (20x50 = 1,000 steps and
100x100 = 10,000 steps) so the interaction between training budget and the value
of allocation is measured rather than assumed. Concretely, P4 will report
allocation effect size at each budget and state plainly if the effect vanishes at
the larger one.

---

## 7. Carried forward to the paper

Confirmed from P2 (unchanged):

- **M1** — a NaN-based divergence detector does not catch functional
  destruction: SGD lr=2.0 at eps_t=0.1 finished all rounds with finite update
  norms at macro-F1 0.1646 with three of five classes at exactly F1=0. Report
  per-class F1, never macro averages alone.
- **M2** — tuning at NoDP and transferring to a tight budget cost 0.52 macro-F1
  in the sharpest case. Optimizer *and* hyperparameter selection must be done at
  the target privacy level. The optimizer ranking inverts across the spectrum.

Added by P2.5:

- **M3** — the clipping norm C is a first-order hyperparameter, comparable in
  effect to the noise itself, with an interior optimum that **shrinks as the
  privacy budget tightens** (16 -> 8 -> 4). Tuning it is worth +0.03 macro-F1
  under DP and roughly doubles rare-class F1 at tight budgets.
- **M4** — **neither common heuristic for siting C works here.** The mean
  per-example norm (7.2) overshoots and the median (0.077) undershoots the
  measured optimum (8) by two orders of magnitude in opposite directions. C must
  be swept, not derived from a summary statistic of the gradient distribution.
- **M5** — the optimal learning rate differs by ~33x between centralized (3e-4)
  and federated (1e-2) training of the same architecture on the same data.
  Centralized hyperparameters are not a starting point for federated ones.
- **M6** — clipping at too small a C creates a **self-reinforcing** badly-fit
  subpopulation: the bulk median falls to 0.077 while the tail mean rises to
  7.2, because clipped examples never get fixed and so stay clipped. No such
  split occurs unclipped.

---

## 8. Limitations

- **The selection was scored on the test split, and the search itself is not
  privacy-accounted. This is the most serious methodological gap in P1, P2 and
  P2.5, and I am flagging it rather than waiting to be asked.** Every
  configuration choice made so far (optimizer, learning rate, budget, C) was
  ranked by macro-F1 on the same held-out set used to report results. Two
  distinct problems follow. (i) *Optimistic selection*: with 3 seeds and
  differences as small as 0.003, some of the reported optima are partly fitted
  to the test split. The large effects (C=1 -> C=8, the lr=2.0 collapse, the
  MITM doubling) are far too big to be explained this way, but the C=4 vs C=8
  choice at eps_t=0.1 plausibly is. (ii) *Unaccounted privacy cost*: our
  reported epsilon covers one training run, while the search consumed many.
  Papernot and Steinke (ICLR 2022) show that setting hyperparameters from
  training runs leaks privacy and give an RDP analysis of the search. **P3 must
  carve a validation shard out of the training pool, re-rank the declared
  configuration on it, and report the search cost separately.** If the
  validation-selected C differs from 8, the C=8 declaration in §5 is revised.
- **3 seeds.** Adequate for the effects claimed (the C=1 -> C=8 gain of 0.031
  macro-F1 at eps_t=1.0 has seed spreads of 0.009–0.012; the MITM doubling is
  large). Not adequate for the C=4 vs C=8 distinction at eps_t=0.1, where the
  seed spread is 0.051 — that is why C=8 is declared on the eps_t>=0.5 evidence
  and the eps_t=0.1 difference is called indistinguishable rather than resolved.
- **C swept only at Adam lr=0.01 and the 1,000-step budget.** A C x lr or
  C x budget interaction is untested; the declared C=8 is conditional on the
  canonical configuration.
- **Federation parity is measured at one partition** (Dirichlet alpha=0.5, seed
  42) and one client count (10). Partition sensitivity is untested; a
  more extreme alpha would plausibly reintroduce a federation cost.
- **The unclipped runs carry no privacy guarantee** and appear only as reference
  points and in the bias term of the decomposition.
- **The centralized/federated comparison is not compute-matched** (40.4M vs
  63.1M example-gradients); it is a converged-vs-converged utility comparison,
  and §4 says so.

---

## 9. Cost

| item | configs | runs | wall-clock |
|---|---|---|---|
| A1 gradient-norm capture | 3 | 9 | 0.22 h |
| A2/A3/A4 clipping sweep (25 cells + 2 references) | 27 | 81 | 2.18 h |
| B centralized re-tune + closure | 11 | 33 | 2.29 h |
| **total** | **41** | **123** | **4.69 h** |

## 10. What P3 must now do differently

Two changes to P3's scope follow from this phase and are recorded here so they
are not lost:

1. **Rebuild the attribution ladder at C=8, not C=1**, with 5 seeds. Item A
   changed the DP numbers by +0.03 macro-F1, so the existing ladder is measured
   at a superseded configuration.
2. **Introduce a validation shard and re-rank on it** (see §8). Carve it from
   the training pool, not the test set, keep the partition seed fixed, and
   report the hyperparameter-search cost separately from the training epsilon.
   State plainly whether the validation-selected configuration matches the
   test-selected one; if it does not, C=8 and the optimizer choice are revised
   before the ladder is built.

Also carried into P4 (from item C2): the allocation study runs at **two step
budgets** (20x50 and 100x100) so the interaction between training budget and the
value of allocation is measured, and the report must state plainly if the
allocation effect vanishes at the larger budget.

**Stopping here as directed. P3 not started.**
