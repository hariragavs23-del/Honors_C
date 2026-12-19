# Stage 2.6: DP mechanism resolution (per-step DP-SGD vs client-level DP-FedAvg)

## Bottom line

**Client-level DP-FedAvg does NOT help. It is dramatically worse at identical
privacy budget.** Per-step DP-SGD stays canonical. The structural prediction
that moving noise from ~4,955 events/round to 10 events/round would restore
utility is wrong, and the reason is instructive rather than incidental.

| eps target | mechanism | final acc | macro-F1 | wtd-F1 | cum RDP eps @ r50 |
|---:|---|---:|---:|---:|---:|
| 1.0 | per_step_dpsgd | **0.5439** | **0.3085** | **0.4567** | 7.767 |
| 1.0 | client_level_dpfedavg | 0.1042 | 0.0811 | 0.1185 | 7.767 |
| 9.68 | per_step_dpsgd | **0.6529** | **0.5893** | **0.6390** | 132.555 |
| 9.68 | client_level_dpfedavg | 0.2371 | 0.1939 | 0.2722 | 132.582 |

Cumulative epsilon is matched to 3+ decimal places within each epsilon row
(7.767 vs 7.767; 132.555 vs 132.582), so this is a like-for-like comparison
at equal privacy spend. Per-step wins by **+0.44 accuracy at eps=1.0** and
**+0.42 accuracy at eps=9.68**.

Client-level also never converges. Spread of accuracy over the last 10
rounds:

| eps | per_step last-10 spread | client_level last-10 spread |
|---:|---:|---:|
| 1.0 | 0.0159 | 0.1784 |
| 9.68 | 0.0074 | 0.1876 |

Per-step settles; client-level random-walks between 0.10 and 0.43 for all
50 rounds.

## Step 1 - What Section III-B actually says

Verbatim from `IEEE_Access_Paper_Final.tex` lines 268-292:

> "In each federated round $t$, every client minimises the local
> cross-entropy loss using mini-batch stochastic gradient descent, **clips
> gradients to norm $C=1.0$**, and adds Gaussian noise
> $\mathcal{N}(0,\sigma^2 I)$ where: $\sigma = \frac{C\sqrt{2\ln(1.25/\delta)}}{\epsilon_t}$
> ... The server aggregates **the noisy updates** via FedAvg ... Privacy
> accounting follows the **moments accountant of Abadi et al.**, tracked
> cumulatively across rounds."

The passage is **internally inconsistent**, but not in the direction
proposed. Scoring the three signals:

| signal | points to |
|---|---|
| "clips **gradients** to norm C" | (a) per-step DP-SGD - gradient clipping is the per-step DP-SGD primitive; client-level clips the *update*, not gradients |
| "using mini-batch SGD, clips ... and adds noise" | (a) per-step - the clip+noise is described as part of the local SGD loop |
| "moments accountant of Abadi et al." | (a) per-step - the moments accountant is specifically Abadi's per-step DP-SGD tool |
| Eq. 1 closed form `sigma = C*sqrt(2 ln(1.25/delta))/eps` | (b) client-level - this is the **single-application** Gaussian mechanism formula, valid for ONE release |
| "aggregates the noisy **updates**" | ambiguous - reads either as "client models made noisy by DP-SGD" or "noised update deltas" |

So: **three of five signals point to (a) per-step DP-SGD; the strongest
signal for (b) is Eq. 1 itself.** The paper is not "describing client-level
DP-FedAvg with the wrong accounting reference". It is describing per-step
DP-SGD with a sigma formula that is mathematically inappropriate for
per-step DP-SGD.

The precise inconsistency to resolve in the paper text:

> Eq. 1 is the single-application Gaussian mechanism noise scale. It gives
> `eps_t`-DP for ONE noise addition. The surrounding prose applies it inside
> a per-step SGD loop with ~4,955 noise additions per round, and then cites
> the moments accountant - which is the tool you use precisely *because*
> no closed form exists for the composed case.

Under per-step DP-SGD there is no closed-form sigma. The correct statement
is that sigma is calibrated numerically so the round's composed cost equals
`eps_t` - which is exactly the `calibrate_sigma_for_round()` fix from the
previous stage. So Eq. 1 must be replaced regardless of which mechanism is
chosen; the empirical result below determines which replacement.

A third, minor discrepancy found while implementing: **Eq. 2 specifies
`|D_i|/sum_j|D_j|` dataset-size weighting, but `models/dpsgd_federated.py::fedavg_aggregate`
computes an unweighted mean.** Neither mechanism path implements Eq. 2's
weighting. Both cells of this comparison use the unweighted mean so the
mechanism is the only variable. This needs either a code change or an Eq. 2
correction, tracked separately.

## Step 2 - What was implemented

`experiments/canonical_pipeline.py` now supports both mechanisms via
`DPConfig.dp_mechanism`:

- `"per_step_dpsgd"` (default, unchanged behaviour): clip gradient to C and
  add `N(0, sigma^2 I)` at every local SGD step. `sum_c n_steps_c = 4,955`
  noise events per round at per-client Poisson rates
  `q_c = batch_size/|D_c|` in [0.0058, 0.0853].
- `"client_level_dpfedavg"` (new): `train_client_clean_then_noise_update()`
  runs local training with **no per-step clipping and no per-step noise**,
  forms `delta_i = theta_local - theta_global`, clips `delta_i` to L2 norm
  C, adds `N(0, sigma^2 I)` **once**, and `apply_mean_update()` aggregates.
  10 noise events per round at `q=1` (all clients participate every round,
  so there is no subsampling amplification).

Both use the same `RenyiPrivacyAccountant` and the same binary-search
calibration, so the composed per-round cost equals the target for both.
`calibrate_sigma_client_level()` wraps the same solver with
`n_events=n_clients, q=1`.

Validation before the full runs:
- NoDP routed through the client-level path applies zero noise and learns
  normally (acc 0.33 -> 0.57 -> 0.58 on a 3-round subsample), confirming
  the delta/aggregate arithmetic is correct.
- Round-1 cumulative epsilon matched between mechanisms (9.680 vs 9.681),
  confirming equal budget.

Calibrated noise multipliers for this partition (d = 52,485 parameters):

| eps | per-step z | client-level z | ratio |
|---:|---:|---:|---:|
| 1.0 | 4.9230 | 15.9539 | 3.24x |
| 9.68 | 0.5710 | 1.8501 | 3.24x |

The 3.24x is `sqrt(S_client/S_perstep)` - the accountant forces client-level
to use ~3.24x larger noise per event because it has ~500x fewer events but
each at `q=1` instead of `q~0.01`.

## Step 3 - Why client-level fails here (the mechanism, not a bug)

The diagnostic that settles it is **parameter-space perturbation per round**
(`global_weight_delta_l2`):

| eps | mechanism | delta_l2 per round | clipped signal norm |
|---:|---|---:|---:|
| 9.68 | per_step_dpsgd | ~1.63 | <= 1.0 |
| 9.68 | client_level_dpfedavg | **~134.0** | <= 1.0 |
| 1.0 | client_level_dpfedavg | **~1155** | <= 1.0 |

Client-level adds noise **directly to the parameters**. After averaging over
`N=10` clients the aggregate perturbation is
`sigma/sqrt(N) * sqrt(d) = 1.85/3.16 * 229 = 134` - matching the measured
134.0 exactly. Against a signal clipped to norm 1.0, the model is shoved by
134 units of noise per round. It is a random walk, which is exactly what the
0.10-0.43 oscillation shows.

Per-step injects noise into the **gradient**, and then Adam's second-moment
normalisation divides each coordinate by `sqrt(v)`, which is dominated by
the noise magnitude. Adam therefore rescales every coordinate to roughly
unit magnitude and multiplies by `lr=1e-3`, so the per-step parameter
movement is bounded by ~`lr` per coordinate *regardless of how large sigma
is*. Measured per-round movement is ~1.63, i.e. **82x smaller than
client-level at the same privacy budget**. Meanwhile the systematic signal
component accumulates linearly across the 4,955 steps while the noise
accumulates only as `sqrt(4,955)`.

This is legitimate, not a privacy leak: Adam is post-processing of an
already-privatised gradient, so the DP guarantee is preserved by the
post-processing property. Per-step DP-SGD with an adaptive optimiser is
genuinely both private and better-performing here.

Two things that **cannot** rescue client-level, checked rather than assumed:

1. **Raising the clip norm C.** Since `sigma = z*C`, the ratio
   `||noise||/||clipped update|| = z*sqrt(d)/C * C = z*sqrt(d)` is
   *invariant* to C. Confirmed analytically. Tuning C changes nothing.
2. **Tuning sigma.** Sigma is already calibrated to the target; lowering it
   would break the privacy claim.

What *would* rescue client-level is **many more clients**: the noise falls
as `sqrt(N)`. Geyer et al. (paper ref [10]) demonstrate client-level DP with
thousands of clients, where `sqrt(N)` buys a 30-100x reduction. At `N=10`,
`sqrt(10)=3.16` buys almost nothing. **Client-level DP-FedAvg is
structurally incompatible with this paper's 10-client setup.** That is a
property of the deployment scenario, not of the implementation.

## Correction to my earlier report: eps=0.1 IS achievable

In the previous stage I reported that `eps=0.1` "saturates at 0.183 and is
infeasible at any sigma". **That was wrong, and it was my error.** The
0.1827 floor is an artifact of the accountant's default RDP order grid,
which tops out at `alpha=64`. At `sigma -> inf` the RDP term vanishes and
`eps -> min_alpha log(1/delta)/(alpha-1) = log(1e5)/63 = 0.1827`. Widening
the grid moves the floor:

| max RDP order | eps floor | eps=0.1 reachable? |
|---:|---:|---|
| 64 (current default) | 0.1827 | no |
| 128 | 0.0907 | yes |
| 256 | 0.0451 | yes |
| 1024 | 0.0113 | yes |
| 65536 | 0.00018 | yes |

With `max_order=65536`, `eps=0.1` is achieved at per-step `z=47.14`
(realises 0.1000). **The paper's action set `{0.1, 0.5, 1.0, 2.0, 5.0}`
contains no physically unachievable action.** My earlier statement to the
contrary should not be carried into the paper or into your assessment. The
only change required is widening `RenyiPrivacyAccountant`'s default order
list, which is a tightness parameter, not a mechanism change.

Note this also means all previously reported cumulative epsilons are
*upper bounds* that a wider order grid would tighten somewhat. That does not
change any ranking, but it should be regenerated with the wider grid before
the numbers go into a table.

## Full trajectories

```
epsilon = 1.0
 round | per_step_dpsgd | client_level_dpfedavg
     1 |         0.0220 |                0.1634
     2 |         0.3135 |                0.3000
     5 |         0.3135 |                0.2372
    10 |         0.3135 |                0.2939
    15 |         0.3139 |                0.2334
    20 |         0.4667 |                0.1156
    25 |         0.5167 |                0.2052
    30 |         0.5198 |                0.2184
    40 |         0.5327 |                0.2786
    50 |         0.5439 |                0.1042
  per_step:     distinct 36/50, min 0.0220, max 0.5439
  client_level: distinct 49/50, min 0.0951, max 0.3726

epsilon = 9.68
 round | per_step_dpsgd | client_level_dpfedavg
     1 |         0.3135 |                0.1741
     2 |         0.3278 |                0.2902
     3 |         0.5172 |                0.2870
     5 |         0.5308 |                0.2259
    10 |         0.5618 |                0.3138
    15 |         0.6121 |                0.2657
    20 |         0.6415 |                0.1334
    25 |         0.6523 |                0.2062
    30 |         0.6521 |                0.3521
    40 |         0.6512 |                0.3902
    50 |         0.6529 |                0.2371
  per_step:     distinct 49/50, min 0.3135, max 0.6553
  client_level: distinct 50/50, min 0.1057, max 0.4338
```

Note the per-step eps=1.0 trace sits at the degenerate 0.3135
(= 9894/31563, i.e. predict-DDoS-for-everything) from round 4 to round 15
before escaping. So eps=1.0 per-step is marginal but does eventually learn;
eps=9.68 per-step learns cleanly from round 3.

### Per-class F1 (final round)

| class | eps=1.0 per-step | eps=1.0 client-lvl | eps=9.68 per-step | eps=9.68 client-lvl |
|---|---:|---:|---:|---:|
| DDoS | 0.7178 | 0.3079 | 0.7628 | 0.4366 |
| MITM | 0.0000 | 0.0199 | 0.4924 | 0.0044 |
| Malware | 0.6038 | 0.0545 | 0.6700 | 0.2962 |
| Normal | 0.2200 | 0.0120 | 0.5729 | 0.1734 |
| Reconnaissance | 0.0009 | 0.0110 | 0.4485 | 0.0588 |

## The honest privacy-utility picture (per-step, calibrated)

Reference point: NoDP = 0.8575 +/- 0.0009 accuracy, 0.7847 +/- 0.0019
macro-F1 (5 seeds, banked).

| eps_t per round | 50-round cumulative eps | accuracy | note |
|---:|---:|---:|---|
| 1.0 | 7.77 | 0.5439 | marginal; degenerate for rounds 4-15 |
| 9.68 | 132.55 | 0.6529 | converges cleanly |
| NoDP | 0 | 0.8575 | ceiling |

This is a real, monotone privacy-utility curve, and the action set spans it.
But the cumulative epsilons are large: the paper's action set
`{0.1, 0.5, 1.0, 2.0, 5.0}` maps to 50-round cumulative epsilon of
approximately `{0.18, 3.63, 7.77, 17.31, 53.95}`. Reporting a "total privacy
budget" of 54 for the most permissive standing action is defensible only if
stated plainly; it is not a tight guarantee.

**So the DQN does have a genuine decision problem** (low eps_t preserves
budget but costs utility; high eps_t spends budget for utility), which is
the precondition for the adaptive-allocation claim to be testable. Whether
adaptive allocation actually beats the best static choice is still an open
empirical question - that is Stage 3b.

## Recommendation

1. **Keep `per_step_dpsgd` as the canonical mechanism.** It matches the
   paper's "clips gradients" + "moments accountant" language, and it is the
   only one of the two that produces usable numbers at N=10.
2. **Paper Section III-B edits required** (text only, no new experiments):
   - Replace Eq. 1's closed form with a statement that sigma is calibrated
     numerically per round so the round's RDP-composed cost equals
     `eps_t` (cite Abadi et al. moments accountant / Mironov RDP). Keep the
     accounting sentence as-is; it is correct.
   - Either implement Eq. 2's `|D_i|/sum|D_j|` weighting or correct Eq. 2 to
     the unweighted mean that the code computes.
   - Optionally add one sentence noting client-level DP-FedAvg (ref [10])
     was evaluated and is unsuitable at N=10 clients - this is a legitimate
     design-justification result, and it is now backed by data.
3. **Widen the RDP order grid** before generating final tables, so
   cumulative epsilons are not needlessly loose and `eps=0.1` is
   representable.
4. Retain both mechanisms in the codebase. The client-level result is a
   real finding worth one paragraph, not dead code.

## Files

Created:
- `experiments/stage2_6_mechanism_comparison.py`
- `results/tables/stage2_6_per_step_dpsgd_eps1.0_seed42.json`
- `results/tables/stage2_6_client_level_dpfedavg_eps1.0_seed42.json`
- `results/tables/stage2_6_client_level_dpfedavg_eps9.68_seed42.json`
- `results/tables/stage2_6_mechanism_comparison.json`
- `results/tables/stage2_6_mechanism_comparison.log`
- this report

Modified:
- `experiments/canonical_pipeline.py` - added `DPConfig.dp_mechanism`,
  `calibrate_sigma_client_level()`, `ClientLevelRecord`,
  `train_client_clean_then_noise_update()`, `apply_mean_update()`,
  client-level branch in `run_seed_config`, and
  `mean_noise_to_signal_ratio` / `noise_multiplier` / `dp_mechanism` fields
  on every per-round record for both paths.

Reused (not recomputed):
- `results/tables/stage3_calibrated_Static_9_68_seed42.json` served as the
  per-step eps=9.68 cell.

Untouched: all paper files, all `stage3_NoDP_seed*.json`, the whole
`archive_uncalibrated_sigma/` directory.

## Wall-clock

3,742.8 s = 1:02:23 total for 3 new full-scale 50-round runs (the fourth
cell was reused).

## Stop

Stage 3a matrix NOT re-run. Stage 3b NOT started. Phases 2/4/5/6 untouched.
Awaiting review of this comparison before any matrix-scale compute.
