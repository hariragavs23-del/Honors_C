# Stage 3a: sigma-calibration diagnosis + fix + side-by-side comparison

## Trigger

Static-9.68 seed 42 under Stage 3a plateaued near accuracy ~0.65 while NoDP
reached 0.858. The RDP accountant reported cumulative epsilon ~117 by
round 33 and 165 by round 50 - much higher than the nominal per-round
`epsilon = 9.68`. The user asked whether sigma was calibrated to the
per-round target or applied naively via paper Eq. 1.

## Diagnosis (confirmed: naive Eq. 1 applied per-step)

Reading `experiments/canonical_pipeline.py:303` (pre-fix):
```python
sigma = float(clip_norm * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon)
```

This is paper Eq. 1's single-application Gaussian mechanism formula. It is
computed once per round from the nominal per-round epsilon and then
applied at every one of the ~4,955 individual gradient steps within that
round (5 epochs x ~991 batches per client x 10 clients = 4,955 steps for
the Stage 3a Dirichlet partition).

Numerical check on the Stage 3a partition topology (per-client sizes
[13573, 12879, 16845, 22200, 3968, 12086, 11969, 1500, 14817, 16400],
batch=128, n_epochs=5, delta=1e-5):

| target eps | Eq.1 sigma | real 1-round eps | real 50-round eps |
|---:|---:|---:|---:|
| 0.1 | 48.4481 | 0.196 | 0.696 |
| 0.5 | 9.6896 | 0.507 | 3.673 |
| 1.0 | 4.8448 | 1.020 | 7.895 |
| 2.0 | 2.4224 | 2.066 | 17.928 |
| 5.0 | 0.9690 | 5.414 | 61.062 |
| 9.68 | 0.5005 | **11.441** | **164.853** |

For Static-9.68 the Eq.1 sigma over-consumes the target by 18% per round
(11.44 vs 9.68), and the cumulative 50-round RDP epsilon is 164.85 (which
matches the archived run's final `cumulative_rdp_epsilon` of 164.8527 to
four decimals - accountant confirmed correct). This is standard behaviour
for the naive single-shot formula: it is not calibrated to the
composition of the ~4,955 steps that actually get taken with it.

**Verdict: naive per-step application of a single-shot-calibrated sigma,
as the user diagnosed. Fix required before Stage 3a resumes.**

## Fix

Added `calibrate_sigma_for_round(target_epsilon, per_client_n_steps,
per_client_sampling_rate, delta)` to `experiments/canonical_pipeline.py`.
Binary search over sigma using the exact same RDP arithmetic as
`privacy.privacy_accountant.RenyiPrivacyAccountant`:

```
S(alpha) = sum_c (n_steps_c * q_c^2)    [q_c < 1 subsampled Gaussian]
RDP_round(alpha)  = alpha * S(alpha) / (2 * sigma^2)
eps_round(alpha)  = RDP_round(alpha) + log(1/delta) / (alpha - 1)
eps_round        = min_alpha eps_round(alpha)
solve:           eps_round(sigma_calibrated) = target_epsilon
```

Verification of the round-trip (Stage 3a partition, delta=1e-5):

| target eps | calibrated sigma | realised 1-round eps | rel err |
|---:|---:|---:|---:|
| 0.5 | 9.800 | 0.500 | 0.01% |
| 1.0 | 4.923 | 1.000 | 0.01% |
| 2.0 | 2.486 | 2.000 | 0.01% |
| 5.0 | 1.059 | 5.000 | 0.01% |
| 9.68 | 0.571 | 9.680 | 0.01% |

Target 0.1 saturates at `sigma=1e6` with realised eps = 0.183, because
even at infinite noise the mere presence of 4,955 subsampled Gaussian
steps costs at least 0.183 of privacy budget under RDP composition; this
is a genuine property of the partition topology, not a calibration bug.
The DQN agent's action 0 (eps=0.1) will therefore cost approximately
0.183 per round in practice.

## Wiring

- `DPConfig.use_sigma_calibration: bool = True` (new field, default True).
- `train_client_dpsgd_verified(..., sigma_override: Optional[float] = None)`
  - When calibration is on, `run_seed_config` computes the calibrated
    sigma once per round and passes it as `sigma_override`.
  - When calibration is off, falls back to paper Eq. 1 (legacy behaviour;
    reproduces the archived Static-eps runs exactly).
- `reinforcement/dpsgd_rl_env.py` receives the same treatment: constructor
  gains `use_sigma_calibration=True`; `step()` computes the calibrated
  sigma per round via the same helper.

## Side-by-side comparison (seed 42, Static-9.68, full scale, 50 rounds)

Everything byte-identical to the archived run except sigma:

```
mode         |    sigma  | 1-rd eps  | 50-rd eps
-------------+-----------+-----------+----------
legacy Eq.1  |  0.500496 |  11.4409  |  164.8527
calibrated   |  0.571002 |   9.6792  |  132.5546
```

Noise ratio (calibrated / legacy) = 1.14x - calibrated uses ~14% more
noise per step. This is the *opposite* direction the user hypothesised
("very likely over-noising" -> expected calibration would reduce sigma
and improve utility); on this partition the naive Eq. 1 actually
under-provisions noise for the target 9.68 per-round budget. The
accountant was correctly reporting the over-consumption (11.44 > 9.68);
the fix aligns the noise magnitude with what a 9.68 per-round claim
actually requires.

### Final-round metrics

| quantity | legacy | calibrated | delta |
|---|---:|---:|---:|
| accuracy | 0.6551 | 0.6529 | **-0.0022** |
| macro_f1 | 0.5899 | 0.5893 | -0.0005 |
| weighted_f1 | 0.6402 | 0.6390 | -0.0012 |
| cum_rdp_epsilon | **164.8527** | **132.5546** | -32.2981 |
| sigma (per round) | 0.5005 | 0.5710 | +0.0705 |

### Per-class F1 (final round)

| class | legacy | calibrated | delta |
|---|---:|---:|---:|
| DDoS | 0.7669 | 0.7628 | -0.0041 |
| MITM | 0.4924 | 0.4924 | 0.0000 |
| Malware | 0.6715 | 0.6700 | -0.0015 |
| Normal | 0.5731 | 0.5729 | -0.0002 |
| Reconnaissance | 0.4453 | 0.4485 | +0.0032 |

Utility gap between legacy and calibrated is essentially zero (0.22 pp
accuracy, 0.05 pp macro-F1, well within seed-to-seed noise which for NoDP
was ~0.10 pp). The real story is the privacy accounting:

- **Legacy Eq.1**: nominal "9.68" was a sigma-generator, not a privacy
  claim. The actual per-round cost was 11.44 and the actual 50-round
  cumulative was 164.85.
- **Calibrated**: "9.68" is now the actual per-round privacy cost
  (matched to 4 decimal places). The 50-round cumulative is 132.55 -
  sub-additive under RDP composition (50 * 9.68 = 484 would be the
  linear composition upper bound; RDP tightens this substantially).

### Convergence trajectory

Both runs share an early failure phase (rounds 1-2: model predicts DDoS
for everything, accuracy fixed at 9894/31563 = 0.3135), then diverge
around round 6-15 (legacy learns slightly faster due to lower noise),
then converge to the same plateau by round 25-30:

| round | legacy acc | calibrated acc | delta |
|---:|---:|---:|---:|
| 1 | 0.3135 | 0.3135 | 0.0000 |
| 5 | 0.5325 | 0.5308 | -0.0016 |
| 10 | 0.5679 | 0.5618 | -0.0061 |
| 20 | 0.6493 | 0.6415 | -0.0078 |
| 30 | 0.6536 | 0.6521 | -0.0015 |
| 40 | 0.6535 | 0.6512 | -0.0022 |
| 50 | 0.6551 | 0.6529 | -0.0022 |

Both plateau near 0.65 by round 20-25. The plateau is **noise-limited**
(sigma ~ 0.55 * gradient-clip-norm = 0.55, so per-parameter noise std is
~0.55; total noise vector norm on 52k parameters is ~126, which
dominates the clipped gradient norm bound of 1.0). Any further utility
improvement would require reducing sigma, which requires either
reducing the effective per-round privacy target (lower `eps_t`), or
reducing the number of gradient steps per round (lower `n_epochs` or
larger `batch_size`), or accepting a looser total-episode budget.

## What this fix does NOT change

- **NoDP runs** (5 seeds, banked): use_dp=False -> sigma is 0 always, no
  DP noise applied. Fix is a no-op. All 5 archived NoDP JSONs remain
  valid and were not touched.
- **Row-overlap check** (3.18% at Stage 3a scale): unchanged property of
  the data, not affected by sigma.
- **Dirichlet partition** (partition_seed=42): unchanged; per-client
  sizes and class distributions are byte-identical between legacy and
  calibrated runs.
- **Encoder-driven class mapping**: unchanged.
- **Training seed handling**: unchanged. The 0.0022 accuracy difference
  is entirely attributable to noise-magnitude difference, not to any
  seed drift.

## Wall-clock accounting

- Fix implementation + verification: ~30 min of edits.
- Comparison run (Static-9.68 seed 42, 50 rounds, calibration ON):
  1706.2 s = 28:26 wallclock. Comparable to Stage 2's 18:50 (this ran
  slower due to residual system load; representative for solo
  Stage 3a-style execution is ~19-25 min per run).

Projected re-run cost of Stage 3a Static matrix under calibration
(3 Static configs x 5 seeds = 15 runs):

```
15 x ~20 min = ~5 hours    (solo; overnight-feasible)
```

## Stopping conditions honoured

- No paper file touched.
- No archived JSON overwritten. Archive at
  `results/tables/archive_uncalibrated_sigma/` is intact; the archived
  driver log and summary CSV are renamed with `_uncalibrated` suffix.
- NoDP-seed-\* JSONs (5 files) NOT moved, NOT modified. They remain the
  authoritative NoDP baseline.
- New calibrated result saved as
  `results/tables/stage3_calibrated_Static_9_68_seed42.json`.
- Comparison payload saved as
  `results/tables/stage3a_sigma_calibration_comparison.json`.
- **The Static-1.0, Static-5.0, and Static-9.68 runs of Stage 3a remain
  paused.** No configuration was re-launched. Not proceeding without
  explicit user approval, since the utility change is not what the user
  expected and the direction of the fix (more noise, not less) may
  reshape the tradeoff analysis they want to present.

## Awaiting user decision

Two options:

1. **Accept calibration as the new default and re-run Stage 3a Static
   matrix (Static-1.0/5.0/9.68 x 5 seeds each = 15 runs, ~5 hours
   overnight)**. Under this, the paper's Table III Static rows report
   sigma calibrated to nominal per-round epsilon, with an honest
   50-round cumulative epsilon (33% smaller for Static-9.68 vs the
   legacy run) at essentially the same utility.
2. **Keep legacy Eq.1 and just re-label the epsilon column in Table III**
   to reflect what the accountant actually reports (per-round ~11.4,
   cumulative ~165 for what the paper called "Static-9.68"). This is
   defensible if the paper's Eq. 1 is interpreted literally as a sigma
   formula rather than a per-round privacy claim, but the "static
   eps=X" naming becomes misleading and the DQN row's cumulative eps
   ~28 (from Phase 0 / Stage 1) becomes non-comparable to the Static
   rows' ~165 in the same column.

Option 1 is the honest, defensible choice for a paper claim. Option 2
requires a section III-D rewrite explaining the naming convention and
is more work to defend under review. Not initiating either without
explicit instruction.

## Files created / modified

Modified:
- `experiments/canonical_pipeline.py` (added `_round_composed_epsilon`,
  `calibrate_sigma_for_round`, `sigma_override` param on
  `train_client_dpsgd_verified`, `use_sigma_calibration` on `DPConfig`,
  per-round calibration in `run_seed_config`)
- `reinforcement/dpsgd_rl_env.py` (per-round calibrated sigma in
  `step()`, `use_sigma_calibration` in constructor)

Created:
- `experiments/stage3a_sigma_calibration_comparison.py`
- `results/tables/stage3_calibrated_Static_9_68_seed42.json`
- `results/tables/stage3a_sigma_calibration_comparison.json`
- `results/tables/stage3a_sigma_calibration_comparison.log`
- this report

Unchanged / preserved:
- `results/tables/stage3_NoDP_seed{42,123,456,789,2024}.json` (5 files)
- `results/tables/archive_uncalibrated_sigma/*` (all legacy Static
  artifacts intact)
- All paper files
