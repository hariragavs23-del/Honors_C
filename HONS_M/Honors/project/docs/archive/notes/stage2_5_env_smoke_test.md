# Stage 2.5 report: corrected DQN environment + smoke test

**Purpose.** Verify that the rewritten `reinforcement/dpsgd_rl_env.py` matches
paper Eqs. 3-5 mechanically, before it is trusted with a full 5-seed x
200-episode DQN training run. This is the check that Phase 7 said should
happen prospectively rather than reactively.

**Method.** Ran 2 episodes of the corrected env with a uniform random policy
over the paper's 5-action set, full 50 rounds each, real Dirichlet(alpha=0.5,
partition_seed=42) partition over the full 126,237-row training pool, real
31,563-row held-out test set. Smoke used `n_epochs_per_round=1` (Stage 3b
production run targets 5 to match Stage 2) so the smoke wallclock is not a
utility measurement, only a machinery measurement.

Artifacts:
- `results/tables/stage2_5_env_smoke.log` (verbatim stdout, 29.6 KB)
- `results/tables/stage2_5_env_smoke.json` (per-round diagnostic dump, 176 KB)
- `reinforcement/dpsgd_rl_env.py` (the corrected env; sole DQN env file in the
  repo - `reinforcement/dpsgd_rl_env_nonstationary.py` and its orphan driver
  `phase2_nonstationary_experiments.py` were removed at the start of Stage 2.5
  to guarantee no second DQN env file exists)

## What was fixed relative to the paper-mismatched predecessor

Direct correspondence to the five divergences Phase 7 catalogued:

| Paper spec | Old env value | New env value |
|---|---|---|
| State = `(acc_t, rho_t, tau_t, kappa_t, phi_t)` (Eq. 3) | `[prev_macro_f1, privacy_fraction, prev_ddos_f1, f1_improvement, progress]` | `[acc_t, rho_t, tau_t, kappa_t, phi_t]` computed from real data per round (definitions below) |
| Action set `{0.1, 0.5, 1.0, 2.0, 5.0}` (Eq. 4) | `[0.5, 1.0, 2.0, 5.0, 10.0]` (no 0.1; extra 10.0) | `(0.1, 0.5, 1.0, 2.0, 5.0)` (module-level constant, Discrete(5)) |
| Reward Eq. 5 | `f1_delta * 10 + macro_f1 * 2 + ddos_bonus - privacy_cost` | `200*acc - 0.1*(eps/5) + 150*tau + 50*I[acc>=0.95] - 100*I[rho<0.1]` (verified formula-verbatim per round; see C6 below) |
| `Tmax = 50` rounds/episode | `n_rounds = 15` | `n_rounds = 50` (env default) |
| Fresh model each episode (Algorithm 1 line 3) | Model persisted across episodes (`if not hasattr(...) or ... is None`) | `reset()` builds a fresh `IIoTClassifier` and deep-copies its `state_dict()` every call; verified in C2 below |

State component definitions (all documented in the env docstring for one-sentence paper inclusion):

- `acc_t` : `evaluate_model()` on the fixed 31,563-row test set (same code path as Stage 2). No formula.
- `rho_t` : `max(0, 1 - accountant.get_epsilon() / max_total_epsilon)` where the accountant is a `RenyiPrivacyAccountant` fed one step per gradient step per client per round at real sigma and real Poisson-subsampling rate `q = batch_size / len(client)`. No `epsilon_used * 0.1` linear placeholder.
- `tau_t` : real attack-vs-benign fraction on a per-round probe of `probe_batch_size = 1280` rows drawn (without replacement, seeded by round index) from the union of all client training data. `attack = every class except Normal` (encoder index 3, resolved via `data.class_utils.load_class_names`). No random walk.
- `kappa_t` : `1 - exp(- mean_c KL(p_c || q_pool))` where `p_c` is the empirical class distribution on a per-round `probe_per_client = 128`-row sample of client `c`, and `q_pool` is the class distribution of the full training pool. KL is smoothed with epsilon=1e-6. This squash keeps kappa_t in `[0, 1)` and is monotone in KL. No decay formula.
- `phi_t` : `min(1.0, round_idx / n_rounds)` after the round completes. Paper-verbatim.

## Smoke assertions

All nine machine-checked assertions passed for every one of the 100 (2 x 50)
observed rounds. Details below use per-round diagnostics from
`stage2_5_env_smoke.json`.

### C1 - Action space
Module-level constant: `EPSILON_ACTIONS = (0.1, 0.5, 1.0, 2.0, 5.0)`. `env.action_space = Discrete(5)`. Assertions `len == 5` and `list == [0.1, 0.5, 1.0, 2.0, 5.0]` both pass.

### C2 - reset() produces fresh model each episode
```
initial_weights_l2 by episode : [12.397519, 12.402386]
initial_accuracy   by episode : [0.007731,  0.216139]
```
The two initial-weights L2 norms differ (delta = 0.0049); the two initial
accuracies of untrained models differ substantially, matching two different
random inits. This is the direct fix for the model-persistence bug that
turned "200 independent episodes" into "one continuous training run" in the
old env.

### C3 - tau_t varies and matches probe class counts
Episode 1: `tau_t` in `[0.8187, 0.8680]`, `mean=0.8450, std=0.0093` over 50 rounds.
Episode 2: `tau_t` in `[0.8234, 0.8711]`, `mean=0.8464, std=0.0111` over 50 rounds.
Recomputation from probe class counts (attack = 1 - Normal_count / probe_size)
matched env-reported `tau_t` to floating-point precision on every one of the
100 rounds. Sample from episode 1 round 1:
```
probe = {'DDoS': 412, 'MITM': 11, 'Malware': 403, 'Normal': 195, 'Reconnaissance': 259}
probe_size = 1280,  Normal_count = 195,  1 - 195/1280 = 0.847656
env tau_t = 0.847656  -> match
```

### C4 - kappa_t varies and stays in [0, 1)
Episode 1: `kappa_t` in `[0.2755, 0.3376]`, `mean=0.3134, std=0.0128`.
Episode 2: `kappa_t` in `[0.2843, 0.3441]`, `mean=0.3100, std=0.0129`.
Per-client KL divergences (before squash) recorded to
`stage2_5_env_smoke.json.episodes[*].per_round[*].kappa_per_client_kl` for
audit. Value range is well within `[0, 1)` as the `1 - exp(-KL)` squash
guarantees.

### C5 - rho_t decreases monotonically and is coherent with the RDP accountant
Episode 1: `rho_t` started at 0.9815 (round 1, after the first eps=0.1
action), ended at 0.0980 (round 50); RDP composed epsilon rose from 0.185 to
9.020 (near the 10.0 episode budget). Assertion `rho_t == max(0, 1 - RDP_epsilon /
max_total_epsilon)` passed to floating-point precision on all 100 rounds.
The rho monotonicity assertion `rho_{t} <= rho_{t-1}` passed on all 100
rounds. Episode 2: `rho_t` fell from 0.9109 to 0.1528 (didn't cross the 0.1
budget threshold).

### C6 - Reward matches Eq. 5 formula, term by term
For every one of the 100 rounds, the reward returned by `env.step(action)`
was compared against
```
expected = 200 * acc + (-0.1 * eps / 5) + 150 * tau + (50 if acc >= 0.95 else 0) + (-100 if rho < 0.1 else 0)
```
recomputed from `acc`, `tau`, `rho`, `epsilon_this_round` values that the
env also reported. All 100 comparisons matched to floating-point precision
(`rel_tol=1e-9, abs_tol=1e-9`). Per-round `info["reward_terms"]` breaks the
reward into its five named components for downstream audit.

Terms observed in the smoke:
- `200*acc_t`  : 1.5 (round 1, acc=0.008) up to 106.7 (episode 2 late rounds, acc~=0.53)
- `-0.1*(eps_t/5)` : -0.002 (eps=0.1) to -0.100 (eps=5.0), always tiny
- `+150*tau_t` : ~127 across all rounds (attack fraction is very stable in Edge-IIoTset)
- `+50*I[acc>=0.95]` : never fired in the smoke (top acc reached was 0.534)
- `-100*I[rho<0.1]` : fired ONCE, in episode 1 round 50 when `rho` fell to 0.098. Real depletion, not a hard-coded firing rule.

### C7 - Accuracy is not pinned to a suspicious flat value
Episode 1: 18/50 distinct accuracy values; min=0.0077, max=0.3145, monotonic
early climb (real training). Episode 2: 50/50 distinct values; min=0.2515,
max=0.5338. No round returned 0.99 or any capped value.

### C8 - Encoder-derived class names everywhere
For all 100 rounds, `per_class_f1.keys() == ['DDoS', 'MITM', 'Malware', 'Normal', 'Reconnaissance']` (encoder order), and probe-count dicts use the same keys. No hardcoded `['Normal', 'DDoS', ...]` mislabeling can occur because
`class_names` is loaded once from `data.class_utils.load_class_names()`.

### C9 - No NaN/Inf
`math.isfinite()` check on every one of `acc`, `tau`, `kappa`, `rho`, `phi`,
`reward` for all 100 rounds. Passed uniformly.

## What the smoke does NOT prove

- That the DQN agent, when actually trained on this env, converges to a
  useful policy. That is Stage 3b's job.
- That utility numbers reported for episode 1/2 are competitive with the
  Static baselines. They are not, and are not intended to be: `n_epochs=1`
  with a random policy on 50 rounds of very-noisy DP-SGD gives 0.31 and
  0.52 final accuracies, which are lower than the Static-1.0 numbers Stage
  3a is currently producing. That's expected. The smoke is a mechanics
  check.

## Stage 3b wall-clock projection

Smoke ran while Stage 3a was executing on the same machine, so CPU was
shared. Per-episode wallclock measurements:

```
episode 1 : 529.8 s  (with Stage 3a competing for CPU)
episode 2 : 352.8 s  (Stage 3a still running)
mean      : 441.3 s
```

Extrapolating to `n_epochs_per_round = 5` (5x the per-round work of the
smoke's `n_epochs=1`), and assuming no other work on the machine:

```
Assumption A: 5x n_epochs, Stage 3a NOT competing (solo run)
  per-episode wallclock ~ 441 * 5 * 0.5 = ~1100 s = ~18 min
    (the *0.5 corrects for the roughly 2x slowdown observed in the
     smoke due to CPU contention with Stage 3a; Stage 2's solo run
     measured ~1131s for 50 rounds at n_epochs=5, i.e. ~22.6s/round,
     matching this extrapolation)

  per-seed at Emax=200 episodes    : ~61 h  = ~2.5 days
  5-seed matrix at Emax=200        : ~305 h = ~12.7 days

Assumption B: 5x n_epochs, CPU still shared (upper bound the smoke saw)
  per-episode wallclock ~ 441 * 5 = 2207 s = ~37 min
  per-seed at Emax=200 episodes    : ~122 h = ~5.1 days
  5-seed matrix at Emax=200        : ~613 h = ~25.5 days
```

Verdict: at the paper's exact settings (`Emax=200`, `n_epochs=5`), Stage 3b
is impractical on this hardware without changing scope. Options if scope
change is authorised (all preserve real DP-SGD FedAvg with real RDP
accounting; nothing about correctness changes):

```
option        Emax  n_epochs/round   per-seed (solo)   5-seed (solo)
------------  ----  --------------   ---------------   -------------
paper spec    200   5                ~2.5 days         ~12.7 days       (impractical)
              100   5                ~1.3 days          ~6.4 days
               50   5                ~15 h              ~76 h           (~3 days)
              200   1                ~12 h              ~61 h           (~2.5 days)
              100   1                ~6 h               ~31 h
               50   1                ~3 h               ~15 h           (feasible overnight)
               30   1                ~1.8 h             ~9 h            (feasible over lunch)
```

None of these dishonor the paper's core claim (that DQN-adaptive DP-SGD
learns to trade privacy for utility using real threat/heterogeneity/budget
signals) provided the divergence from `Emax=200, n_epochs=5` is disclosed
as a compute-budget note in the paper.

**I am NOT proceeding with any of these Stage 3b options.** Which one, if
any, to authorise is a scope decision that belongs to the user.

## Stopping conditions honoured

- Corrected DQN env is written and the old file was overwritten in place;
  the second DQN env file (`dpsgd_rl_env_nonstationary.py`) and its orphan
  driver were deleted. There is exactly one DQN env file in the repo.
- Smoke test ran without exceptions or NaNs; all nine machine-checked
  assertions passed on all 100 observed rounds.
- No DQN training has started. `reinforcement/train_dpsgd_dqn.py` was NOT
  modified or run (it references the corrected env by name and would work,
  but that is a Stage 3b decision).
- Stage 3a continues running in the background as authorised; its
  correctness has not been affected by anything Stage 2.5 did.
- No file under `results/tables/*.csv` or `results/tables/*.json` from
  Stage 2 or from the pre-rebuild pipeline was modified.

## Waiting on user

Two decisions from you before any DQN training can start:

1. **Do you accept the corrected env as paper-canonical?** If yes, this
   env is the single source of truth for the DQN-Adaptive row of Table III
   going forward. If you want any state component redefined (in particular
   `tau_t` and `kappa_t` where the paper does not fully specify), tell me
   which redefinition and I will re-run this smoke on the change before
   proceeding.
2. **What Stage 3b compute budget do you authorise?** Pick a row from the
   options table above (or specify a different combination). I will NOT
   silently reduce from `Emax=200, n_epochs=5` - the smoke report is the
   right place to make this decision explicitly.

Stage 3a continues to bank NoDP/Static rows in the background. I will
report Stage 3a completion separately whenever it finishes, per the
"report whichever finishes first" instruction.
