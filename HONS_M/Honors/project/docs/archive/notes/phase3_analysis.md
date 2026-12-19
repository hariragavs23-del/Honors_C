# Phase 3 Analysis — SOTA Baseline Comparison

## Inputs

- Baseline summary table: `results/tables/method_comparison_table.csv`
- Baseline detailed runs: `results/tables/baseline_all_runs.json`
- DQN reference (Edge-IIoTset, 5 seeds):
  - Accuracy: `0.9227 ± 0.0024`
  - Macro F1: `0.8444 ± 0.0010`
  - Weighted F1: `0.9215 ± 0.0009`
  - Privacy used (ε): `9.687 ± 0.102`
  - Avg reward: `81.3 ± 3.1`

## Q1. Does DQN macro F1 (0.8444) beat Static ε=9.68 macro F1?

**Answer: NO.**

- Static `ε=9.68` macro F1: `0.8542 ± 0.0006`
- DQN macro F1: `0.8444 ± 0.0010`

Statement for paper:

> DQN does not beat static ε=9.68 in macro F1. Contribution should be framed as adaptive policy novelty and robustness across privacy regimes, not as strict matched-budget macro F1 superiority.

Notes:

- On pure final macro F1 at equivalent ε budget, static `ε=9.68` currently performs better.
- Cross-pipeline reward values are not used for paper claims because reward scales differ between RL training and static baseline scripts.

## Q2. Does DQN beat Static ε=1.0 in macro F1?

**Answer: YES.**

- Static `ε=1.0` macro F1: `0.7626 ± 0.0026`
- DQN macro F1: `0.8444 ± 0.0010`

Interpretation:

- Adaptive policy substantially outperforms a conservative low-privacy-budget fixed policy.

## Q3. Is there a clear trend: higher static ε → higher macro F1?

**Answer: YES.**

- Static `ε=1.0`: macro F1 `0.7626`
- Static `ε=5.0`: macro F1 `0.8491`
- Static `ε=9.68`: macro F1 `0.8542`
- NoDP: macro F1 `0.8550`

Interpretation:

- There is a monotonic trend showing the privacy-utility tradeoff: increasing ε improves macro F1 and approaches the NoDP ceiling.

## Q4. What is the macro F1 of the No-DP baseline?

**Answer:** `0.8550 ± 0.0008`

Interpretation:

- This is the practical upper bound in this Phase 3 setup.
- DQN (`0.8444`) is close but not equal to this ceiling while preserving formal privacy budgeting.

## Phase 3 Narrative for Discussion Section

1. The privacy-utility tradeoff is empirically validated by the static-ε sweep.
2. Adaptive DQN clearly outperforms conservative fixed privacy (`ε=1.0`) and stays near the high-ε/NoDP performance region.
3. At matched ε around `9.68`, static policy currently has higher macro F1; therefore the claim should be framed conservatively (reward/policy adaptation narrative), not as universal macro F1 dominance.

## Option A Trial Outcome (Macro-F1-focused reward)

- A one-pass Option A experiment was executed by switching RL training reward to macro-F1-weighted shaping and re-running 5 seeds × 200 episodes.
- Result: the matched-budget macro F1 gap against static `ε=9.68` was **not closed** (`DQN ≈ 0.8445` vs static `0.8542`).
- Decision: reward change was **reverted** and canonical Phase 2/3 reporting values were restored.
- Final recommendation: proceed with Option B framing and continue to Phases 4–7.
