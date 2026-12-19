# Phase 1: Threat Signal Diagnostic Analysis

## Code Review Findings

### Current State Vector in `dpsgd_rl_env.py`

The state vector is defined in `_get_state()` as:
```python
[
    self.prev_macro_f1,        # Position 0: Overall macro F1 score
    privacy_fraction,          # Position 1: Remaining privacy budget fraction  
    self.prev_ddos_f1,         # Position 2: DDoS class F1 score
    f1_improvement,            # Position 3: Normalized improvement in macro F1
    progress                   # Position 4: Round progress (round / n_rounds)
]
```

### Critical Finding: No True Threat Signal

**The current implementation does NOT have a genuine "threat severity" signal (τt).**

1. **Position 2 (ddos_f1) is NOT a threat signal** - It's the F1 score for DDoS detection on the held-out test set after training each round. This reflects:
   - Model performance (lagged outcome)
   - NOT the incoming threat concentration in training data
   - NOT the attack class ratio in the current federated round

2. **The "threat" is static** - The data distribution is fixed at initialization:
   - `partition_noniid()` creates a fixed non-IID split with seed
   - Each client gets a fixed subset of data
   - The attack class ratio within each client's data never changes across rounds
   - There is no temporal non-stationarity

3. **What ddos_f1 actually measures**:
   - Test-set performance on DDoS class detection
   - Gradually improves as model trains (it's a performance metric, not an environment signal)
   - Has no causal relationship to "threat severity in incoming data"

### Why This Explains Table III Results

| Method | Macro-F1 | Total Epsilon |
|--------|----------|---------------|
| Static-9.68 | 0.8542 | 9.68 |
| DQN-Adaptive | 0.8444 | 9.687 |
| Static-1.0 | 0.7626 | 1.0 |

**Root cause**: The DQN agent has no genuine non-stationary signal to respond to.

- The environment is essentially stationary after the initial data split
- "ddos_f1" just tracks model convergence, which is predictable and monotonic
- A static high-epsilon schedule (9.68 every round) is optimal for a stationary problem
- The adaptive agent wastes capacity trying to learn patterns in noise

### Reward Function Analysis

```python
reward = f1_delta * 10.0 + macro_f1 * 2.0 + ddos_bonus - privacy_cost
```

Where:
- `ddos_bonus = float(ddos_f1 > 0.65) * 0.5` - A threshold-based bonus, not responsive to threat variation
- `privacy_cost = (epsilon / 10.0) * 0.2` - Linear penalty on epsilon usage

**The reward does not incentivize threat-responsive epsilon selection because there is no threat signal to respond to.**

## Expected Behavior Without Environment Runs

Based on the code structure, we expect:

1. **ddos_f1 statistics across 200 episodes**:
   - Min: ~0.0 to 0.3 (early episodes, model untrained)
   - Max: ~0.65 to 0.85 (late episodes, model converged)
   - Pattern: Monotonic increase with high variance early, stabilizing late
   - **This is NOT a threat signal - it's a learning curve**

2. **Correlation between "threat proxy" and epsilon**:
   - Likely weak or negative correlation
   - Agent may learn: "when ddos_f1 is low, model needs more training" → higher epsilon
   - But this is learning about model convergence, not threat response

3. **Static threat ratio in training data**:
   - Fixed by non-IID partition
   - Approximately constant across all rounds (no temporal variation)

## Verification from Training History

From `results/models/rl_agent/training_history.json`:
- 200 episodes completed
- Episode lengths vary (10-28 rounds)
- Accuracies eventually reach 0.99 (convergence)
- Privacy usage relatively constant (~10 epsilon per episode)

**No per-round threat signal logging was implemented**, confirming that threat-awareness was not actually part of the training monitoring.

## Conclusion

**Phase 1 Verdict**: ❌ **No meaningful threat signal exists in current implementation**

The paper's framing around "threat-aware adaptive privacy" is not supported by the implementation:
- State position 2 is mislabeled as threat severity
- The actual signal is post-training DDoS F1 (performance metric)
- The environment has no temporal threat non-stationarity
- Static baselines beating adaptive is the expected outcome

## Implications for Remaining Phases

**Phase 2 is ESSENTIAL**: We must create genuine non-stationary threat scenarios where:
- Attack class concentration varies across rounds
- Threat severity is computed from round-level attack ratios
- Adaptive policies have real opportunity to outperform fixed schedules

**Phase 4 ablation will likely show**: Removing "ddos_f1" from state may have minimal impact because it's not being used as intended.

**Phase 5 reward sensitivity**: Current reward weights are tuned for a different problem than claimed.

## Artifacts Generated

Since we cannot run training without fixing the environment setup, this analysis serves as the Phase 1 diagnostic:

- **Source analysis**: Code review of `dpsgd_rl_env.py`
- **Finding**: No threat signal exists
- **Explanation**: Why Table III shows negative results
- **Path forward**: Phase 2 must add true non-stationarity

## Next Steps

1. **Phase 2**: Implement non-stationary threat burst mode
2. **Phase 7 first**: Document provenance clearly before running new experiments
3. **All new experiments**: Use modified environment with real threat signals
