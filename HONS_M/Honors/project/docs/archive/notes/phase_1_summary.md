# Phase 1 Summary: Threat Signal Diagnostic

## Execution Details
- **Method**: Code analysis of `reinforcement/dpsgd_rl_env.py`  
- **Seeds**: N/A (analysis, not new runs)
- **Analysis of**: Existing training history in `results/models/rl_agent/training_history.json`

## Key Findings

### State Vector Composition
Current state in `dpsgd_rl_env.py`:
```
[macro_f1, privacy_fraction, ddos_f1, f1_improvement, progress]
```

Position 2 (`ddos_f1`) is labeled as threat severity in paper, but actually measures:
- **What it is**: DDoS class F1 score on test set after training
- **What it's NOT**: Incoming threat concentration or attack class ratio

### Critical Finding

❌ **NO GENUINE THREAT SIGNAL EXISTS**

1. **The "threat severity" is actually a performance metric**, not an environment signal
2. **The data distribution is static** - fixed by initial `partition_noniid()` call
3. **No temporal non-stationarity** - attack ratios don't vary across rounds
4. **ddos_f1 tracks model convergence**, not threat dynamics

### Why Table III Shows Negative Results

| Method | Macro-F1 | Epsilon |
|--------|----------|---------|
| Static-9.68 | 0.8542 | 9.68 |
| **DQN-Adaptive** | **0.8444** | **9.687** |

**Explanation**: In a stationary environment, static high-epsilon is optimal. The adaptive agent has no genuine non-stationarity to exploit, so it performs worse while using similar total budget.

### Expected Threat Signal Statistics

Based on code structure (without running):
- **Min ddos_f1**: ~0.0-0.3 (early episodes, untrained model)
- **Max ddos_f1**: ~0.65-0.85 (late episodes, converged model)  
- **Pattern**: Monotonic increase (learning curve, NOT threat variation)
- **Std dev**: High early, low late (convergence behavior)
- **Correlation with epsilon**: Likely negative (high epsilon when performance is low)

### Reward Function Implications

```python
reward = f1_delta * 10.0 + macro_f1 * 2.0 + ddos_bonus - privacy_cost
ddos_bonus = float(ddos_f1 > 0.65) * 0.5
```

- ddos_bonus is a threshold-based bonus, not threat-responsive
- Reward incentivizes performance improvement, not threat-adaptive privacy
- Agent learns model convergence dynamics, not threat response

## Root Cause Analysis

The paper's narrative (threat-aware adaptive privacy) is not implemented:
1. State vector mislabels performance metric as threat signal
2. Environment has no temporal threat dynamics
3. Reward function doesn't incentivize threat-responsive behavior
4. Static baseline superiority is the expected outcome

## Implications for Remaining Phases

**Phase 2 is critical**: Must create genuine non-stationary threat scenarios
- Implement threat burst windows with variable attack concentration
- Compute real threat severity from round-level data composition
- Give adaptive policies a fair chance to demonstrate value

**Phase 4 (ablation)**: Will likely show minimal impact of removing ddos_f1

**Phase 7 (provenance)**: Must document this clearly before presenting results

## Artifacts Generated

- `results/tables/threat_signal_diagnostic_analysis.md` - Detailed code analysis
- `results/tables/phase_1_summary.md` - This summary

## Honest Assessment

**The current negative result (Static > Adaptive) is scientifically correct given the implementation.**

The problem is not with the DQN agent or hyperparameters - it's that the experimental setup doesn't match the paper's claims. An adaptive policy cannot outperform a static policy when there's nothing to adapt to.

**Phase 2 will address this by creating conditions where adaptive policies have genuine advantages.**
