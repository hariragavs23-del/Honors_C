# Phase 7 Summary: Implementation Provenance

## Execution Details
- **Method**: Code archaeology and file timestamp analysis
- **Files examined**: 
  - `reinforcement/{environment.py, train_rl.py, dpsgd_rl_env.py, train_dpsgd_dqn.py}`
  - `results/models/rl_agent/training_history.json`
  - `results/tables/{method_comparison_table.csv, epsilon_sensitivity.csv}`
  - All `run_*_metrics*.json` files
- **Purpose**: Identify which implementation path produced Table III results

## Key Findings

### Two Distinct RL Implementations Exist

| Aspect | Path 1 (environment.py) | Path 2 (dpsgd_rl_env.py) |
|--------|------------------------|--------------------------|
| Environment | FederatedLearningEnvironment | DPSGDRLEnv |
| Training | Simulated FL | Real DP-SGD federated training |
| State vector | Has explicit `threat_severity` | Uses `ddos_f1` proxy |
| Integration | `update_from_real_metrics()` | Direct `run_one_federated_round()` |
| Artifacts | training_history.json (Dec 2025) | None found |

### Table III Provenance: UNCLEAR

**What we know**:
- Method comparison table: Last modified Apr 19, 2026
- DQN training history: Last modified Dec 5, 2025 (4 months earlier)
- Static baselines: Complete per-seed artifacts exist
- DQN: Only single training_history.json, no per-seed files

**What this suggests**:
- DQN and Static may use different infrastructures
- Results possibly copied/adapted months apart
- Mixed provenance likely

**Critical inconsistency**:
- Static baselines have `run_42_metrics_edge.json`, `privacy_accounting_run_42.json`, etc.
- DQN has no equivalent per-seed artifacts
- Suggests different experimental protocols

### State Vector Discrepancy

**Paper claims**: "threat-aware" adaptive policy with τt (threat severity)

**Reality**:
- `environment.py`: Has threat_severity field (but simulation only)
- `dpsgd_rl_env.py`: No threat_severity (uses ddos_f1 as inadequate proxy)
- Neither matches paper description of threat-responsive epsilon selection

### Static Baseline Provenance: CLEAR

Epsilon sensitivity sweep uses:
- **Real DP-SGD** via same federated infrastructure
- **5 seeds** per epsilon: {42, 123, 456, 789, 2024}
- **Complete artifacts**: Per-seed JSON, privacy accounting, confusion matrices
- **Reproducible**: Seeds and configs saved

## Honest Assessment

**We cannot confirm DQN-Adaptive and Static baselines used identical training infrastructure.**

This is a critical validity concern for Table III:
- If DQN used simulation and Static used real training → Comparison invalid
- If both used real training but different hyperparameters → Need verification
- Missing artifacts prevent definitive determination

## Decision for Phases 1-6

**All new experiments will use Path 2 (dpsgd_rl_env.py) exclusively**:

1. **Rationale**:
   - Uses actual DP-SGD training (matches Static baselines)
   - Can be modified to add genuine threat signals
   - Generates comparable artifacts for fair comparison

2. **Modifications needed**:
   - Add non-stationary threat burst mode (Phase 2)
   - Add real threat severity computation
   - Generate per-seed artifacts matching Static format

3. **Artifact naming convention**:
   - Prefix: `phase<N>_*`
   - Example: `phase2_nonstationary_comparison.csv`
   - Clear separation from original Table III results

## Implications for Paper

### Before Final Submission

**Must do**:
1. Reproduce DQN-Adaptive with Path 2 and verify results match Table III
2. Generate complete artifact set with per-seed files
3. Confirm Static and DQN use identical DP-SGD hyperparameters
4. Update paper if reproduced results differ

### Should add to Methods

```
All experiments use identical DP-SGD federated learning infrastructure
with Rényi differential privacy accounting. The DQN-Adaptive and Static
baseline methods differ only in epsilon selection mechanism. Results are 
averaged over 5 independent runs with seeds {42, 123, 456, 789, 2024}.
```

## Files Generated

- `results/tables/provenance_note.md` - Detailed provenance analysis
- `results/tables/phase_7_summary.md` - This summary

## Next Steps

With provenance documented, proceed to:
- **Phase 2**: Implement non-stationary threat scenarios
- **Phase 3**: Budget-efficiency comparison  
- **Phase 4**: Threat signal ablation
- **Phase 5**: Reward sensitivity
- **Phase 6**: Rule-based baseline comparison

All using clean Path 2 implementation with traceable artifacts.
