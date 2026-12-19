# Provenance Note: Implementation Path and Result Sources

## Purpose

This document establishes which implementation path produced each result in the paper, ensuring transparency and preventing mixing of results from different underlying systems.

## Two RL Implementation Paths

The repository contains two distinct RL training implementations:

### Path 1: `environment.py` + `train_rl.py` (Legacy/Alternative)
- **Files**: 
  - `reinforcement/environment.py` - FederatedLearningEnvironment class
  - `reinforcement/train_rl.py` - Training and evaluation functions
- **Characteristics**:
  - Simulated FL environment (not actual DP-SGD training)
  - State: `[accuracy, privacy_remaining, threat_severity, data_skew, round_progress]`
  - Has explicit `threat_severity` field in state
  - Uses `update_from_real_metrics()` for integration
  - Test function included in environment.py
- **Artifacts**: `results/models/rl_agent/training_history.json`
- **Last modified**: December 5, 2025

### Path 2: `dpsgd_rl_env.py` + `train_dpsgd_dqn.py` (Current/DP-SGD)
- **Files**:
  - `reinforcement/dpsgd_rl_env.py` - DPSGDRLEnv class  
  - `reinforcement/train_dpsgd_dqn.py` - Training script with real DP-SGD
- **Characteristics**:
  - Real DP-SGD federated training via `models.dpsgd_federated`
  - State: `[macro_f1, privacy_fraction, ddos_f1, f1_improvement, progress]`
  - Integrates `RenyiPrivacyAccountant` for actual privacy tracking
  - Calls `run_one_federated_round()` with real model training
  - No explicit threat_severity field (uses ddos_f1 as proxy)
- **Artifacts**: Would write to `results/tables/fixed_rf_dp_results.json` (not found)
- **Status**: Code exists but no recent run artifacts found

## Table III/IV Results: Source Identification

### Method Comparison Table
- **File**: `results/tables/method_comparison_table.csv`
- **Last modified**: April 19, 2026
- **Data**:
  ```
  DQN_Adaptive (Ours): macro_f1=0.8444±0.001, eps=9.687
  Static_eps_9.68: macro_f1=0.8542±0.0006, eps=9.68
  Static_eps_5.0: macro_f1=0.8491±0.001, eps=5.0
  Static_eps_1.0: macro_f1=0.7626±0.003, eps=1.0
  NoDP: macro_f1=0.8550±0.001, eps=0.0
  ```

### Determination of Source Path

**Evidence suggesting Path 1 (environment.py) was used**:
1. Training history exists in `results/models/rl_agent/training_history.json`
2. File timestamp (Dec 5, 2025) predates paper results table (Apr 19, 2026)
3. File contains 200 episodes of training data
4. RDP epsilon tracking present in history file
5. No artifacts found from dpsgd_dqn.py runs

**Evidence suggesting Path 2 (dpsgd_rl_env.py) intended but not run**:
1. More recent implementation (code structure is more complete)
2. Better integrated with actual DP-SGD implementation
3. train_dpsgd_dqn.py explicitly imports DPSGDRLEnv
4. No output artifacts found (fixed_rf_dp_results.json missing)

**Counterevidence**:
1. The training_history.json shows rdp_epsilon values, suggesting actual privacy accounting
2. Final accuracies reach 0.99, suggesting real training occurred
3. Per-class F1 scores match expected IIoT categories

### Most Likely Scenario

**Mixed provenance possible**:
- DQN-Adaptive results may come from a hybrid: 
  - RL agent trained with Path 1 (environment.py)  
  - Policy then evaluated on Path 2 (actual DP-SGD runs)
  - Or: Modified version not captured in current code state

**Alternative**: Results from earlier version of dpsgd_dqn.py that was subsequently refactored

## Static Baseline Results

### Epsilon Sensitivity Sweep
- **File**: `results/tables/epsilon_sensitivity.csv`
- **Method**: `baselines/run_epsilon_sensitivity.py`
- **Implementation**: Actual DP-SGD federated training
- **Data structure**: Matches run_*_metrics_edge.json format
- **Seeds**: {42, 123, 456, 789, 2024} (5 runs per epsilon)

### Determination

Static baselines **clearly use actual DP-SGD federated training**:
- Per-run JSON files exist with full metrics
- Privacy accounting files present for each seed
- Confusion matrices included
- Results are reproducible with fixed seeds

## Critical Inconsistency

### The Problem

**We cannot definitively confirm that DQN-Adaptive and Static baselines used identical training infrastructure.**

Possible scenarios:
1. DQN used simulated environment, Static used real DP-SGD → **Invalid comparison**
2. Both used real DP-SGD but different hyperparameters → **Need to verify match**
3. Both used real DP-SGD with matched setup → **Valid but need confirmation**

### Red Flags

1. **DQN training artifacts incomplete**:
   - No per-seed JSON files like Static baselines have
   - No privacy_accounting_run_*.json for DQN runs
   - Only single training_history.json (suggests single run, not 5-seed multirun)

2. **Method comparison table last modified Apr 2026**:
   - 4+ months after RL training_history.json (Dec 2025)
   - Suggests results were copied/adapted, not generated simultaneously

3. **State vector mismatch**:
   - Paper claims "threat-aware" with τt signal
   - dpsgd_rl_env.py has no threat_severity field
   - environment.py has threat_severity but is simulation-only

## Implications for New Experiments (Phases 1-6)

### Decision: Use Path 2 (dpsgd_rl_env.py) Exclusively

**All new Phase 1-6 experiments will use**:
- `reinforcement/dpsgd_rl_env.py` - Modified to add non-stationary threats
- `reinforcement/train_dpsgd_dqn.py` - For DQN training
- `privacy/privacy_accountant.py` - RenyiPrivacyAccountant
- Same baseline infrastructure as Static methods

**Why**:
1. Path 2 uses actual DP-SGD training (fair comparison with Static)
2. Code is current and well-structured
3. Can be modified to add genuine threat signals
4. Will generate comparable artifacts (per-seed JSON, privacy accounting)

**All new results will be clearly labeled**:
- Filename prefix: `phase<N>_*`
- Documentation: Which implementation path
- Seeds: Explicit logging in summary files
- Config: Saved with each run

## Recommended Actions for Paper

### Before Submission

1. **Reproduce DQN-Adaptive results** using Path 2 with current code
2. **Generate complete artifact set**:
   - Per-seed JSON files
   - Privacy accounting logs
   - Training curves
   - Epsilon action traces
3. **Verify Static baselines** are using identical DP-SGD hyperparameters
4. **Update paper if results change** after proper reproduction

### In Methods Section

Add provenance subsection:
```
All experiments use the same DP-SGD federated learning infrastructure
with RDP privacy accounting. DQN-Adaptive and Static baselines differ
only in epsilon selection mechanism, not in the underlying FL training.
Results are averaged across 5 seeds: {42, 123, 456, 789, 2024}.
```

## Summary

**Current Paper Results**: Provenance unclear, likely mixed implementation paths

**Phase 1-6 New Results**: Will use dpsgd_rl_env.py exclusively for clean provenance

**Recommendation**: Re-run Table III with Path 2 before final paper submission

---

*Document created*: Phase 7 of experimental strengthening  
*Purpose*: Establish ground truth before new experiments  
*Next steps*: Proceed to Phase 2 implementation with clear baseline
