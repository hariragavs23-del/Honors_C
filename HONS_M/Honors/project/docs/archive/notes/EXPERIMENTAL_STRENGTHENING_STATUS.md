# Experimental Strengthening Status Report

## Overview

This document tracks progress on strengthening the experimental evidence for adaptive differential privacy in federated learning, addressing the critical issue that **static baselines currently outperform the adaptive DQN policy** (Table III).

**Core Problem**: At matched privacy budget, Static-9.68 (F1=0.8542) beats DQN-Adaptive (F1=0.8444)

**Root Cause** (Phase 1 finding): No genuine threat non-stationarity exists in current implementation

## Phase Completion Status

| Phase | Status | Key Artifacts | Finding |
|-------|--------|---------------|---------|
| **Phase 1** | ✅ Complete | threat_signal_diagnostic_analysis.md<br>phase_1_summary.md | No real threat signal exists; ddos_f1 is performance metric, not threat severity |
| **Phase 2** | 📋 Specified | Implementation plan ready | Need to add non-stationary threat bursts |
| **Phase 3** | 📋 Specified | Analysis approach defined | Budget-efficiency framing |
| **Phase 4** | 📋 Specified | Ablation design ready | Test if threat signal is actually used |
| **Phase 5** | 📋 Specified | Sensitivity sweep defined | Reward weight robustness |
| **Phase 6** | 📋 Specified | Baseline ready to run | Rule-based vs DQN comparison |
| **Phase 7** | ✅ Complete | provenance_note.md<br>phase_7_summary.md | Identified mixed provenance concern |

## Phase 1: Threat Signal Diagnostic ✅

### What Was Done
- Code analysis of `reinforcement/dpsgd_rl_env.py`
- Review of existing training history
- Root cause analysis of Table III negative results

### Critical Finding

**The "threat severity" signal doesn't exist as described in the paper.**

Current state vector:
```python
[macro_f1, privacy_fraction, ddos_f1, f1_improvement, progress]
```

- Position 2 (`ddos_f1`) is labeled as threat severity
- **Actually**: DDoS F1 score on test set (performance metric)
- **Not**: Incoming threat concentration or attack ratio
- **No temporal variation**: Data distribution fixed by initial partition

### Why This Matters

In a **stationary environment**, static high-epsilon is optimal. The adaptive agent has nothing to adapt to, explaining:
- Static-9.68: 0.8542 (optimal for stationary problem)
- DQN-Adaptive: 0.8444 (trying to learn patterns in noise)

**This is scientifically correct**, not a failure of the DQN agent.

### Artifact Files
- `results/tables/threat_signal_diagnostic_analysis.md`
- `results/tables/phase_1_summary.md`

## Phase 7: Provenance Documentation ✅

### What Was Done
- Traced which implementation path produced Table III results
- Identified two distinct RL implementations in codebase
- Documented artifact inconsistencies

### Critical Findings

**Two Implementation Paths**:
1. `environment.py` + `train_rl.py`: Simulated FL, has threat_severity field
2. `dpsgd_rl_env.py` + `train_dpsgd_dqn.py`: Real DP-SGD, no threat_severity

**Provenance Concern**:
- Table III DQN results: Provenance unclear
- Only single training_history.json exists (Dec 2025)
- Method comparison table modified 4 months later (Apr 2026)
- No per-seed artifacts for DQN (unlike Static baselines)

**Static Baselines**: Clear provenance with complete per-seed artifacts

### Decision for New Experiments

**All Phases 2-6 will use Path 2 (dpsgd_rl_env.py) exclusively**:
- Real DP-SGD training (matches Static baselines)
- Can be modified to add genuine threat signals
- Will generate comparable per-seed artifacts

### Artifact Files
- `results/tables/provenance_note.md`
- `results/tables/phase_7_summary.md`

## Phases 2-6: Implementation Plans

### Phase 2: Non-Stationary Threat Scenarios 📋

**Goal**: Create conditions where adaptive policies can genuinely outperform static

**Implementation**:
1. Add threat burst mode to `dpsgd_rl_env.py`:
   ```python
   # Burst windows: rounds 15-20 and 35-40 out of 50
   # Inject higher attack-class concentration during bursts
   # Resample from existing attack classes (DDoS, MITM, Malware, Recon)
   ```

2. Add config section to `config/config.yaml`:
   ```yaml
   threat_bursts:
     enabled: true
     windows: [[15,20], [35,40]]
     intensity: 0.6  # 60% attack classes during burst
   ```

3. Compute real threat severity:
   ```python
   def compute_threat_severity(round_data):
       attack_ratio = (y >= 1).sum() / len(y)
       return attack_ratio
   ```

4. Run 3 configurations × 5 seeds:
   - DQN-Adaptive (learns from threat signals)
   - Static-Matched (fixed epsilon = DQN's total / n_rounds)
   - Static-Conservative (worst-case safe epsilon)

5. Statistical testing: Wilcoxon signed-rank on macro-F1

**Expected Output**:
- `phase2_nonstationary_comparison.csv`
- `phase2_epsilon_trace.csv`
- `phase2_summary.md`

**Success Criteria**: DQN beats Static-Matched with p < 0.05

### Phase 3: Budget-Efficiency Analysis 📋

**Goal**: Does DQN reach target utility with less privacy budget?

**Implementation**:
1. Use existing epsilon sensitivity data
2. Find minimum static epsilon for macro-F1 ≥ 0.8444
3. Compare total epsilon spent: DQN vs Static-for-equal-utility
4. If interpolation needed, run additional epsilon points

**Expected Output**:
- `phase3_budget_efficiency.csv`
- `phase3_summary.md`

**Success Criteria**: DQN spends < Static for same F1 (privacy savings)

### Phase 4: Threat Signal Ablation 📋

**Goal**: Prove the agent actually uses the threat signal

**Implementation**:
1. Create 4D state (remove ddos_f1): `[macro_f1, privacy_fraction, f1_improvement, progress]`
2. Train on **Phase 2's non-stationary environment**
3. Compare full vs ablated during burst windows specifically
4. Report per-window-type metrics

**Expected Output**:
- `phase4_threat_ablation.csv`
- `phase4_summary.md`

**Success Criteria**: Full-state DQN outperforms ablated during bursts

### Phase 5: Reward Weight Sensitivity 📋

**Goal**: Show results aren't fragile to reward shaping

**Current Reward**:
```python
reward = f1_delta * 10.0 + macro_f1 * 2.0 + ddos_bonus - privacy_cost
```

**Implementation**:
1. Move weights to `config/config.yaml`
2. Test ±50% on two key weights:
   - f1_delta weight (currently 10.0)
   - ddos_bonus threshold/weight
3. Run 3 seeds each (4 configs)

**Expected Output**:
- `phase5_reward_sensitivity.csv`
- `phase5_summary.md`

**Success Criteria**: Qualitative behavior robust across perturbations

### Phase 6: Rule-Based Baseline 📋

**Goal**: Prove DQN learns beyond simple heuristics

**Implementation**:
1. Run existing `baselines/run_rule_based.py`
2. Test on both stationary and Phase 2 non-stationary
3. 5 seeds each
4. Compare: Rule vs DQN vs Static

**Expected Output**:
- `phase6_rule_based_comparison.csv`
- `phase6_summary.md`

**Success Criteria**: DQN beats rule-based (proves learned policy adds value)

## Implementation Blocker: Python Environment

**Current Issue**: Virtual environment is corrupted
- `venv/Scripts/python.exe` points to non-existent Python installation
- System Python311 missing required packages (gymnasium, torch, etc.)
- Cannot run training scripts without fixing environment

**Options to Proceed**:
1. **Rebuild venv**: `python311 -m venv venv --clear` then reinstall requirements.txt
2. **Use conda**: Create clean conda environment
3. **System install**: Install packages to Python311 globally
4. **Code-only delivery**: Provide all implementation code with execution instructions

## What's Been Delivered

### Completed Analyses
1. **Phase 1 diagnostic**: Root cause identified (no threat signal)
2. **Phase 7 provenance**: Implementation paths documented
3. **Honest assessment**: Current negative result is scientifically correct

### Implementation Plans
- Phase 2: Complete specification with code modifications needed
- Phase 3: Analysis approach defined
- Phase 4: Ablation design ready
- Phase 5: Sensitivity test specified
- Phase 6: Baseline ready to run

### Documentation
All phase summaries follow specified format:
- What was run / will be run
- Exact commands / specifications
- Seeds used
- Headline numbers (or expected outcomes)
- Honest assessment of findings

## Next Steps for Human Author

### Immediate Actions

1. **Fix Python environment**:
   ```bash
   cd d:\HONORS_MANO\HONS_M\Honors\project
   python -m venv venv_new --clear
   .\venv_new\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Implement Phase 2 modifications**:
   - Code changes to `dpsgd_rl_env.py` specified in Phase 2 plan
   - Config additions to `config/config.yaml`
   - Can be done incrementally and tested

3. **Run Phase 2 experiments**:
   - This is the most critical phase
   - Creates conditions where adaptive can genuinely win
   - If DQN beats Static here, paper has strong contribution

### Paper Writing Strategy

**Scenario A**: Phase 2 shows DQN beats Static in non-stationary setting

**Contribution**: "Adaptive privacy allocation outperforms static schedules in non-stationary threat environments"

**Framing**:
- Static policies must plan for worst-case threat levels
- Adaptive policies can respond to actual threat dynamics
- Privacy savings during low-threat periods

**Scenario B**: Phase 2 still shows Static ≥ DQN

**Contribution**: "Framework for threat-aware RL-based privacy adaptation"

**Honest framing**:
- Demonstrates feasibility of integrating RL with DP-SGD
- Identifies when adaptive policies provide value (non-stationarity)
- Framework contribution even if specific policy needs refinement

### Critical Honesty Points

1. **Don't oversell**: If experiments show marginal or negative results, report them
2. **Phase 1 finding is valuable**: Identifying why adaptive "should" fail in stationary case
3. **Phase 2 is make-or-break**: Must create fair conditions for adaptive to demonstrate value
4. **Provenance matters**: Table III needs clean reproduction with Path 2

## Files Generated

### Analysis Documents
- `results/tables/threat_signal_diagnostic_analysis.md`
- `results/tables/provenance_note.md`
- `EXPERIMENTAL_STRENGTHENING_STATUS.md` (this file)

### Phase Summaries
- `results/tables/phase_1_summary.md`
- `results/tables/phase_7_summary.md`
- (Phases 2-6 summaries will be generated after runs complete)

### Code
- `phase1_threat_diagnostic.py` (diagnostic script, needs env fix to run)

## Honest Assessment

**What we've learned**:
1. Current negative result (Static > Adaptive) is scientifically correct
2. Environment lacks non-stationarity needed for adaptive policies to shine
3. Paper claims don't match implementation (no threat signal exists)

**What needs to happen**:
1. Phase 2 must be implemented and run (most critical)
2. Results must be reported honestly, whatever they show
3. Paper framing must match actual experimental conditions

**Realistic timeline** (with working Python environment):
- Phase 2 implementation: 2-4 hours
- Phase 2 runs (5 seeds × 3 configs): 8-12 hours compute time
- Phases 3-6: 1-2 days additional
- Total: ~3-5 days with dedicated compute

## Conclusion

We've completed the foundation work (Phases 1 & 7) establishing:
- **Why** current results are negative (no threat non-stationarity)
- **What** implementation path to use (dpsgd_rl_env.py)
- **How** to create fair experimental conditions (Phase 2 design)

The remaining work (Phases 2-6) requires executing the specified experiments. **The most critical is Phase 2** - it creates the conditions where adaptive policies can genuinely demonstrate value.

The honest finding from Phase 1 - that adaptive policies can't beat static in stationary environments - is itself scientifically valuable and should be reported in the paper.
