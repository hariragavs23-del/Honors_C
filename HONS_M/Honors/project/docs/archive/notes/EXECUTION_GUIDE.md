# Execution Guide: Phases 2-6

## Prerequisites

### 1. Fix Python Environment

The virtual environment is currently broken. Choose one option:

**Option A: Rebuild venv (Recommended)**
```powershell
cd D:\HONORS_MANO\HONS_M\Honors\project
python -m venv venv_new --clear
.\venv_new\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Option B: Use system Python with packages**
```powershell
cd D:\HONORS_MANO\HONS_M\Honors\project
C:\Users\raven\AppData\Local\Programs\Python\Python311\python.exe -m pip install -r requirements.txt
# Then use full path to python in all commands below
```

**Option C: Create conda environment**
```powershell
conda create -n federated_dp python=3.11
conda activate federated_dp
pip install -r requirements.txt
```

### 2. Verify Setup

```powershell
python -c "import gymnasium; import torch; import numpy; print('✓ All imports successful')"
```

## Phase 2: Non-Stationary Threat Scenarios [CRITICAL]

**Purpose**: Create conditions where adaptive policies can genuinely outperform static

**What's Ready**:
- ✅ `reinforcement/dpsgd_rl_env_nonstationary.py` - New environment with threat bursts
- ✅ `phase2_nonstationary_experiments.py` - Complete training script

**To Execute**:
```powershell
cd D:\HONORS_MANO\HONS_M\Honors\project
python phase2_nonstationary_experiments.py
```

**Expected Runtime**: 8-12 hours (5 seeds × 3 configs × ~80 episodes)

**What It Does**:
1. Runs DQN-Adaptive with threat bursts (5 seeds)
2. Computes mean epsilon used by DQN
3. Runs Static-Matched with same total budget (5 seeds)
4. Runs Static-Conservative with safe epsilon (5 seeds)
5. Performs statistical tests (t-test, Wilcoxon)
6. Generates comparison tables and epsilon traces

**Output Files**:
- `results/tables/phase2_nonstationary_comparison.csv`
- `results/tables/phase2_nonstationary_epsilon_trace.csv`
- `results/tables/phase2_nonstationary_detailed.json`
- `results/tables/phase_2_summary.md`

**Success Criteria**: p < 0.05 for DQN > Static-Matched on macro-F1

**If It Fails**: Results will still be reported honestly. Phase 2 failure doesn't invalidate other phases.

## Phase 3: Budget-Efficiency Analysis

**Purpose**: Does DQN reach target utility with less privacy cost?

**Implementation** (create `phase3_budget_efficiency.py`):

```python
"""
Phase 3: Determine if DQN achieves target F1 with less epsilon than static
"""
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d

# Load existing results
epsilon_sens = pd.read_csv('results/tables/epsilon_sensitivity.csv')
method_comp = pd.read_csv('results/tables/method_comparison_table.csv')

# Target: DQN's F1 score
dqn_f1 = 0.8444  # From Table III

# Find minimum static epsilon for same F1
epsilons = epsilon_sens['epsilon'].values
mean_f1s = epsilon_sens['mean_macro_f1'].values

# Interpolate
f_interp = interp1d(mean_f1s, epsilons, kind='linear', fill_value='extrapolate')
required_epsilon = float(f_interp(dqn_f1))

print(f"DQN achieves F1={dqn_f1:.4f} with total epsilon ~9.68")
print(f"Static needs epsilon={required_epsilon:.3f} per round for same F1")
print(f"Over 20 rounds: {required_epsilon * 20:.2f} total")

# If interpolation suggests value between sweep points, run it
if 2.0 < required_epsilon < 5.0:
    print(f"\nNeed to run additional sweep point: epsilon={required_epsilon:.2f}")
    # Run baselines/run_epsilon_sensitivity.py with this value
```

**To Execute**:
```powershell
python phase3_budget_efficiency.py
```

**If Additional Runs Needed**:
Modify `baselines/run_epsilon_sensitivity.py` to include the interpolated epsilon value and rerun.

## Phase 4: Threat Signal Ablation

**Purpose**: Prove the agent uses the threat signal

**Implementation** (modify `reinforcement/dpsgd_rl_env_nonstationary.py`):

```python
class DPSGDRLEnvAblated(DPSGDRLEnvNonstationary):
    """4D state without threat severity"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Change observation space to 4D
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(4,), dtype=np.float32
        )
    
    def _get_state(self):
        privacy_fraction = max(0.0, 1.0 - self.epsilon_total / self.max_budget)
        f1_improvement = max(0.0, min(1.0, (self.prev_macro_f1 - 0.5) * 2.0))
        progress = self.round / self.n_rounds
        
        # NO threat_severity
        return np.array([
            self.prev_macro_f1,
            privacy_fraction,
            f1_improvement,
            progress,
        ], dtype=np.float32)
```

Create `phase4_ablation.py`:
- Train DQN with full 5D state (Phase 2 environment)
- Train DQN with ablated 4D state
- Compare performance during burst windows vs normal windows

## Phase 5: Reward Weight Sensitivity

**Purpose**: Show results aren't fragile to reward shaping

**Current Reward** (in `dpsgd_rl_env_nonstationary.py`):
```python
reward = f1_delta * 10.0 + macro_f1 * 2.0 + threat_appropriateness - privacy_cost
```

**Test Configurations**:
1. Baseline: `[10.0, 2.0, 1.0, 0.2]`
2. f1_delta ×1.5: `[15.0, 2.0, 1.0, 0.2]`
3. f1_delta ×0.5: `[5.0, 2.0, 1.0, 0.2]`
4. threat_bonus ×1.5: `[10.0, 2.0, 1.5, 0.2]`
5. threat_bonus ×0.5: `[10.0, 2.0, 0.5, 0.2]`

**Add to config.yaml**:
```yaml
reinforcement_learning:
  reward_weights:
    f1_delta: 10.0
    macro_f1: 2.0
    threat_bonus: 1.0
    privacy_cost: 0.2
```

Run 3 seeds for each configuration (15 runs total).

## Phase 6: Rule-Based Baseline

**What's Ready**:
- ✅ `baselines/rule_based_agent.py` exists
- ✅ `baselines/run_rule_based.py` exists

**To Execute**:

1. **Stationary setting**:
```powershell
cd D:\HONORS_MANO\HONS_M\Honors\project
python baselines/run_rule_based.py
```

2. **Non-stationary setting** - Modify `run_rule_based.py`:
   - Replace `DPSGDRLEnv` import with `DPSGDRLEnvNonstationary`
   - Add burst_config parameter
   - Rerun

**Output**: `results/tables/rule_based_comparison.csv`

## Execution Order

**Recommended sequence**:
1. **Phase 2** (most critical) - 8-12 hours
2. **Phase 6** (rule baseline) - 2-4 hours
3. **Phase 3** (budget analysis) - 1 hour (mostly analysis)
4. **Phase 4** (ablation) - 4-6 hours
5. **Phase 5** (sensitivity) - 6-8 hours

**Total compute time**: ~24-30 hours

**Parallelization**: Phases 3 and 6 can run while Phase 2 is running (different resources)

## After Execution: Paper Writing

### Scenario A: Phase 2 Shows DQN Wins

**Contribution**: "Adaptive privacy allocation outperforms static schedules under non-stationary threats"

**Key points**:
- Static policies must plan for worst-case → overprotect during normal periods
- Adaptive policies respond to actual threat levels → better utility-privacy tradeoff
- Validated with 5-seed experiments and statistical testing (p < 0.05)

**Tables to include**:
- Table III (updated): Phase 2 non-stationary results
- Table IV: Epsilon traces showing adaptive response to bursts
- Table V: Phase 4 ablation (proves threat-awareness matters)

### Scenario B: Phase 2 Shows No Significant Difference

**Contribution**: "Framework for threat-aware RL-based privacy adaptation in federated learning"

**Honest framing**:
- Demonstrates feasibility of RL integration with DP-SGD
- Identifies conditions where adaptation provides value
- Phase 1 finding (no advantage in stationary) is itself valuable
- Framework contribution for future work

**Tables to include**:
- Table III: Phase 2 results (report honestly)
- Discussion: When does adaptation help? (threat non-stationarity required)
- Phase 1 diagnostic as methodological contribution

## Troubleshooting

### Training Crashes
- Reduce batch_size in config.yaml
- Reduce n_episodes (80 → 50)
- Check GPU memory if using CUDA

### OOM Errors
- Reduce number of parallel runs
- Run seeds sequentially instead of in batches

### NaN Losses
- Reduce learning_rate in config.yaml
- Add gradient clipping (already in config)

### Slow Training
- Reduce n_episodes (80 → 50)
- Reduce n_rounds (20 → 15)
- Use GPU if available

## Files Generated Summary

### Already Created
- ✅ `results/tables/threat_signal_diagnostic_analysis.md`
- ✅ `results/tables/phase_1_summary.md`
- ✅ `results/tables/provenance_note.md`
- ✅ `results/tables/phase_7_summary.md`
- ✅ `reinforcement/dpsgd_rl_env_nonstationary.py`
- ✅ `phase2_nonstationary_experiments.py`
- ✅ `EXPERIMENTAL_STRENGTHENING_STATUS.md`
- ✅ `EXECUTION_GUIDE.md` (this file)

### Will Be Generated
- `results/tables/phase2_nonstationary_comparison.csv`
- `results/tables/phase2_nonstationary_epsilon_trace.csv`
- `results/tables/phase_2_summary.md`
- `results/tables/phase3_budget_efficiency.csv`
- `results/tables/phase_3_summary.md`
- `results/tables/phase4_threat_ablation.csv`
- `results/tables/phase_4_summary.md`
- `results/tables/phase5_reward_sensitivity.csv`
- `results/tables/phase_5_summary.md`
- `results/tables/phase6_rule_based_comparison.csv`
- `results/tables/phase_6_summary.md`

## Quick Start (Once Environment Fixed)

```powershell
# Activate environment
cd D:\HONORS_MANO\HONS_M\Honors\project
.\venv_new\Scripts\Activate.ps1

# Run Phase 2 (most critical)
python phase2_nonstationary_experiments.py

# While Phase 2 runs, in another terminal:
python baselines/run_rule_based.py  # Phase 6

# After Phase 2 completes:
python phase3_budget_efficiency.py

# Then implement and run Phases 4 and 5
```

## Contact/Questions

If anything is unclear or doesn't work:
1. Check `EXPERIMENTAL_STRENGTHENING_STATUS.md` for context
2. Review phase_1_summary.md and provenance_note.md for background
3. All code includes docstrings explaining purpose and approach

**Remember**: Honest reporting of results is more important than achieving specific outcomes. If adaptive policies don't win even in Phase 2, that's a valid scientific finding that should be reported clearly.
