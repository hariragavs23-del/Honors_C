# URGENT: Definitive Provenance Finding + Methodology Mismatch

## Critical Discovery

**Table III DQN-Adaptive results came from `train_rl.py` (Path 1)** - the simulated FL environment.

### Confirmed Evidence
1. `training_history.json` was written by `train_rl.py` line 345
2. `train_rl.py` imports `FederatedLearningEnvironment` from `environment.py`
3. Training history shows RDP tracking via `RenyiPrivacyAccountant`
4. Accuracies reach 0.99, indicating integration with real model evaluation

### The Environment That Generated Table III

**Source**: `reinforcement/environment.py` + `reinforcement/train_rl.py`

**Specifications**:
- ✅ Action space: `[0.1, 0.5, 1.0, 2.0, 5.0]` - **MATCHES paper Eq. 4**
- ✅ State: `[accuracy, privacy_remaining, threat_severity, data_skew, round_progress]` - **MATCHES paper Eq. 3**
- ✅ Max rounds: 50 - **MATCHES paper**
- ⚠️  Reward: Uses simulated reward, NOT paper's Eq. 5
- ⚠️  Training: Simulated FL with `update_from_real_metrics()`, NOT actual DP-SGD rounds

## The `dpsgd_rl_env.py` Problem

**Source**: `reinforcement/dpsgd_rl_env.py` (Path 2 - never used for Table III)

**Mismatches with Paper**:
1. ❌ Action space: `[0.5, 1.0, 2.0, 5.0, 10.0]` - Missing 0.1, adds 10.0
2. ❌ State: `[macro_f1, privacy_fraction, ddos_f1, f1_improvement, progress]` - Wrong dimensions
3. ❌ No threat_severity (τt)
4. ❌ No data_skew (κt / heterogeneity)
5. ❌ Default n_rounds=15, not 50
6. ❌ Reward completely different from Eq. 5

This file is:
- More recent implementation attempt
- Uses real DP-SGD training (not simulation)
- But doesn't match paper specifications
- Never generated published results

## Methodology Mismatch Details

### Issue 1: Simulation vs Real Training

**Paper Section III-C** describes:
- Real federated rounds with DP-SGD
- Actual privacy consumption per round
- Integration with RenyiPrivacyAccountant

**What Actually Ran** (`environment.py`):
- Simulated FL environment
- State updates via `update_from_real_metrics()` callback
- Not actual federated training per round

### Issue 2: Reward Function

**Paper Eq. 5**:
```
Rt = 200·acc − 0.1·(ε/5) + 150·τt + 50·1[acc≥0.95] − 100·1[budget<0.1]
```

**Actual Code** (`environment.py` line ~116):
```python
reward = accuracy_component - 0.3 * privacy_component + 0.5 * threat_bonus
```

Where:
- `accuracy_component = (self.accuracy - 0.5) * 10.0`
- `privacy_component = min(1.0, self.privacy_used / self.privacy_budget_total)`
- `threat_bonus = threat_gain * 5.0`

**Completely different formula and coefficients.**

### Issue 3: Model Persistence Across Episodes

**Paper Algorithm 1** line 3: "Reset FL environment; observe initial state s0"

**Actual Code** (`dpsgd_rl_env.py` line 39-42):
```python
if not hasattr(self, 'global_weights') or self.global_weights is None:
    init_model = IIoTClassifier(self.input_dim, 5)
    self.global_weights = init_model.state_dict()
```

**Only initializes once.** Every subsequent episode reuses trained weights.
- Episode 1: Fresh model, 15-25 rounds of training
- Episode 2: Continues from Episode 1's trained model + 15-25 more rounds
- Episode 200: Model has ~3000+ accumulated training rounds

This means "convergence at episode 9" doesn't mean "trained in 9×50=450 rounds" - it means the model that got 450 total rounds (across episodes 1-9) first hit the threshold.

## What This Means

### For Table III Results
**They ARE valid** but came from simulated environment, not real DP-SGD training as methodology section implies.

### For Submitted Paper
**Severe methodology mismatch** between:
- What Section III-C describes (real DP-SGD federated training)
- What actually ran (simulated FL with metric callbacks)
- What the newer `dpsgd_rl_env.py` attempts (real DP-SGD but wrong specs)

### Immediate Actions Required

**Option A: Rewrite Paper Methodology**
- Admit Table III came from simulated environment
- Explain simulation approach honestly
- Cite limitation that real DP-SGD integration is future work

**Option B: Reimplement Environment to Match Paper**
- Fix `dpsgd_rl_env.py` to match Eq. 3-5 exactly
- Actually run real DP-SGD training
- Regenerate all Table III results
- Accept that results may change

**Option C: Hybrid (Recommended)**
- Document current provenance honestly
- Create corrected `dpsgd_rl_env_paper_compliant.py`
- Run both and compare
- Discuss differences in paper

## What Kiro Should Do Next

### STOP ALL PHASE 2-6 WORK IMMEDIATELY

Do not run non-stationary experiments on top of wrong environment.

### Priority 1: Create Paper-Compliant Environment

File: `reinforcement/dpsgd_rl_env_paper_compliant.py`

**Must implement exactly**:
- Action space: `[0.1, 0.5, 1.0, 2.0, 5.0]`
- State: `[acc_t, ρ_t, τ_t, κ_t, ϕ_t]`
  - acc_t: accuracy after round t
  - ρ_t: privacy_remaining fraction
  - τ_t: **real threat severity** (attack class ratio in round data)
  - κ_t: **data heterogeneity** (KL divergence across clients)
  - ϕ_t: round progress
- Reward (Eq. 5):
  ```python
  reward = 200*acc - 0.1*(epsilon/5) + 150*threat_severity + 50*(acc >= 0.95) - 100*(privacy_remaining < 0.1)
  ```
- Max rounds: 50
- Real DP-SGD training via `run_one_federated_round()`
- Model reset per episode (NOT weight persistence)

### Priority 2: Verification Run

Run 1 seed with paper-compliant environment:
- Confirm specs match paper
- Check that results are in reasonable range
- Verify RDP accounting works correctly

### Priority 3: Provenance Documentation

Update all Phase 1/7 documents to reflect:
- Table III came from simulated environment
- Paper methodology section doesn't match what ran
- This is a desk-reject-level issue if not corrected

## Revised Timeline

**DO NOT proceed to Phase 2 non-stationary experiments.**

**Instead**:
1. Create paper-compliant environment (4-6 hours)
2. Test with 1-2 seeds (2-4 hours)
3. Full 5-seed run to reproduce Table III (8-12 hours)
4. Compare old vs new results
5. Update paper methodology OR regenerate all results
6. THEN consider Phase 2 non-stationary on correct foundation

**Total before Phase 2**: 14-22 hours

## Bottom Line

You cannot strengthen experimental evidence on top of an environment that doesn't implement what your paper claims. Fix the foundation first, then build Phase 2-6 on top of the corrected implementation.

**The most honest path forward**: Admit the provenance issue, create paper-compliant implementation, regenerate all results with full transparency about what changed and why.
