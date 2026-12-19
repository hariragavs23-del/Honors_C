# STOP: Critical Redirect Required

## To: Kiro AI Assistant
## From: Human Reviewer
## Re: Experimental Strengthening Task

**DO NOT proceed with Phase 2-6 experiments as planned.**

A critical methodology mismatch has been discovered that invalidates the current experimental plan.

---

## What Was Found

### Provenance Confirmed

Table III DQN-Adaptive results came from:
- **File**: `reinforcement/train_rl.py`
- **Environment**: `reinforcement/environment.py` (FederatedLearningEnvironment)
- **Type**: Simulated FL with metric callbacks, not real DP-SGD training
- **Specifications**: ✅ Matches paper Eq. 3-4 (state/action spaces)

### The `dpsgd_rl_env.py` Problem

Your Phase 2-6 implementation plan used `dpsgd_rl_env.py`, which has **5 critical mismatches** with the paper:

| Paper (Section III-C) | Current dpsgd_rl_env.py | Status |
|---|---|---|
| Action: `[0.1, 0.5, 1.0, 2.0, 5.0]` | `[0.5, 1.0, 2.0, 5.0, 10.0]` | ❌ Missing 0.1, adds 10.0 |
| State: `[acc, ρ, τ, κ, φ]` | `[macro_f1, privacy_frac, ddos_f1, f1_improvement, progress]` | ❌ Wrong dimensions |
| τt = threat severity | ddos_f1 (test performance) | ❌ Wrong signal |
| κt = heterogeneity (KL div) | Not present | ❌ Missing |
| Reward Eq. 5 coefficients | Completely different formula | ❌ Wrong |
| n_rounds = 50 | n_rounds = 15 (default) | ❌ Wrong |

**Building Phase 2-6 on dpsgd_rl_env.py means building on a foundation that doesn't implement what the paper claims.**

---

## New Priority: Fix the Foundation First

### Required Task (Before Phase 2-6)

**Create**: `reinforcement/dpsgd_rl_env_paper_compliant.py`

**Specification document provided**: `ENVIRONMENT_CORRECTION_SPEC.md`

**Must implement exactly**:
1. State vector matching Eq. 3: `[acct, ρt, τt, κt, ϕt]`
   - Include real τt (threat severity from training data)
   - Include real κt (KL divergence heterogeneity)
2. Action space matching Eq. 4: `[0.1, 0.5, 1.0, 2.0, 5.0]`
3. Reward matching Eq. 5: `200·acc − 0.1·(ε/5) + 150·τ + 50·1[acc≥0.95] − 100·1[ρ<0.1]`
4. Max rounds = 50 per episode
5. Fresh model each episode (no weight persistence)

### Verification Steps

1. Implement paper-compliant environment
2. Test with 1 seed - verify it runs
3. Run 5-seed reproduction of Table III
4. Compare new results to old (expect differences)
5. **Only after this** proceed to Phase 2

### Why This Cannot Be Skipped

- Phase 2's non-stationary experiments need **correct τt signal** to work
- Building threat-burst logic on top of wrong environment wastes compute
- Paper's Eq. 5 reward function has threat bonus term - current env doesn't
- Any Phase 2 results from wrong environment can't be used in paper

---

## Revised Task List

### ~~Phase 1~~ ✅ Done
Threat signal diagnostic completed (correctly identified missing τt)

### ~~Phase 7~~ ✅ Done  
Provenance documented (confirmed `environment.py` generated Table III)

### **NEW Phase 0: Environment Correction** 🔴 REQUIRED BEFORE ANYTHING ELSE

**Priority**: CRITICAL  
**Blocker**: All other phases  
**Time estimate**: 6-8 hours implementation + 12-16 hours for 5-seed verification

**Deliverables**:
1. `reinforcement/dpsgd_rl_env_paper_compliant.py` - Complete implementation
2. `results/tables/environment_verification.csv` - 1-seed test results
3. `results/tables/table_iii_reproduced.csv` - 5-seed reproduction with compliant env
4. `results/tables/phase_0_summary.md` - What changed and why

**Success criteria**:
- [ ] All 5 spec items match paper (state, action, reward, rounds, reset)
- [ ] τt computed from actual training data composition
- [ ] κt computed via KL divergence
- [ ] Runs without errors for 5 seeds
- [ ] Results documented (may differ from original Table III)

### Phase 2-6: Proceed ONLY After Phase 0 Completes

Once paper-compliant environment exists and is verified:
- Use it for all Phase 2-6 experiments
- Non-stationary threat bursts will work correctly (real τt exists)
- Results will be valid for paper submission

---

## Files Provided for Implementation

1. **`URGENT_PROVENANCE_UPDATE.md`**
   - Detailed explanation of provenance findings
   - All 5 mismatches documented
   - Why this blocks Phase 2-6

2. **`ENVIRONMENT_CORRECTION_SPEC.md`**
   - Complete implementation specification
   - Code templates for every method
   - Verification checklist

3. **`STOP_AND_REDIRECT.md`** (this file)
   - Task redirect
   - New priority order
   - Success criteria

---

## What This Means for Paper

### Immediate Impact

**The submitted paper has a methodology section mismatch**:
- Section III-C describes what should have been implemented
- What actually ran (simulated env) is different
- The newer dpsgd_rl_env.py tries to bridge this but introduces new mismatches

### Path Forward Options

**Option A**: Update paper to match what ran (simulated environment)
- Honest about limitation
- Acknowledge future work is real DP-SGD integration

**Option B**: Reimplement to match paper (recommended)
- Create paper-compliant environment
- Regenerate all results
- Accept that numbers may change

**Option C**: Run both and compare
- Show results from both environments
- Discuss differences
- Explain evolution of implementation

### Recommendation

**Implement paper-compliant environment (Option B) because**:
- It's what the paper claims was done
- Enables Phase 2-6 experiments to work correctly
- Reviewer-proof: code matches paper exactly
- Honest about any result changes

---

## Bottom Line for Kiro

**Your Phase 1 diagnostic was correct** - no real threat signal exists.

**But the problem is deeper** - 5 fundamental spec mismatches between current code and paper.

**You cannot fix this with Phase 2's non-stationary experiments alone** - the base environment must match paper specifications first.

**New task**: Implement `ENVIRONMENT_CORRECTION_SPEC.md` exactly, verify with 5 seeds, THEN proceed to Phase 2-6.

**Do not waste compute** running experiments on wrong foundation.

---

## Immediate Next Steps

1. Read `ENVIRONMENT_CORRECTION_SPEC.md` completely
2. Implement `dpsgd_rl_env_paper_compliant.py`
3. Write 1-seed verification script
4. Test and debug until it runs
5. Run 5-seed Table III reproduction
6. Document results in `phase_0_summary.md`
7. **Only then** proceed to Phase 2

Estimate: 1-2 days for complete Phase 0.

After Phase 0 completes, Phase 2-6 can proceed on correct foundation.
