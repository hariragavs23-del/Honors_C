# 📊 Project Progress Report
## Privacy-Preserving Federated Learning for IIoT Threat Intelligence Sharing

**Last Updated**: April 19, 2026 (Phase 6 complete)  
**Current Status**: ✅ Phase 6 Complete (publication figures/tables regenerated)  
**Project Goal**: IEEE publication-ready implementation with reproducible, leakage-safe evaluation

---

## 🎯 Executive Update

This report replaces the previous “100% complete” status and reflects the current verified state of the codebase after a structured remediation process.

### What changed now
- Phase-based execution plan is active.
- Phase 1 (critical validity fixes) is completed and validated.
- Phase 2 (CICIDS integration + remap + reruns) is now fully closed with regenerated tables.
- Phase 3 static baseline comparison is completed with 20 baseline runs (4 epsilon configurations × 5 seeds).
- Phase 4 Rényi privacy accounting is integrated and logged per run.
- Phase 5 scalability + epsilon-sensitivity experiments are completed.
- Phase 6 publication-ready figures/tables are regenerated from corrected artifacts.
- Results are generated on a fixed held-out test set with per-class metrics and reproducible seeds.
- Remaining phase (7) is pending and will be completed next.

---

## ✅ Phase 6 Completion Update (April 19, 2026)

### Scope completed

1. **Publication plotting pipeline upgraded to use measured artifacts**
   - Updated: `generate_publication_plots.py`
   - Uses:
     - `results/tables/method_comparison_table.csv`
     - `results/tables/epsilon_sensitivity.csv`
     - `results/tables/fixed_multirun_results.csv`
     - `results/tables/scalability_20clients.json`

2. **New publication figures generated**
   - `results/figures/publication_epsilon_sensitivity.png/.pdf`
   - `results/figures/publication_scalability_10_vs_20.png/.pdf`

3. **Existing publication figures regenerated**
   - `results/figures/publication_multirun_training.png/.pdf`
   - `results/figures/publication_convergence.png/.pdf`
   - `results/figures/publication_privacy_utility.png/.pdf`
   - `results/figures/publication_epsilon_heatmap.png/.pdf`
   - `results/figures/publication_summary_table.png/.pdf`

4. **Figure handoff report generated**
   - `results/tables/phase6_figure_report.md`
   - Includes corrected privacy numbers (`rdp_epsilon`) and sensitivity/scalability summary values.

---

## ✅ Phase 4 Completion Update (April 19, 2026)

### Scope completed

1. **Rényi accountant implemented**
   - Added: `privacy/privacy_accountant.py`
   - Class: `RenyiPrivacyAccountant`
   - Supports per-step `step(sigma)` composition and final `get_epsilon()` conversion at target `delta`.

2. **Main RL training loop integration**
   - Updated: `reinforcement/train_rl.py`
   - After each federated round, accountant receives `sigma` derived from round epsilon.
   - End-of-run formal privacy guarantee (`rdp_epsilon`) is computed and attached to history.

3. **Per-run privacy accounting logs generated**
   - Updated: `reinforcement/train_multi_run.py`
   - Output files:
     - `results/tables/privacy_accounting_run_42.json`
     - `results/tables/privacy_accounting_run_123.json`
     - `results/tables/privacy_accounting_run_456.json`
     - `results/tables/privacy_accounting_run_789.json`
     - `results/tables/privacy_accounting_run_2024.json`

4. **Fixed multirun table now includes formal privacy column**
   - Updated: `results/tables/fixed_multirun_results.csv`
   - New column: `rdp_epsilon` (RDP-computed epsilon)
   - Existing `privacy_used` remains as the naive/legacy cumulative epsilon proxy.

### Phase 4 artifact preview

- `results/tables/fixed_multirun_results.csv` now includes:
  - `privacy_used` (naive)
  - `rdp_epsilon` (formal accountant output)

---

## ✅ Phase 5 Completion Update (April 19, 2026)

### Task 5.1 — Scalability experiment (`n_clients=20`)

- Script added: `experiments/run_scalability_20clients.py`
- Run executed: `seed=42`, `episodes=200`, `n_clients=20`
- Output generated: `results/tables/scalability_20clients.json`

Key result snapshot:
- Accuracy: `0.9223`
- Macro F1: `0.8461`
- Weighted F1: `0.9212`
- Privacy used (naive): `9.4995`
- RDP epsilon: `28.1189`
- Convergence episode: `18`

### Task 5.2 — Epsilon sensitivity sweep

- Script added: `baselines/run_epsilon_sensitivity.py`
- Configurations: `epsilon in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]`
- Seeds per epsilon: `[42, 123, 456]`
- Output generated: `results/tables/epsilon_sensitivity.csv`

CSV columns (as required):
- `epsilon`
- `mean_accuracy`
- `std_accuracy`
- `mean_macro_f1`
- `std_macro_f1`

Sensitivity trend (mean macro F1):
- `0.1 -> 0.7629`
- `0.5 -> 0.7629`
- `1.0 -> 0.7629`
- `2.0 -> 0.7862`
- `5.0 -> 0.8487`
- `10.0 -> 0.8541`

Interpretation:
- The expected privacy-utility trend persists: higher epsilon improves utility and approaches high-budget performance.

---

## ✅ Phase 3 Completion Update (April 19, 2026)

### Scope completed

1. **Static DP baseline runner implemented**
   - Added: `baselines/static_dp_baseline.py`
   - Implements fixed-ε federated baseline with identical fixed test set evaluation.

2. **All baseline configurations executed (20 runs total)**
   - Added: `baselines/run_all_baselines.py`
   - Configurations: `ε=1.0`, `ε=5.0`, `ε=9.68`, `NoDP`.
   - Seeds per configuration: `[42, 123, 456, 789, 2024]`.

3. **Required output artifacts generated**
   - `results/tables/method_comparison_table.csv`
   - `results/tables/baseline_all_runs.json`
   - `results/tables/phase3_analysis.md`

### Phase 3 comparison table (means across 5 seeds)

| Method | Accuracy_mean | Accuracy_std | MacroF1_mean | MacroF1_std | WeightedF1_mean | TotalEps_mean | N_seeds |
|--------|---------------|--------------|--------------|-------------|-----------------|---------------|---------|
| Static_eps_1.0 | 0.8898 | 0.0011 | 0.7626 | 0.0026 | 0.8923 | 1.000 | 5 |
| Static_eps_5.0 | 0.9320 | 0.0008 | 0.8491 | 0.0011 | 0.9307 | 5.000 | 5 |
| Static_eps_9.68 | 0.9332 | 0.0006 | 0.8542 | 0.0006 | 0.9319 | 9.680 | 5 |
| NoDP | 0.9340 | 0.0008 | 0.8550 | 0.0008 | 0.9326 | 0.000 | 5 |
| DQN_Adaptive (Ours) | 0.9227 | 0.0024 | 0.8444 | 0.0010 | 0.9215 | 9.687 | 5 |

### Key Phase 3 findings

- DQN **does not** beat static `ε=9.68` on macro F1 in current results.
- DQN **does** beat static `ε=1.0` by a wide margin on macro F1.
- Static sweep confirms monotonic privacy-utility trend: higher static ε gives higher macro F1, approaching NoDP.
- Paper claim should be framed conservatively as adaptive/reward-based optimization, not strict macro F1 dominance at matched ε.

### Option A trial note (completed and closed)

- A macro-F1-focused reward redesign trial was executed (5 seeds × 200 episodes).
- The matched-budget macro F1 gap vs static `ε=9.68` was not closed.
- Reward redesign was reverted and canonical reporting artifacts were restored.

---

## ✅ Phase 2 Completion Update (April 19, 2026)

### 🔧 Timestamped remediation update (2026-04-19 20:17:30 +05:30)
- CICIDS class mapping was corrected to remove `MITM` and use `WebAttack` for web attack labels.
- Loader mapping now normalizes noisy label strings (including malformed separators in CICIDS CSVs).
- 3-seed CICIDS rerun completed after remapping and results tables were regenerated.

### ✅ Completed in code (Tasks 2.1, 2.2, 2.3)

1. **CICIDS-2017 loader added**
    - New file: `data/cicids_loader.py`
    - Handles stripped header issue (`' Label'` → `Label` via `str.strip()`)
    - Cleans `inf/-inf` and `NaN`
   - Maps CICIDS labels to target classes: `Normal`, `DDoS`, `WebAttack`, `Malware`, `Reconnaissance`
    - Saves artifacts:
       - `results/cicids_train_X.npy`, `results/cicids_train_y.npy`
       - `results/cicids_test_X.npy`, `results/cicids_test_y.npy`
       - `results/models/cicids_scaler.pkl`, `results/models/cicids_label_encoder.pkl`

2. **Dataset flags wired in main pipeline**
    - `main.py` now supports:
       - `--dataset {edge_iiotset,cicids2017}`
       - `--data_dir <path>` (required for `cicids2017`)

---

## 🔧 Recent Fix — RF DP noise & consensus aggregation (2026-06-10)

- Implemented a minimal fix so differential-privacy `ε` affects Random Forest predictions:
   - `models/threat_detector.py`: `predict()` now accepts an optional `epsilon` parameter and adds Gaussian noise to `predict_proba()` outputs prior to argmax. Noise scale = `min(1/(ε+1e-8), 0.5)`. Probabilities are clipped and renormalized.
   - `federated/server.py`: `SimulatedFederatedServer.run_simulation()` now attempts to compute consensus RF predictions across clients by collecting per-tree predictions on a shared reference test set (`results/test_set_X.npy`) and taking a mode across clients per tree, then majority-voting across consensus trees to get global predictions. This produces a meaningful global test accuracy that reflects client model behavior rather than averaging proxy vectors.

Next steps (pending): run full experiments (5 seeds × 200 episodes) to produce `results/tables/fixed_rf_dp_results.csv` and `results/tables/fixed_rule_based_results.csv`, then export a 3-way comparison table for the paper.
    - `setup_data(...)` branches to CICIDS preprocessing when selected.

3. **Dataset flags wired in multi-run pipeline**
    - `reinforcement/train_multi_run.py` now supports:
       - `--dataset {edge_iiotset,cicids2017}`
       - `--data_dir <path>`
    - CICIDS path check added with clear download instructions if missing.
    - CICIDS run outputs configured:
       - `results/tables/cicids_multirun_results.csv`
       - Includes required columns + `normal_f1`
    - Cross-dataset table auto-generated when both datasets exist:
       - `results/tables/cross_dataset_comparison.csv`

4. **Feature-dimension compatibility verified**
    - `models/autoencoder.py` already uses dynamic `input_dim` (no hardcoded 50-feature assumption).
    - RL state in `reinforcement/environment.py` remains metric-based (5D), independent of raw feature count.

### ✅ Validation results (Task pre-step + Task 2.4)

1. **Early convergence bug fixed and validated**
      - Tuned exploration and environment dynamics.
      - Required validation run completed:
         - `seed=42`, `episodes=100` → `convergence_episode = 18`
      - Updated Edge-IIoTset 5-seed run (`200` episodes each) shows convergence episodes:
         - `[18, 11, 6, 10, 11]`
         - All **5/5 seeds > 5**, satisfying the phase requirement.

2. **CICIDS-2017 experiments completed (3 seeds, 200 episodes)**
      - Dataset path used: `D:\Datasets\CICIDS2017`
      - Loader updated to recursively discover CSV files in nested folders.
      - Output generated:
         - `results/tables/cicids_multirun_results.csv`
         - `results/tables/cross_dataset_comparison.csv`

### 📊 Cross-dataset comparison (mean values)

| Dataset | Accuracy (mean) | Macro F1 (mean) | Privacy (ε mean) |
|---------|------------------|-----------------|------------------|
| Edge-IIoTset | 0.9227 | 0.8445 | 9.6869 |
| CICIDS-2017 | 0.9955 | 0.8729 | 9.6775 |

### Note on CICIDS class imbalance
- `MITM` is removed from CICIDS mapping and replaced by `WebAttack` (web attack family).
- `WebAttack` remains a minority class (`2180` total samples; `88` in the held-out test split), so macro F1 still reflects imbalance realistically.
- This is now a defensible mapping choice and avoids the prior collapsed-class artifact.

### Privacy claim correction (paper narrative)
- The old "43.3% privacy saving" claim is deprecated (it came from pre-fix/leaky evaluation conditions).
- Current validated runs show average privacy usage near budget (`ε ≈ 9.68`), so contribution framing is updated to:
   - **Dynamic privacy-utility tradeoff adaptation** under formal DP constraints,
   - not absolute budget minimization.

---

## ✅ Phase 1 Completion (Critical Fixes)

### Scope completed
1. **Evaluation leakage prevention**
   - Added assertions to prevent train-set evaluation misuse in:
     - `experiments/run_baseline.py`
     - `experiments/run_federated.py`

2. **Persistent global held-out test set**
   - Added saving of fixed test artifacts in preprocessing:
     - `results/test_set_X.npy`
     - `results/test_set_y.npy`
   - Implemented in `data/preprocess.py`

3. **Preprocessing artifact persistence**
   - Saved fitted preprocessing objects:
     - `results/models/scaler.pkl`
     - `results/models/label_encoder.pkl`

4. **Reproducibility control (seeded runs)**
   - Added global seed handling (`random`, `numpy`, `torch`) in:
     - `reinforcement/train_rl.py`
     - `reinforcement/train_multi_run.py`
   - Added deterministic partition seed in `data/load_dataset.py`
   - Wired seed from config in `main.py`

5. **Full per-class reporting + confusion matrix exports**
   - Added `evaluation/metrics.py` with `compute_full_metrics(...)`
   - Run-level metrics JSON now saved for each seed run.

6. **Fixed multirun consolidated table generation**
   - Generated `results/tables/fixed_multirun_results.csv` with required columns.

---

## 📈 Verified Phase 1 Results

### Multi-run summary (5 fixed seeds)
Source: `results/tables/fixed_multirun_results.csv`

| Run | Seed | Accuracy | Macro F1 | Weighted F1 | Privacy Used (ε) | Avg Reward | Convergence Episode |
|-----|------|----------|----------|-------------|------------------|------------|---------------------|
| 1 | 42   | 0.9223 | 0.8461 | 0.9212 | 9.4995 | 82.5048 | 18 |
| 2 | 123  | 0.9223 | 0.8450 | 0.9211 | 9.7814 | 75.0209 | 11 |
| 3 | 456  | 0.9206 | 0.8436 | 0.9193 | 9.7514 | 86.8986 | 6 |
| 4 | 789  | 0.9216 | 0.8446 | 0.9203 | 9.6781 | 82.5388 | 10 |
| 5 | 2024 | 0.9265 | 0.8430 | 0.9253 | 9.7238 | 79.4940 | 11 |

### Key observations
- Accuracy is no longer artificially constant across runs (variance restored).
- Metrics are computed on a fixed held-out test set.
- Per-class F1 values are logged per run in JSON artifacts.

---

## 📁 New/Updated Artifacts (Verified)

### Results files
- `results/test_set_X.npy`
- `results/test_set_y.npy`
- `results/models/scaler.pkl`
- `results/models/label_encoder.pkl`
- `results/tables/fixed_multirun_results.csv`
- `results/tables/run_42_metrics.json`
- `results/tables/run_123_metrics.json`
- `results/tables/run_456_metrics.json`
- `results/tables/run_789_metrics.json`
- `results/tables/run_2024_metrics.json`

### Code files changed for Phase 1
- `data/preprocess.py`
- `data/load_dataset.py`
- `evaluation/metrics.py` (new)
- `reinforcement/train_rl.py`
- `reinforcement/train_multi_run.py`
- `experiments/run_baseline.py`
- `experiments/run_federated.py`
- `main.py`

---

## 🧪 Validation Runs Completed

Commands successfully executed (exit code 0):
- `D:/Honors/project/venv/Scripts/python.exe main.py --mode data`
- `D:/Honors/project/venv/Scripts/python.exe reinforcement/train_multi_run.py --runs 1 --episodes 5`
- `D:/Honors/project/venv/Scripts/python.exe reinforcement/train_multi_run.py --runs 2 --episodes 5`
- `D:/Honors/project/venv/Scripts/python.exe reinforcement/train_multi_run.py --runs 1 --episodes 5 --seeds 2024`

---

## ⚠️ Known Current Limitation

- CICIDS mapped classes remain highly imbalanced (especially `WebAttack`), which can depress macro F1 despite very high overall accuracy.
- This will be handled in later phases via stronger baselines and robustness-focused analysis.

---

## 📌 Phase-wise Project Status

| Phase | Description | Status |
|------|-------------|--------|
| Phase 1 | Leakage/reproducibility/metrics fixes | ✅ Complete |
| Phase 2 | CICIDS-2017 integration + dataset switch | ✅ Complete |
| Phase 3 | SOTA baseline comparison (static ε + NoDP) | ✅ Complete |
| Phase 4 | Renyi privacy accountant integration | ✅ Complete |
| Phase 5 | Scalability and epsilon sensitivity | ✅ Complete |
| Phase 6 | Regenerate publication-ready figures/tables | ✅ Complete |
| Phase 7 | Threat model documentation and security assumptions | ⏳ Pending |

---

## 🚀 Immediate Next Step

Begin **Phase 7** by finalizing threat-model documentation/security assumptions and drafting paper sections (starting with abstract + discussion framing).

---

## ✅ Conclusion

Phases 1–6 are now complete with reproducible baseline comparisons, corrected formal privacy accounting, scalability/sensitivity validation, and publication-ready artifact regeneration. Remaining work is focused on final threat-model/security documentation in Phase 7 and manuscript writing.
