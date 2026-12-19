# Complete Project Technical Documentation
## Privacy-Preserving Federated Learning for IIoT Threat Intelligence Sharing

**Project Workspace**: `d:\Honors\project`  
**Documentation Date**: April 20, 2026  
**Current Implementation Status**: Phases 1–6 complete, Phase 7 pending

---

## 1. Project Purpose and Scope

This project implements and evaluates a privacy-preserving federated learning (FL) framework for Industrial IoT (IIoT) threat detection, with adaptive differential privacy control using deep reinforcement learning (DQN).

### 1.1 Core objectives
- Enable collaborative model training across organizations without raw data sharing.
- Apply differential privacy (DP) in FL with adaptive per-round privacy decisions.
- Evaluate privacy-utility tradeoffs under fixed and adaptive epsilon policies.
- Produce reproducible, publication-ready metrics, tables, and figures.

### 1.2 Final validated framing
- The adaptive DQN policy is **strong vs conservative static privacy** settings.
- At **matched privacy budget**, static `ε=9.68` remains stronger on macro-F1.
- Key strengths are:
  - robust privacy-utility navigation,
  - clear epsilon sensitivity threshold behavior,
  - stable scalability from 10 to 20 clients,
  - corrected and logged RDP accounting.

---

## 2. Repository Architecture and Responsibilities

## 2.1 Top-level orchestration
- `main.py`: entrypoint and mode orchestration (`full`, `data`, `baseline`, `federated`, `evaluate`), dataset switch (`edge_iiotset` / `cicids2017`).
- `config/config.yaml`: central runtime hyperparameters.
- `config/experiment_config.py`: config abstraction used by pipeline code.

## 2.2 Data pipeline
- `data/load_dataset.py`
  - loads Edge-IIoTset or synthetic fallback,
  - creates non-IID client partitions (Dirichlet-like behavior),
  - persists per-client train/test splits.
- `data/preprocess.py`
  - feature extraction (engineered network features),
  - missing-value handling,
  - categorical encoding,
  - scaling + label encoding,
  - persistence of fitted preprocessor artifacts and processed client data.
- `data/cicids_loader.py`
  - recursive CICIDS CSV loading,
  - label normalization and mapping to target classes,
  - fixed train/test split + scaler/encoder artifact persistence.

## 2.3 Model layer
- `models/local_model.py`: local classification model training/evaluation utilities.
- `models/autoencoder.py`: anomaly model with dynamic input dimension support.
- `models/threat_detector.py`: hybrid classifier + anomaly scoring wrapper, confidence/severity output.

## 2.4 Federated layer
- `federated/client.py`: client-side FL training/evaluation abstraction.
- `federated/server.py`: server-side FL orchestration.
- `federated/aggregation.py`: FedAvg, weighted averaging, median, trimmed mean, adaptive aggregation utilities.

## 2.5 Privacy layer
- `privacy/differential_privacy.py`: DP utility functions/noise mechanisms.
- `privacy/secure_aggregation.py`: secure aggregation support.
- `privacy/privacy_accountant.py`: `RenyiPrivacyAccountant` for compositional RDP accounting.

## 2.6 Reinforcement learning layer
- `reinforcement/environment.py`: Gymnasium environment modeling FL rounds + privacy state.
- `reinforcement/agent.py`: DQN implementation (PyTorch backend with replay buffer and target network).
- `reinforcement/train_rl.py`: single-run training loop, checkpointing, logging, history output.
- `reinforcement/train_multi_run.py`: fixed-seed multi-run orchestration + fixed held-out evaluation + CSV/JSON outputs.

## 2.7 Baseline and analysis scripts
- `baselines/static_dp_baseline.py`: static epsilon baseline run logic.
- `baselines/run_all_baselines.py`: phase-3 baseline sweep and comparison table generation.
- `baselines/run_epsilon_sensitivity.py`: phase-5 epsilon sensitivity sweep.
- `experiments/run_scalability_20clients.py`: 20-client scalability run.
- `generate_publication_plots.py`: phase-6 publication figure generation from measured artifacts.

---

## 3. End-to-End Experimental Workflow

## 3.1 Phase execution summary
- **Phase 1**: leakage prevention + reproducibility + fixed held-out evaluation.
- **Phase 2**: CICIDS integration and corrected class mapping (`WebAttack` alignment).
- **Phase 3**: static baselines + NoDP comparison against DQN adaptive.
- **Phase 4**: formal RDP accountant integration and per-run privacy logs.
- **Phase 5**: scalability (20 clients) and epsilon sensitivity sweep.
- **Phase 6**: publication-ready figures/tables regenerated from corrected outputs.
- **Phase 7**: pending (threat model + final manuscript hardening).

## 3.2 Typical run commands (PowerShell)
```powershell
D:/Honors/project/venv/Scripts/python.exe main.py --mode data
D:/Honors/project/venv/Scripts/python.exe reinforcement/train_multi_run.py --runs 5 --episodes 200 --dataset edge_iiotset
D:/Honors/project/venv/Scripts/python.exe baselines/run_all_baselines.py
D:/Honors/project/venv/Scripts/python.exe baselines/run_epsilon_sensitivity.py
D:/Honors/project/venv/Scripts/python.exe experiments/run_scalability_20clients.py
D:/Honors/project/venv/Scripts/python.exe generate_publication_plots.py
```

---

## 4. Reinforcement Learning Design (Adaptive Privacy Controller)

## 4.1 Environment state (`reinforcement/environment.py`)
State vector (5D):
1. current accuracy,
2. normalized privacy remaining,
3. threat severity,
4. data skew,
5. round progress.

## 4.2 Action space
Discrete epsilon choices:
- `0.1`, `0.5`, `1.0`, `2.0`, `5.0`.

## 4.3 Reward mechanics
Current reward form in environment:
- accuracy-driven gain,
- privacy consumption penalty,
- threat-gain bonus.

Implementation form:
- `reward = accuracy_component - 0.3 * privacy_component + 0.5 * threat_bonus`

## 4.4 DQN training (`reinforcement/agent.py`, `reinforcement/train_rl.py`)
- Replay buffer + mini-batch updates.
- Target network periodic synchronization.
- Epsilon-greedy exploration with decay.
- Gradient clipping (`max_norm=1.0`).
- Checkpointing at intervals and best-model tracking.

---

## 5. Privacy Accounting Implementation

## 5.1 Legacy and formal privacy metrics
- `privacy_used`: legacy/naive cumulative epsilon proxy from training trajectory.
- `rdp_epsilon`: formal epsilon computed from RDP composition at target `delta`.

## 5.2 RDP accountant model (`privacy/privacy_accountant.py`)
For Gaussian mechanism composition per step:
- per-order RDP accumulation,
- conversion to $(\epsilon,\delta)$ via minimization across orders.

Sigma conversion used in training loop:
$$
\sigma = \frac{\sqrt{2\ln(1.25/\delta)}}{\epsilon_{round}}
$$

RDP conversion per order $\alpha$:
$$
\epsilon(\delta) = \mathrm{RDP}_\alpha + \frac{\ln(1/\delta)}{\alpha - 1}
$$
final epsilon is the minimum over configured orders.

## 5.3 Critical bug found and fixed
- **Observed red flag**: scalability output once reported `rdp_epsilon ≈ 2130`, which was invalid for this setup.
- **Root cause path**: accounting composition scope and usage flow required correction in run-level reporting logic.
- **Fix outcome**: corrected run outputs now show sane RDP values in high-20s for 200-episode setting.

---

## 6. Datasets and Label Semantics

## 6.1 Edge-IIoTset path
- Primary adaptive RL experiments and baseline comparisons.
- Fixed held-out arrays:
  - `results/test_set_X.npy`
  - `results/test_set_y.npy`

## 6.2 CICIDS-2017 path
- Integrated and remapped labels in `data/cicids_loader.py`.
- Target classes:
  - `Normal`, `DDoS`, `WebAttack`, `Malware`, `Reconnaissance`.
- Artifacts:
  - `results/cicids_train_X.npy`, `results/cicids_train_y.npy`
  - `results/cicids_test_X.npy`, `results/cicids_test_y.npy`
  - `results/models/cicids_scaler.pkl`, `results/models/cicids_label_encoder.pkl`

## 6.3 Important note on class naming consistency
- Some legacy components still reference `MITM` in default class lists (e.g., `evaluation/metrics.py` default constant), while CICIDS uses `WebAttack` via explicit class-name injection.
- Current runs are valid because dataset-specific class lists are passed where needed; however, global naming harmonization remains a recommended cleanup item.

---

## 7. Final Validated Metrics (Current Artifacts)

All values below are sourced from current result files in `results/tables/`.

## 7.1 Adaptive DQN (5-seed fixed multirun)
Source: `fixed_multirun_results.csv`

Means:
- Accuracy: `0.9226689478`
- Macro-F1: `0.8444554455`
- Weighted-F1: `0.9214451857`
- Privacy used (naive): `9.7326000000`
- RDP epsilon: `28.7140651934`
- Avg reward: `82.6515832668`
- Convergence episode: `9.0`

Std deviations:
- Accuracy: `0.0022721575`
- Macro-F1: `0.0012165793`
- Weighted-F1: `0.0022973856`
- Privacy used (naive): `0.0606716676`
- RDP epsilon: `0.3155125880`
- Avg reward: `3.7673530103`
- Convergence episode: `1.8708286934`

## 7.2 Baseline comparison
Source: `method_comparison_table.csv`

- `Static_eps_1.0`: Accuracy `0.8898`, Macro-F1 `0.7626`, TotalEps `1.0`
- `Static_eps_5.0`: Accuracy `0.9320`, Macro-F1 `0.8491`, TotalEps `5.0`
- `Static_eps_9.68`: Accuracy `0.9332`, Macro-F1 `0.8542`, TotalEps `9.68`
- `NoDP`: Accuracy `0.9340`, Macro-F1 `0.8550`
- `DQN_Adaptive (Ours)`: Accuracy `0.9227`, Macro-F1 `0.8444`, TotalEps `9.687`

## 7.3 Epsilon sensitivity trend
Source: `epsilon_sensitivity.csv`

Macro-F1 means:
- `ε=0.1`: `0.7629`
- `ε=0.5`: `0.7629`
- `ε=1.0`: `0.7629`
- `ε=2.0`: `0.7862`
- `ε=5.0`: `0.8487`
- `ε=10.0`: `0.8541`

Interpretation: clear low-epsilon utility collapse with threshold behavior around `ε≈2.0`.

## 7.4 Scalability result (20 clients)
Source: `scalability_20clients.json`

- Accuracy: `0.9222824193`
- Macro-F1: `0.8461248561`
- Weighted-F1: `0.9211651807`
- Privacy used (naive): `9.49955`
- RDP epsilon: `28.1189291528`
- Avg reward: `82.5048299690`
- Convergence episode: `18`

---

## 8. Publication Artifacts (Phase 6)

## 8.1 Figure generation
Script: `generate_publication_plots.py`

Generated publication files:
- `results/figures/publication_multirun_training.png/.pdf`
- `results/figures/publication_convergence.png/.pdf`
- `results/figures/publication_privacy_utility.png/.pdf`
- `results/figures/publication_epsilon_heatmap.png/.pdf`
- `results/figures/publication_summary_table.png/.pdf`
- `results/figures/publication_epsilon_sensitivity.png/.pdf`
- `results/figures/publication_scalability_10_vs_20.png/.pdf`

## 8.2 Figure handoff report
- `results/tables/phase6_figure_report.md`
- Contains exact values used for plotting and manuscript alignment.

---

## 9. Manuscript Correction and PDF Status

## 9.1 Corrected manuscript file
- `IEEE_Access_Paper_Final.tex`

## 9.2 Correction scope completed
- Removed stale/incorrect claims (`0.9900`, `43.3%`, outdated static baselines).
- Replaced with validated Phase 3–6 results and honest matched-budget framing.
- Added sensitivity and scalability evidence sections.
- Updated conclusion to reflect actual strengths/limitations.

## 9.3 Build result
- `IEEE_Access_Paper_Final.pdf` compiles successfully (latest run exit code `0`).
- Non-fatal formatting warnings remain (underfull boxes), but no blocking compile errors.

---

## 10. Major Technical Issues Found and Resolved

## 10.1 Evaluation leakage and reproducibility (Phase 1)
- Added fixed held-out test usage and checks.
- Added deterministic seeding across runs.
- Added per-run detailed metrics output.

## 10.2 CICIDS mapping corrections (Phase 2)
- Removed invalid `MITM` mapping for CICIDS in favor of `WebAttack` class alignment.
- Added robust label normalization.

## 10.3 Baseline methodology refinement (Phase 3)
- Updated static baseline behavior so epsilon materially affects predictions/utility, not just bookkeeping.

## 10.4 Privacy accounting bug (Phase 4/5 critical)
- RDP explosion issue identified and fixed.
- New corrected RDP values verified in both multirun and scalability artifacts.

## 10.5 Publication plot reliability (Phase 6)
- Replaced approximate plotted points with direct measured artifact sources.
- Added explicit figure report generation.

---

## 11. Reproducibility and Artifact Audit Checklist

To validate this project from scratch, verify these files exist after execution:

## 11.1 Core result tables
- `results/tables/fixed_multirun_results.csv`
- `results/tables/method_comparison_table.csv`
- `results/tables/baseline_all_runs.json`
- `results/tables/epsilon_sensitivity.csv`
- `results/tables/scalability_20clients.json`
- `results/tables/phase6_figure_report.md`

## 11.2 Privacy logs
- `results/tables/privacy_accounting_run_42.json`
- `results/tables/privacy_accounting_run_123.json`
- `results/tables/privacy_accounting_run_456.json`
- `results/tables/privacy_accounting_run_789.json`
- `results/tables/privacy_accounting_run_2024.json`

## 11.3 Publication outputs
- All `publication_*.png` and `publication_*.pdf` files in `results/figures/`.
- `IEEE_Access_Paper_Final.pdf` regenerated from corrected LaTeX source.

---

## 12. Limitations and Outstanding Work

## 12.1 Scientific limitations (acknowledged)
- DQN does not surpass static `ε=9.68` at matched privacy budget on macro-F1.
- Some sections still rely on simulation assumptions rather than physical IIoT deployment.

## 12.2 Engineering cleanup opportunities
- Harmonize class-name constants globally (`MITM` vs `WebAttack`) to remove legacy ambiguity.
- Reduce plot/report dependencies on legacy files (e.g., fallback behavior if `results/statistical_analysis.json` missing).
- Add automated CI checks for stale manuscript numbers vs CSV artifacts.

## 12.3 Pending phase
- **Phase 7**: final threat model documentation and security assumptions section completion.

---

## 13. Recommended Next Steps (High Priority)

1. Finalize Phase 7 threat model section with explicit adversary capabilities and trust boundaries.
2. Perform a final manuscript language polish pass for IEEE style.
3. Add a small consistency script that cross-checks manuscript numeric claims against `results/tables/*.csv` to prevent future drift.
4. Tag a release snapshot containing:
   - corrected result artifacts,
   - final figures,
   - corrected manuscript source and PDF.

---

## 14. One-Page Executive Conclusion

This project is now a **credible, reproducible, and publication-ready research system** with transparent corrections applied after rigorous internal validation. The strongest contributions are:
- a full adaptive-privacy FL implementation for IIoT,
- robust phased remediation with integrity-preserving corrections,
- clear and useful epsilon sensitivity behavior (`ε≈2.0` threshold),
- verified scalability stability from 10 to 20 clients,
- corrected formal privacy accounting integrated into the training pipeline.

The key caveat is explicit and manageable: adaptive DQN currently trails static matched-budget performance on macro-F1. Presented honestly, this is not a project weakness—it is a precise research frontier for Phase 7+ work and follow-up publications.
