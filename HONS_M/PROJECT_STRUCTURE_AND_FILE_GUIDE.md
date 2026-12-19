# HONS_M Project Structure and File-Use Guide

**Workspace inspected:** `D:\HONORS_MANO\HONS_M`  
**Documentation date:** 26 August 2026  
**Main executable project:** `Honors\project`

## 1. What this repository contains

`HONS_M` contains two main areas:

```text
HONS_M/
|-- Datasets/          # Master copies of Edge-IIoTset and CICIDS2017 input data
`-- Honors/
    `-- project/       # Python implementation, experiments, outputs, and papers
```

The project studies **privacy-preserving federated learning for Industrial IoT threat detection**. Its main pipeline prepares intrusion-detection data, partitions it across simulated organizations, trains local/federated models, adds differential-privacy and secure-aggregation mechanisms, and evaluates an adaptive DQN reinforcement-learning policy that chooses privacy parameters.

The checkout is not only source code. It also includes raw datasets, a local Python virtual environment, trained-model checkpoints, processed NumPy arrays, logs, figures, tables, papers, presentations, and LaTeX compiler by-products. These categories should be treated differently when maintaining or sharing the project.

## 2. High-level data and execution flow

```text
Raw Edge-IIoTset / CICIDS2017 files
        |
        v
data/load_dataset.py or data/cicids_loader.py
        |
        v
data/preprocess.py / data/smote_preprocess.py
        |
        +--> processed arrays and fitted artifacts in results/
        |
        v
models/ + federated/ + privacy/
        |
        +--> conventional baseline and federated experiments
        |
        `--> reinforcement/ (DQN selects adaptive privacy actions)
                    |
                    v
         results/models, results/tables, results/figures, logs
                    |
                    v
       analysis scripts, publication plots, paper, presentation
```

`Honors\project\main.py` is the general orchestration entry point. The more recent research workflow also directly runs scripts in `reinforcement`, `baselines`, and `experiments`.

## 3. `Datasets` directory

### 3.1 Purpose

`Datasets` is the repository-level source-data store. It currently contains **34 CSV files, 24 PCAP files, one PDF, and one text license/readme**. CSV files are ready for tabular ML processing; PCAP files preserve raw captured network traffic and require packet-analysis/feature-extraction tooling before most ML models can consume them.

### 3.2 Files and subdirectories

| Path | Use |
|---|---|
| `Datasets/Readme.txt` | Edge-IIoTset license, citation, dataset organization, sensor descriptions, and attack descriptions. Keep this with any redistributed academic dataset copy. |
| `Datasets/Edge_IIoTset__DatasetFL.pdf` | Reference paper/documentation for Edge-IIoTset and its federated-learning use. |
| `Datasets/Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv` | Curated Edge-IIoTset table intended for conventional machine-learning experiments. This is the most convenient Edge-IIoTset starting point for the project loader. |
| `Datasets/Edge-IIoTset dataset/Selected dataset for ML and DL/DNN-EdgeIIoT-dataset.csv` | Curated table intended for deep-neural-network experiments. |
| `Datasets/Edge-IIoTset dataset/Normal traffic/` | Benign traffic grouped by source/device: `Distance`, `Flame_Sensor`, `Heart_Rate`, `IR_Receiver`, `Modbus`, `phValue`, `Soil_Moisture`, `Sound_Sensor`, `Temperature_and_Humidity`, and `Water_Level`. Each device normally has a `.csv` feature table and `.pcap` packet capture. |
| `Datasets/Edge-IIoTset dataset/Attack traffic/` | Malicious traffic. CSV/PCAP pairs cover backdoor, DDoS HTTP/ICMP/TCP-SYN/UDP floods, MITM, OS fingerprinting, password, port scan, ransomware, SQL injection, upload, vulnerability scanning, and XSS attacks. A few attacks have only the format present in the supplied dataset copy. |
| `Datasets/CICIDS2017/MachineLearningCSV/` | Eight day/session CSVs from CICIDS2017. They cover benign Monday traffic and labeled attacks such as brute force, DoS/DDoS, Heartbleed, web attacks, infiltration, botnet activity, and port scanning. `data/cicids_loader.py` recursively loads these files and maps their labels to the project's target classes. |

### 3.3 Duplicate dataset copy

`Honors\project\Edge-IIoTset dataset` is a second, partial project-local Edge-IIoTset copy. It should not be confused with the fuller master copy under `HONS_M\Datasets`. Code contains path-search/fallback behavior, so verify the resolved input path before running experiments. Long-term, one canonical data location plus a configurable path would reduce ambiguity and storage use.

## 4. `Honors\project`: source-code structure

### 4.1 Root entry points and operational scripts

| File | Role |
|---|---|
| `main.py` | Main CLI orchestrator. Supports data preparation, baseline, federated, evaluation, and full-pipeline modes, with dataset selection. Creates output/log locations and invokes the relevant modules. |
| `requirements.txt` | Python dependency list used to reproduce the environment. |
| `verify_setup.py` | Checks general dependencies, imports, directory layout, configuration, and component readiness. |
| `verify_rl_setup.py` | Performs reinforcement-learning-specific setup/import/component checks. |
| `check_dataset.py` | Small diagnostic script for locating/inspecting the expected dataset. |
| `complete_final_runs.py` | Automation helper for completing the planned final experimental runs. |
| `run_remaining_3.py` | Helper for executing remaining seeded/multi-run experiments. Its name is workflow-specific rather than a reusable library API. |
| `analyze_results.py` | Reads experiment artifacts and summarizes results. |
| `analyze_multirun.py` | Aggregates/analyzes repeated RL runs. |
| `analyze_all_runs.py` | Broader cross-run result analysis. |
| `statistical_analysis.py` | Computes statistical comparisons/significance summaries and writes analysis artifacts. |
| `generate_publication_plots.py` | Converts measured result tables/histories into publication-quality figures. |
| `generate_architecture_diagram.py` | Generates the system architecture diagram in image/PDF form. |

### 4.2 `config/`

| File | Role |
|---|---|
| `config.yaml` | Central runtime configuration: dataset and client split, Random Forest and autoencoder settings, FL rounds/client participation, DP epsilon/delta/clipping, output paths, evaluation options, and DQN hyperparameters. |
| `experiment_config.py` | Python abstraction for loading, querying, validating, changing, and saving experiment configuration. |
| `__init__.py` | Marks the directory as an importable Python package. |

Current defaults describe 10 non-IID clients, 50 FL rounds, Gaussian DP with epsilon `1.0` and delta `1e-5`, and a DQN trained for 200 episodes over discrete epsilon choices `[0.1, 0.5, 1.0, 2.0, 5.0]`.

### 4.3 `data/`

| File | Role |
|---|---|
| `load_dataset.py` | Loads Edge-IIoTset (with fallback behavior), selects/maps labels, and partitions records into simulated non-IID client datasets. |
| `cicids_loader.py` | Recursively reads CICIDS2017 CSVs, normalizes column/label values, maps attacks into the project's target classes, splits train/test data, and persists reusable arrays/artifacts. |
| `preprocess.py` | Cleans missing/infinite values, handles categorical values, engineers/selects features, scales inputs, encodes labels, and saves fitted preprocessing state/client data. |
| `smote_preprocess.py` | Alternative preprocessing path using SMOTE to reduce class imbalance for comparison experiments. |
| `__init__.py` | Package marker. |

### 4.4 `models/`

| File | Role |
|---|---|
| `local_model.py` | `LocalModel` Random Forest training/evaluation/persistence plus a federated Random Forest representation. |
| `autoencoder.py` | Deep autoencoder used for reconstruction-based anomaly detection; supports dynamic input dimensions and model saving/loading. |
| `threat_detector.py` | Hybrid wrapper combining classifier and anomaly scores and producing threat class, confidence, and severity information. |
| `dpsgd_federated.py` | PyTorch IIoT classifier and concrete DP-SGD federated operations: epsilon-to-noise conversion, clipped/noisy client training, FedAvg, evaluation, and one-round execution. |
| `__init__.py` | Package exports/marker. |

### 4.5 `federated/`

| File | Role |
|---|---|
| `client.py` | Flower-compatible `IIoTClient`, privacy-preserving client extension, client factory, and client startup logic; includes fallback behavior when Flower is unavailable. |
| `server.py` | Federated server orchestration and a simulated server used for local experiments. Coordinates clients, rounds, aggregation, and evaluation. |
| `aggregation.py` | FedAvg/weighted averaging plus median, trimmed-mean, adaptive, and secure-aggregation helpers and convergence checking. |
| `__init__.py` | Package marker. |

### 4.6 `privacy/`

| File | Role |
|---|---|
| `differential_privacy.py` | Gradient/parameter clipping, Gaussian/Laplace noise mechanisms, and DP helper operations. |
| `privacy_accountant.py` | `RenyiPrivacyAccountant`; composes per-step Rényi DP costs and converts them to an epsilon value at the configured delta. This is the formal privacy accounting path. |
| `secure_aggregation.py` | Secure/encrypted aggregation abstraction with a mock implementation for environments where the encryption dependency is unavailable. |
| `__init__.py` | Exposes privacy components, including the accountant. |

### 4.7 `reinforcement/`

| File | Role |
|---|---|
| `environment.py` | Higher-level Gymnasium FL environment. Its state represents accuracy, privacy remaining, threat severity, data skew, and round progress; actions select epsilon values. |
| `agent.py` | PyTorch DQN agent with online/target networks, replay buffer, epsilon-greedy exploration, optimization, checkpointing, and model restore. |
| `train_rl.py` | Standard RL train/evaluate loops, seeding, logging, checkpoint/history saving, and training-curve output. |
| `train_multi_run.py` | Repeats RL training with fixed seeds, evaluates on fixed held-out Edge/CICIDS sets, aggregates histories, performs statistical tests, and emits cross-dataset outputs. |
| `visualizations.py` | RL comparison, epsilon heatmap, privacy-utility, and convergence plots. |
| `dpsgd_rl_env.py` | Gym environment connected to the concrete PyTorch DP-SGD federated round implementation and RDP accountant. |
| `train_dpsgd_dqn.py` | End-to-end DQN training driver for the concrete DP-SGD environment, including data loading, non-IID partitioning, label remapping, and result persistence. |
| `README.md` | RL-module-specific explanation and usage notes. |
| `__init__.py` | Exports the main environment, agent, and training functions. |

There are therefore **two related RL paths**: the general/simulation-oriented `environment.py` + `train_rl.py`, and the concrete DP-SGD path `dpsgd_rl_env.py` + `train_dpsgd_dqn.py`. Results should record which path produced them.

### 4.8 `baselines/`

| File | Role |
|---|---|
| `static_dp_baseline.py` | Fixed-epsilon DP baseline logic used to compare adaptive DQN privacy against static policies. |
| `run_all_baselines.py` | Runs the baseline suite and produces method-comparison tables. |
| `run_epsilon_sensitivity.py` | Sweeps epsilon values to measure privacy-versus-utility behavior. |
| `rule_based_agent.py` | Deterministic/rule-based privacy controller used as a non-learning comparator. |
| `rule_dpsgd.py` | Applies rule-based decisions to the concrete DP-SGD workflow. |
| `run_rule_based.py` | Driver for rule-based baseline experiments. |
| `run_smote_baseline.py` | Runs the class-balancing/SMOTE comparison. |
| `__init__.py` | Package marker. |

### 4.9 `experiments/`

| File | Role |
|---|---|
| `run_baseline.py` | Centralized and local-only baseline experiments. |
| `run_federated.py` | Standard federated experiments, including privacy variants. |
| `run_federated_rl.py` | Connects federated experimentation to the adaptive RL policy. |
| `run_scalability_20clients.py` | Repeats the workflow with 20 clients to assess scalability against the default 10-client setup. |
| `evaluate.py` | Loads experiment results, compares metrics, writes reports/tables, and creates standard plots. |
| `__init__.py` | Package marker. |

### 4.10 `evaluation/` and `utils/`

| File | Role |
|---|---|
| `evaluation/metrics.py` | Research evaluation metrics and class-name definitions used by fixed-test/multi-run evaluation. |
| `utils/metrics.py` | General metric computation, comparison, and text-report helpers used by the earlier pipeline. |
| `utils/visualization.py` | General plotting utilities for experiment comparison and reporting. |
| `utils/__init__.py` | Package marker. |

The two metric modules overlap but serve different generations/parts of the workflow. Imports should be checked before changing either one.

## 5. Generated data and artifact directories

### 5.1 `results/`

`results` is output state, not hand-maintained source code.

| Location/type | Meaning |
|---|---|
| `test_set_X.npy`, `test_set_y.npy` | Fixed Edge-IIoTset held-out features and labels used for repeatable final evaluation. |
| `cicids_train_X.npy`, `cicids_train_y.npy`, `cicids_test_X.npy`, `cicids_test_y.npy` | Persisted CICIDS2017 train/test arrays. |
| `cicids_feature_cols.pkl` | Serialized ordered CICIDS feature-column metadata needed to preserve preprocessing consistency. |
| `models/**/*.pth` | PyTorch best/final/checkpoint weights. Numerous episode checkpoints belong to individual RL runs. |
| `models/**/training_history.json` | Episode rewards, privacy choices, accuracy, losses, or related training history for a run. |
| `tables/*.csv` | Human-readable measured comparisons: centralized/local/federated/private methods, fixed/multi-run results, epsilon sensitivity, scalability, and cross-dataset results. |
| `tables/*.json` | Detailed per-run metrics, privacy-accounting records, and experiment metadata. |
| `tables/*.md` and `*.log` | Phase analyses/reports and captured run console output. |
| `figures/*.png` | Raster plots for viewing and presentations. Publication-named images are curated summaries; timestamped training curves are per-run diagnostics. |
| `figures/*.pdf` | Vector equivalents suitable for LaTeX/publication. |
| `multirun/*.json` | JSON summaries of repeated runs. |
| `multirun/*.pkl` | Python-native serialized full histories/aggregates; convenient for code, less portable and unsafe to load from untrusted sources. |
| `statistical_analysis.json` | Machine-readable statistical-analysis summary. |

Do not manually edit measured result files. Regenerate them from the script and configuration that produced them, and retain the seed/config alongside reported values.

### 5.2 `logs/`

`main.log` and `rl_fl_output.log` capture pipeline output. `logs/rl_training/training_*.log` contains timestamped RL runs. These are diagnostic/provenance artifacts; they can be archived but are not imported by the application. `.gitkeep` exists only to retain an otherwise empty directory in Git.

### 5.3 `assets/`

Reserved for reusable visual/document assets. Inspect whether an asset is referenced by LaTeX or plotting scripts before removing it.

## 6. Documentation, paper, and presentation files

The root contains many Markdown documents for different audiences/stages:

| File/group | Use |
|---|---|
| `README.md`, `QUICKSTART.md`, `QUICK_REFERENCE.md` | General setup, commands, and short operational reference. |
| `PROJECT_EXPLAINED_SIMPLE.md`, `PROJECT_EXPLAINED_FOR_GUIDE.md` | Accessible conceptual explanations. |
| `COMPLETE_PROJECT_TECHNICAL_DOCUMENTATION.md` | Previous technical overview and phase status. Useful context, but paths/status are historical and may not exactly match this checkout. |
| `RL_MODULE_SUMMARY.md`, `RL_MODULE_COMPLETE.md`, `RL_IMPLEMENTATION_COMPLETE.md`, `QUICKSTART_RL.md` | RL implementation and usage documentation. |
| `IMPLEMENTATION_SUMMARY.md`, `PROJECT_COMPLETION_SUMMARY.md`, `PROGRESS_REPORT.md`, `TESTING_SUMMARY.txt` | Milestone/status records; treat statements as snapshots rather than live truth. |
| `PUBLICATION_READY_RESULTS.md`, `PUBLICATION_PROCESS_COMPLETE.md`, `QUICK_START_SUBMISSION.md` | Publication and submission workflow/result summaries. |
| `SECOND_EVALUATION_PRESENTATION*.md/.tex` | Second-evaluation presentation source/notes. |
| `PROJECT_PRESENTATION_MAY2026.tex` | Main May 2026 presentation source. |
| `PROJECT_PRESENTATION_MAY2026_overleaf/` and `.zip` | Self-contained Overleaf bundle with TeX, logo, architecture PDF, and privacy-utility figure. |
| `IEEE_Submission.tex`, `IEEE_Access_Paper_Final.tex` | Manuscript source files. |
| Corresponding `.pdf` files | Compiled documents for reading/submission. |
| `.aux`, `.log`, `.out`, `.bbl`, `.blg` | LaTeX compiler/bibliography intermediates. They help diagnose builds but are normally regenerated and are not project logic. |
| `LATEX_COMPILATION_GUIDE.md` | Instructions/troubleshooting for compiling the TeX documents. |
| `system_architecture_diagram.png/.pdf` | Generated architecture diagram in raster/vector formats. |
| `presentation_april2026.pdf` | Historical compiled presentation. |
| `test_minimal.tex/.pdf/.aux/.log`, `texput.log` | Minimal LaTeX installation/build diagnostics, not research pipeline inputs. |

## 7. Environment and dependency directory

`venv/` is a complete Windows Python virtual environment containing installed packages, executables, compiled libraries, headers, metadata, and caches. This explains the tens of thousands of `.py`, `.pyc`, `.h`, `.pyd`, and related files visible in a recursive inventory.

Do **not** document or maintain each `venv` file individually: they belong to third-party packages. The reproducible source of truth should be `requirements.txt`. A virtual environment is machine/platform-specific and is usually excluded from source control and recreated with:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 8. How to run the project

From `D:\HONORS_MANO\HONS_M\Honors\project`:

```powershell
.\venv\Scripts\Activate.ps1
python verify_setup.py
python main.py --mode data
python main.py --mode baseline
python main.py --mode federated
python main.py --mode evaluate
```

The full general pipeline is:

```powershell
python main.py --mode full
```

Important research drivers include:

```powershell
python reinforcement\train_multi_run.py --runs 5 --episodes 200 --dataset edge_iiotset
python baselines\run_all_baselines.py
python baselines\run_epsilon_sensitivity.py
python experiments\run_scalability_20clients.py
python generate_publication_plots.py
```

Run `--help` on a script before relying on an example because some workflow scripts evolved after the older Markdown guides were written.

## 9. Current structural observations and cautions

1. **Actual versus intended structure:** older documentation mentions paths such as `data/raw`, but this checkout keeps master raw data outside the executable project and another partial copy inside it. Configuration and loader path resolution must be verified.
2. **Duplicate data:** Edge-IIoTset appears both under `HONS_M\Datasets` and `Honors\project`. Avoid editing one copy and assuming the other changed.
3. **Two model generations:** the project contains an earlier Random-Forest/autoencoder/Flower-style pipeline and a newer PyTorch DP-SGD + DQN research path. They share concepts and results directories but are not interchangeable implementations.
4. **Two metrics modules:** `utils/metrics.py` and `evaluation/metrics.py` have different consumers. Consolidation would require updating imports and validating result parity.
5. **Generated-file volume:** plots, logs, LaTeX outputs, and RL checkpoints dominate the visible tree. They are evidence/results, not modules.
6. **Historical documentation:** completion/status Markdown files record different milestones. For current truth, prefer executable code, `config/config.yaml`, measured result tables, and this inventory.
7. **Path portability:** older documents show `D:\Honors\project`; the inspected location is `D:\HONORS_MANO\HONS_M\Honors\project`. Hard-coded paths should be replaced with configuration or paths relative to the project root.
8. **Serialized files:** only load `.pkl`/`.pth` artifacts from trusted sources. Pickle-based formats can execute code during deserialization.
9. **Dataset citation/license:** retain `Datasets/Readme.txt` and cite the Edge-IIoTset paper for academic use. Confirm the relevant CICIDS2017 terms/citation before redistribution.

## 10. Recommended maintenance classification

| Category | Examples | Normal treatment |
|---|---|---|
| Source of truth | `*.py`, `config/config.yaml`, `requirements.txt` | Review, version, test. |
| Raw input | `Datasets/**/*.csv`, `Datasets/**/*.pcap` | Keep immutable; record origin/checksum; avoid committing duplicates. |
| Reproducible processed input | `results/*.npy`, `*.pkl` metadata | Regenerate when preprocessing changes; version only if needed for exact experiments. |
| Measured evidence | `results/tables`, selected figures, final histories | Preserve with configuration, seed, and code version. |
| Disposable/intermediate | timestamped logs, frequent checkpoints, LaTeX `.aux/.log/.out` | Archive or clean according to a retention policy. |
| Publication deliverable | final `.tex`, `.pdf`, curated plots, Overleaf bundle | Preserve and label by submission/version. |
| Local environment | `venv/` | Recreate from dependency lock/list; normally exclude from version control. |

## 11. Best starting points for a new contributor

Read in this order:

1. This file for the actual repository map.
2. `Honors\project\config\config.yaml` for current defaults.
3. `Honors\project\main.py` for the general workflow.
4. `data/load_dataset.py`, `data/preprocess.py`, and `data/cicids_loader.py` for data semantics.
5. `models/dpsgd_federated.py`, `reinforcement/dpsgd_rl_env.py`, and `reinforcement/train_dpsgd_dqn.py` for the concrete adaptive DP-SGD path.
6. `reinforcement/train_multi_run.py`, `baselines/run_all_baselines.py`, and `experiments/run_scalability_20clients.py` for reported experimental evidence.
7. `results/tables` and `generate_publication_plots.py` to trace reported claims back to measured artifacts.

This ordering makes it easier to distinguish the active implementation from historical documentation and generated output.
