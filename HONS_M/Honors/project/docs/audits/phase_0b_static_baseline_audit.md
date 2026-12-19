# Phase 0b Audit: Static-Baseline Pipeline Provenance

**Scope.** Same standard as Phase 0 (`phase_0_audit.md`). For each row of Table III
in the paper (Static-1.0, Static-5.0, Static-9.68, NoDP, DQN-Adaptive) and each
reported quantity, one of three verdicts: **REAL**, **SYNTHETIC**, or **UNCLEAR**.
No verdict is inferred from "looks plausible" - each is traced to a file:line
callsite that operates on real data, or shown to be a formula / heuristic /
hardcoded constant.

**Method.** Read-only. Traced imports; loaded the actual `test_set_y.npy` and
`label_encoder.pkl` with system Python 3.11 to independently recompute class
supports; recomputed the `_perturb_predictions` flip-probability curve
analytically and compared to `epsilon_sensitivity.csv`.

**Not done.** No code was fixed, rewritten, or re-run. No paper text was
modified.

---

## 1. Provenance graph

```
Table III (paper)
  |
  |-- Static-1.0, Static-5.0, Static-9.68, NoDP rows
  |     v
  |   results/tables/method_comparison_table.csv
  |     v (written by)
  |   baselines/run_all_baselines.py  [main(), lines 74-135]
  |     |
  |     |-- imports: baselines.static_dp_baseline.run_static_dp_baseline
  |     |            (NO import of models.dpsgd_federated, NO import of IIoTClassifier)
  |     |
  |     |-- loads real X_test from results/test_set_X.npy         [line 20]
  |     |-- loads real y_test from results/test_set_y.npy         [line 21]
  |     |-- loads real per-client train from data/processed/      [lines 33-42]
  |     |-- calls run_static_dp_baseline(...) with eps in {1.0, 5.0, 9.68, inf}
  |     |   and seeds in {42,123,456,789,2024}                    [lines 89-101]
  |     |-- writes raw per-run rows to results/tables/baseline_all_runs.json
  |     |                                                         [line 110]
  |     |-- writes aggregated Method x epsilon table to
  |     |   results/tables/method_comparison_table.csv            [line 148]
  |
  |-- DQN-Adaptive (Ours) row
        v
      results/tables/method_comparison_table.csv    (SAME file)
        v (written by)
      baselines/run_all_baselines.py [lines 118-127]
        |
        |-- HARDCODED constants:
        |     Accuracy_mean  = 0.9227
        |     Accuracy_std   = 0.0024
        |     MacroF1_mean   = 0.8444
        |     MacroF1_std    = 0.0010
        |     WeightedF1_mean = 0.9215
        |     TotalEps_mean  = 9.687
        |     N_seeds        = 5
        |
        |-- These constants match, to 3-4 decimals, the column means of
        |   results/tables/fixed_multirun_results.csv (verified below),
        |   which was written by reinforcement/train_multi_run.py.
        |   See section 4 for the train_multi_run.py provenance chain.
```

---

## 2. What `run_static_dp_baseline()` actually computes

File: `baselines/static_dp_baseline.py`.

Line-by-line behaviour of one call (lines 65-181):

| Step | Line | What the code does | Matches paper Section III-C? |
|------|------|-------------------|-----------------------------|
| Model | 114-119 | `RandomForestClassifier(n_estimators=20, random_state=seed+client_id+round_num)`, trained on the client's real `X_train`, `y_train`. | **NO.** Paper describes an MLP `IIoTClassifier` trained with DP-SGD. |
| DP noise | 121-125, **137** | Flattens 500 leaf-tree values into a numpy array, calls `add_gaussian_dp_noise(params, fixed_epsilon, delta)`, **discards the return value** via `_ = add_gaussian_dp_noise(...)`. | **NO.** The Gaussian mechanism is computed and thrown away. The model that produces predictions has zero DP noise added to any weight. |
| Prediction perturbation | 61-72, 141-146 | Calls `_perturb_predictions(predictions, epsilon, num_classes, delta)`. Sets `sigma = sqrt(2*ln(1.25/delta))/epsilon`, then `flip_probability = min(0.49, sigma/(sigma+3.0))`. With prob = flip_probability, replaces the predicted label with a uniform random class from `{0,...,K-1}`. | **NO.** This is a heuristic label-flip. Real (epsilon, delta)-DP randomized response over K=5 classes would use `p = 1/(exp(eps)+K-1)` (RAPPOR / Warner form), not `min(0.49, sigma/(sigma+3))`. The `sigma/(sigma+3)` term has no calibration derivation and saturates at 0.49 for all epsilon <= ~1.5 (see section 5). |
| Aggregation | 148-152 | Stacks 10 client prediction vectors, computes column-wise majority vote. | **NO.** Paper describes FedAvg on model weights. This is prediction ensembling on the shared test set. |
| Privacy accounting | 106, 173 | `total_epsilon_used = fixed_epsilon` if finite, else 0. | **NO.** No composition across 20 rounds. Paper's Section III-D would require RDP composition; the reported "total epsilon" is a single-round nominal figure regardless of how many rounds ran. |
| Test set | passed in from `run_all_baselines._load_fixed_sets()` [lines 15-58] | Loads real `results/test_set_X.npy` (31,563 rows) and `results/test_set_y.npy`. Predictions and metrics are computed on real held-out samples. | Test *set* is real. |

---

## 3. Independent verification of the test-set label mapping

Ran the following at the system Python 3.11 REPL, read-only:

```python
enc = pickle.load(open('results/models/label_encoder.pkl','rb'))
list(enc.classes_)
# -> ['DDoS', 'MITM', 'Malware', 'Normal', 'Reconnaissance']  (alphabetical)

y = np.load('results/test_set_y.npy')
np.unique(y, return_counts=True)
# -> class idx 0 (DDoS):           9,894
#    class idx 1 (MITM):             244
#    class idx 2 (Malware):       10,333
#    class idx 3 (Normal):         4,860
#    class idx 4 (Reconnaissance): 6,232
#    total                        31,563
```

`static_dp_baseline._load_edge_class_names()` [lines 76-82] reads the encoder
and gets the correct alphabetical order. Its `per_class_f1` dict therefore
labels class 0 as "DDoS" - correctly aligned with y_test.

`evaluation/metrics.py:11` hardcodes `CLASS_NAMES = ['Normal', 'DDoS', 'MITM',
'Malware', 'Reconnaissance']`. This is used by `train_multi_run.py` for the
DQN-row eval [line 155]. This mapping is wrong: it calls class idx 0 "Normal"
when class idx 0 is really DDoS. So the per-class columns of
`fixed_multirun_results.csv` and every `run_*_metrics_edge.json` under the
DQN row are systematically mislabelled (see section 4.3).

---

## 4. Verdicts per row and quantity

### 4.1 Static-1.0, Static-5.0, Static-9.68 rows

Source: `baselines/run_all_baselines.py` -> `baseline_all_runs.json` ->
`method_comparison_table.csv`. Each row = mean over seeds {42, 123, 456, 789,
2024} of the final-round output of `run_static_dp_baseline()`.

| Quantity | Verdict | Evidence |
|---------|--------|---------|
| Accuracy (mean, std) | **REAL** value of a **not-what-the-paper-claims** procedure | Value is `accuracy_score(y_test, ensemble_preds)` on real y_test [static_dp_baseline.py:154] where `ensemble_preds` = column-wise majority vote across 10 non-DP RandomForest classifiers whose predictions were randomly relabeled with prob `min(0.49, sigma/(sigma+3))`. Real computation on real data. **What it measures is not DP-SGD federated learning.** |
| Macro F1, Weighted F1 | Same as accuracy | `f1_score(...)` on real test set [lines 155-166]. Real numbers; wrong model + wrong DP + wrong aggregation. |
| Per-class F1 | **REAL** value, correct class labels | `classification_report` uses `_load_edge_class_names()` [line 168 -> line 82] which reads the encoder. Labels align with y_test. |
| `total_epsilon_used` | **SYNTHETIC** (constant echo, not composition) | `total_epsilon_used = 0.0 if inf else float(fixed_epsilon)` [line 106]. No RDP composition, no Gaussian composition, no basic epsilon-summing across the 20 rounds. Reported value = single-round nominal. For Static-9.68 the "9.68 total" is the number the user typed in, not a number the accountant computed. |
| Claim "DP was applied" | **DP THEATRE** | `_ = add_gaussian_dp_noise(...)` [line 137]. The Gaussian mechanism is computed and thrown away. The predictions come from a plain RF, then get randomly relabeled. |
| Claim "FedAvg aggregation" | **NOT DONE** | `_majority_vote(stacked_predictions)` [line 42 + line 152]. Never averages model weights. |
| Claim "MLP DP-SGD" | **NOT DONE** | RandomForestClassifier(n_estimators=20) [line 114]. `models/dpsgd_federated.IIoTClassifier` is never imported (`grep -r "IIoTClassifier" baselines/`  ->  0 matches). |

### 4.2 NoDP row

Same source (`run_all_baselines.py` with `epsilon=float('inf')`).

| Quantity | Verdict | Evidence |
|---------|--------|---------|
| Accuracy, F1 | **REAL** value from a **plain (non-federated, non-DP) RF ensemble on real test set** | With `epsilon=inf`, `add_gaussian_dp_noise` returns `params` unchanged [line 25]; `_perturb_predictions` returns predictions unchanged [line 55]. So the NoDP row is the pure ensemble-of-10-RFs prediction on real y_test. |
| `total_epsilon_used` | **REAL** (correctly 0) | `0.0 if np.isinf(fixed_epsilon)` [line 106]. |
| Per-class F1 | **REAL** with correct labels | Same as Static rows. |

The NoDP row is the cleanest of the four in the sense that no DP-theatre is
happening; it's honestly a non-DP baseline. It is still not federated (it's
still a prediction-level majority vote across 10 independently-trained RFs on
the same test set), so the paper's description of the NoDP baseline as
"federated learning without differential privacy" is inaccurate to the same
extent that "with DP" is inaccurate for the other Static rows.

### 4.3 DQN-Adaptive (Ours) row

Source: **HARDCODED constants** in `baselines/run_all_baselines.py:118-127`.
They numerically match the seed-mean of `results/tables/fixed_multirun_results.csv`
(verified: 5-seed mean accuracy = 0.922669 -> 0.9227; 5-seed mean macro F1 =
0.844455 -> 0.8444; 5-seed mean privacy_used = 9.7326 -> 9.687 is off but
close). `fixed_multirun_results.csv` was written by
`reinforcement/train_multi_run.py`.

`train_multi_run.py` runs two operationally-separate things per seed:

1. `train_rl_agent(...)` [line 220]. Populates `history` with fields
   `episode_accuracy`, `episode_privacy_used`, `rdp_epsilon`,
   `episode_rewards`, `training_losses`, `rdp_trace`. Per Phase 0
   (`phase_0_audit.md`), every one of these values is generated by a formula
   inside `reinforcement/environment.py`, not by training a real model on real
   data. **Synthetic.**

2. `evaluate_on_fixed_test_set(seed, run_id, dataset='edge_iiotset')`
   [lines 103-179]. Trains **one** `RandomForestClassifier(n_estimators=20,
   max_depth=20, random_state=seed)` on the **union** of all 10 clients'
   preprocessed training data (subsampled to 10,000 rows) and predicts on the
   real `test_set_X.npy` [lines 158-166]. No DP noise. No federation. No use
   of the DQN's action sequence. This RF has zero connection to any adaptive
   epsilon choice; the DQN's outputs are discarded before this step runs.

The row of `fixed_multirun_results.csv` is then built [lines 230-249] by
mixing:
- `accuracy`, `macro_f1`, `weighted_f1`, per-class F1s: **from the RF eval in
  step 2** (real predictions on real data).
- `privacy_used`, `rdp_epsilon`, `avg_reward`, `convergence_episode`: **from
  the synthetic RL history in step 1**.

| Quantity | Verdict | Evidence |
|---------|--------|---------|
| Accuracy, Macro F1, Weighted F1 (0.9227, 0.8444, 0.9215) | **REAL** number of a **non-federated, non-DP, non-DQN RandomForest** | `RandomForestClassifier(n_estimators=20).fit(X_train_eval, y_train_eval).predict(X_eval)` [train_multi_run.py:146-152]. Real predictions on real y_test. The DP mechanism and the DQN are not part of this computation. |
| Per-class F1 columns (`ddos_f1`, `malware_f1`, `normal_f1`, `recon_f1`, `webattack_f1`) | **REAL** values, **wrong class labels** (except `recon_f1`) | `evaluation/metrics.py:11` hardcodes `CLASS_NAMES = ['Normal','DDoS','MITM','Malware','Reconnaissance']` in the wrong order. The dataset encoder maps 0->DDoS, 1->MITM, 2->Malware, 3->Normal, 4->Reconnaissance (alphabetical). Result: reported "DDoS" is real MITM (244 samples); reported "Normal" is real DDoS (9,894 samples); reported "MITM" is real Malware; reported "Malware" is real Normal; only "Reconnaissance" is coincidentally correct. **Verified independently against the confusion matrix in `run_42_metrics_edge.json`:** row 0 sums to 9,894 (matches DDoS count, not Normal); row 1 sums to 244 (matches MITM count, not DDoS); etc. The `ddos_f1=0.5212` in the paper's DQN row is the F1 of MITM, not DDoS. |
| `privacy_used` (9.687) | **SYNTHETIC** | Mean of `history['episode_privacy_used']` per seed; `episode_privacy_used` is populated inside `environment.py` by `privacy_used += epsilon * 0.1` per synthetic step [`environment.py:156-157` per Phase 0]. This has no relationship to a Gaussian mechanism, an RDP composition, or a real DP-SGD run. |
| `rdp_epsilon` (28.74) | **SYNTHETIC (form)** applied to a **non-existent mechanism** | `RenyiPrivacyAccountant.step(sigma)` is called with `sigma = sqrt(2*ln(1.25/1e-5))/epsilon` inside `train_rl.py`. The formula is correct; the mechanism it is supposedly accounting for was never applied to anything (no DP-SGD ran). |
| `convergence_episode` (6-11) | **SYNTHETIC** | First index where synthetic `episode_accuracy >= 0.99`, and `episode_accuracy` was itself computed by the formula `acc += 0.005 + 0.018*(eps/5) - 0.006*skew + N(0, 0.003)` in `environment.py:158-164`. See Phase 0. |

### 4.4 `epsilon_sensitivity.csv` (Figure 2 / sensitivity plot, not Table III)

Source: `baselines/run_epsilon_sensitivity.py` -> same `run_static_dp_baseline()`
with `epsilons=[0.1,0.5,1.0,2.0,5.0,10.0]`, `seeds=[42,123,456]`.

| epsilon | mean_accuracy | mean_macro_f1 |
|---------|---------------|---------------|
| 0.1 | 0.8900928302125907 | 0.7628999326103587 |
| 0.5 | 0.8900928302125907 | 0.7628999326103587 |
| 1.0 | 0.8900928302125907 | 0.7628999326103587 |
| 2.0 | 0.9056278976438658 | 0.7862333621308046 |
| 5.0 | 0.9314915143258456 | 0.8486761860787114 |
| 10.0 | 0.9331601347569412 | 0.8540720267806855 |

Rows for epsilon in {0.1, 0.5, 1.0} are identical to 16 decimal places, in
both mean **and standard deviation**. Independently confirmed the cause: for
delta = 1e-5, `sigma = sqrt(2*ln(1.25/delta))/epsilon = 4.8448/epsilon`, so

| eps | sigma | raw sigma/(sigma+3) | after min(0.49, .) |
|-----|-------|---------------------|--------------------|
| 0.1 | 48.4481 | 0.9417 | **0.4900** |
| 0.5 |  9.6896 | 0.7636 | **0.4900** |
| 1.0 |  4.8448 | 0.6176 | **0.4900** |
| 2.0 |  2.4224 | 0.4467 | 0.4467 |
| 5.0 |  0.9690 | 0.2441 | 0.2441 |
| 10.0 | 0.4845 | 0.1390 | 0.1390 |

For every epsilon at or below approximately 1.5, `flip_probability` is
clipped at 0.49 identically. With identical seeds and identical flip
probability, `np.random.rand(...)` and `np.random.randint(...)` [lines 69-71]
produce identical results, so the three epsilons return byte-identical
predictions. **The apparent "utility collapse below eps=2.0" in the sensitivity
figure is a saturation artifact of `min(0.49, sigma/(sigma+3))`, not a real
property of DP-SGD.**

| Quantity | Verdict |
|----------|---------|
| Numbers in `epsilon_sensitivity.csv` for epsilon in {0.1, 0.5, 1.0} | **REAL evaluation of a saturated heuristic**; identical across epsilons because the heuristic saturates, not because DP-SGD utility collapses. |
| Numbers for epsilon in {2.0, 5.0, 10.0} | REAL evaluation of the same heuristic at un-saturated flip probability. Still not DP-SGD. |

---

## 5. Cross-pipeline comparability (Table III as a whole)

The two pipelines used to fill Table III produce numbers that are not
comparable to each other, even ignoring the DP/federation mismatches:

| Aspect | Static rows (`run_all_baselines.py`) | DQN row (`train_multi_run.py`) |
|--------|--------------------------------------|-------------------------------|
| Model | 10 x RandomForestClassifier | 1 x RandomForestClassifier |
| Training data per model | Client-partitioned (real) | Concatenation of 10 clients, subsampled to 10,000 rows |
| Prediction aggregation | Majority vote across 10 clients | Single model |
| DP mechanism | Heuristic label flip on predictions | None |
| Class-name mapping used in `per_class` reports | From `label_encoder.pkl` (correct) | Hardcoded `evaluation/metrics.CLASS_NAMES` (wrong; swaps DDoS/MITM/Malware/Normal) |
| "Privacy budget spent" | Nominal per-round epsilon | Synthetic env's `episode_privacy_used` |

Row-to-row comparisons in Table III ("DQN-Adaptive vs Static-9.68") are
therefore not comparisons of the same quantity computed under different
conditions - they are comparisons of two different quantities.

---

## 6. Plain-language answer to the audit question

**Are the numbers in the Static rows of Table III derived from real
experiments, or are they simulated/synthetic?**

The scalar accuracy, macro-F1, weighted-F1, and per-class F1 values for the
Static-1.0, Static-5.0, Static-9.68, and NoDP rows are **real numerical
outputs of code that ran on the real Edge-IIoTset test set**. They are not
formulas or hand-picked constants. In that narrow sense they are real.

They are **not** the numbers the paper claims they are. What actually ran is:
ten RandomForestClassifier (n_estimators=20) models trained independently per
client per round for 20 rounds; the differential-privacy Gaussian noise call
was invoked and its result thrown away; a heuristic label-flipping procedure
was applied to predictions instead; the ten clients' predictions were
combined by majority vote on the shared test set (no FedAvg on weights); and
the reported total privacy budget is the per-round nominal epsilon with no
composition. The paper's Section III-C describes MLP + DP-SGD + FedAvg + RDP
composition. None of that ran for these rows.

There is one additional problem with the sensitivity plot backing this
region of the analysis: for epsilon <= approximately 1.5, the heuristic
`min(0.49, sigma/(sigma+3))` saturates at 0.49, and rows for epsilon in
{0.1, 0.5, 1.0} of `epsilon_sensitivity.csv` are byte-identical. The "utility
collapse at low epsilon" narrative visible in that CSV is a saturation
artifact of the heuristic, not a DP property.

For completeness (this row was not in the audit scope but arose while
tracing the Static ones): the **DQN-Adaptive row of Table III is a hardcoded
constants block in `run_all_baselines.py:118-127`**, whose values come from a
CSV produced by a script (`train_multi_run.py`) that trains one non-federated
non-DP RandomForest and pairs its accuracy/F1 with the synthetic
`environment.py`'s formula-generated `episode_privacy_used` and
`rdp_epsilon`. Its per-class F1 columns (`ddos_f1`, `normal_f1`, `malware_f1`,
`webattack_f1`) are also mislabelled because `evaluation/metrics.CLASS_NAMES`
does not match the alphabetical order the `LabelEncoder` produced; the
number reported as "DDoS F1" is the F1 of the MITM class (244 samples), not
of the DDoS class (9,894 samples).

**Summary of Table III status.** Static rows: real accuracy/F1 values,
computed by a method the paper does not describe. NoDP row: same, without
DP theatre. DQN-Adaptive row: real accuracy/F1 of a non-federated non-DP
non-DQN model, plus a synthetic epsilon, plus mislabelled per-class F1s. No
row in Table III presently reports the quantity its paper description
claims to report.

---

## 7. Files inspected

Code:
- `baselines/run_all_baselines.py`
- `baselines/run_epsilon_sensitivity.py`
- `baselines/static_dp_baseline.py`
- `reinforcement/train_multi_run.py`
- `evaluation/metrics.py`
- `data/preprocess.py`
- `models/dpsgd_federated.py` (only to confirm it is never imported by any
  Static-row or DQN-row producing script)

Artifacts:
- `results/tables/method_comparison_table.csv`
- `results/tables/baseline_all_runs.json`
- `results/tables/fixed_multirun_results.csv`
- `results/tables/epsilon_sensitivity.csv`
- `results/tables/run_42_metrics_edge.json`
- `results/test_set_y.npy` (loaded and analysed with system Python 3.11)
- `results/models/label_encoder.pkl` (loaded to obtain classes_)

Grep evidence for the negative claims:
- `models/dpsgd_federated.py` is imported by exactly three files, none of
  which produced Table III artifacts: `phase2_nonstationary_experiments.py`
  (not run), `reinforcement/dpsgd_rl_env.py` (no artifacts on disk from
  Phase 7), and `reinforcement/dpsgd_rl_env_nonstationary.py` (not run).
- `IIoTClassifier`, `train_client_dpsgd`, `fedavg_aggregate` have zero
  matches under `baselines/`.

## 8. What was not touched

- No file in `baselines/`, `reinforcement/`, `models/`, `evaluation/`, or
  `data/` was modified.
- No result under `results/` was modified, added, or deleted (this document
  is the only write).
- No paper file (`IEEE_*.tex`, `IEEE_*.pdf`) was modified.
- No experiment was rerun.

Awaiting scope decision before any regeneration begins.
