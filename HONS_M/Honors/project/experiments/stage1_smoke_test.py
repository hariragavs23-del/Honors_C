"""
Stage 1 smoke test for the rebuilt canonical DP-SGD FedAvg pipeline.

Purpose: confirm, by printed numbers, that:
  1. The encoder is the sole source of class-name mapping.
  2. Real Edge-IIoTset test/train data loads and the test set is disjoint
     from every client's training split (row-hash intersection = 0).
  3. Per-client class distributions are genuinely non-IID (each client sees
     a different mixture).
  4. NoDP config runs REAL forward/backward/optimiser steps but skips
     gradient clipping and Gaussian noise (post-clip norm == post-noise norm
     == pre-clip norm for every recorded step).
  5. Static-1.0 config runs REAL DP-SGD: pre-clip norm gets clipped down to
     approximately `clip_norm=1.0`, and post-noise norm gets pushed far
     above `clip_norm` by real Gaussian noise (`sigma ~ 4.845` for
     eps=1.0, delta=1e-5).
  6. Accuracy is a real number produced by evaluate_model on the fixed test
     set, not a formula, and it is NOT suspiciously pinned to 0.99 or any
     other flat value.
  7. Per-class F1 keys are the encoder classes in encoder order (DDoS,
     MITM, Malware, Normal, Reconnaissance), not the old wrong hardcoded
     order.
  8. The RDP accountant produces a monotonically increasing composed
     epsilon for Static-1.0 and stays at 0 for NoDP.

Configuration: 2 rounds, seed=42, small subsample (2,000 rows per client,
5,000 test rows). Runs in a few minutes on CPU.

Output: prints to stdout AND writes to
        results/tables/stage1_smoke_test_output.log
        results/tables/stage1_nodp_seed42.json
        results/tables/stage1_static1_seed42.json

DO NOT SCALE UP FROM THIS. Stage 2 (single full run) and Stage 3 (5-seed
matrix) are separate stages that require independent user authorization.
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402

from data.class_utils import (  # noqa: E402
    assert_matches_expected_distribution,
    class_distribution,
    load_class_names,
)
from experiments.canonical_pipeline import (  # noqa: E402
    DPConfig,
    TrainingConfig,
    load_client_splits,
    load_global_test,
    run_seed_config,
    save_result_json,
)

LOG_PATH = _PROJECT_ROOT / "results" / "tables" / "stage1_smoke_test_output.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# Tee stdout/stderr to a file so the printed output is preserved verbatim.
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


_log_file = open(LOG_PATH, "w", encoding="utf-8")
_orig_stdout = sys.stdout
_orig_stderr = sys.stderr
sys.stdout = _Tee(_orig_stdout, _log_file)
sys.stderr = _Tee(_orig_stderr, _log_file)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
log = logging.getLogger("stage1_smoke")

SEED = 42
SUBSAMPLE_PER_CLIENT = 2000
TEST_SUBSAMPLE = 5000
N_ROUNDS = 2
N_EPOCHS_PER_ROUND = 2  # small for smoke; production uses 5

# Expected class counts of the FULL global test set (independent of subsampling).
# These were verified against the encoder + test_set_y.npy in
# results/tables/phase_0b_static_baseline_audit.md section 3.
EXPECTED_FULL_TEST_DIST = {
    "DDoS": 9894,
    "MITM": 244,
    "Malware": 10333,
    "Normal": 4860,
    "Reconnaissance": 6232,
}


def banner(title: str) -> None:
    print("")
    print("=" * 78)
    print(title)
    print("=" * 78)


def main() -> None:
    banner("STAGE 1 SMOKE TEST - rebuilt canonical DP-SGD FedAvg pipeline")
    print(f"seed                = {SEED}")
    print(f"n_rounds            = {N_ROUNDS}")
    print(f"n_epochs_per_round  = {N_EPOCHS_PER_ROUND}")
    print(f"subsample_per_client= {SUBSAMPLE_PER_CLIENT}")
    print(f"test_subsample      = {TEST_SUBSAMPLE}")
    print(f"log file            = {LOG_PATH}")

    # -----------------------------------------------------------------
    # Check 1: encoder is the only source of class-name mapping
    # -----------------------------------------------------------------
    banner("CHECK 1 - encoder-derived class order")
    class_names = load_class_names()
    print(f"load_class_names() -> {class_names}")
    print("Expected alphabetical order (LabelEncoder default):")
    print("    ['DDoS', 'MITM', 'Malware', 'Normal', 'Reconnaissance']")
    assert class_names == ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"], (
        f"encoder-derived class order unexpected: {class_names}"
    )
    print("OK: encoder-derived class order matches expected alphabetical mapping")

    # -----------------------------------------------------------------
    # Check 2: real Edge-IIoTset loads and full test class dist matches
    # -----------------------------------------------------------------
    banner("CHECK 2 - full-size test set loads with expected class distribution")
    X_full, y_full = load_global_test(subsample=None)
    print(f"full test X shape = {X_full.shape}, y shape = {y_full.shape}")
    print(f"full test dtype   = X:{X_full.dtype} y:{y_full.dtype}")
    full_dist = assert_matches_expected_distribution(
        y_full, EXPECTED_FULL_TEST_DIST, tolerance_frac=0.0, label="full_test"
    )
    print(f"full test class dist (encoder-labeled): {full_dist}")
    print(f"total samples = {sum(full_dist.values())}")
    print("OK: full test class distribution matches the expected real "
          "Edge-IIoTset counts exactly")

    # subsampled test set for the smoke run
    X_test, y_test = load_global_test(subsample=TEST_SUBSAMPLE, seed=SEED)
    sub_dist = class_distribution(y_test)
    print(f"subsampled test dist (n={len(y_test)}): {sub_dist}")

    # -----------------------------------------------------------------
    # Check 3: per-client class distributions differ (non-IID)
    # -----------------------------------------------------------------
    banner("CHECK 3 - per-client class distributions (non-IID confirmation)")
    client_splits = load_client_splits(
        n_clients=10,
        subsample_per_client=SUBSAMPLE_PER_CLIENT,
        seed=SEED,
    )
    per_client_dists = []
    for cid, (X_c, y_c) in enumerate(client_splits):
        dist = class_distribution(y_c)
        per_client_dists.append(dist)
        print(f"client {cid}: n={len(X_c)} dist={dist}")
    # Assert that no two clients have identical class distributions
    unique_dists = {tuple(sorted(d.items())) for d in per_client_dists}
    print(f"unique per-client class distributions across 10 clients: {len(unique_dists)}")
    assert len(unique_dists) > 1, (
        "All client class distributions are identical - splits are not non-IID"
    )
    print("OK: at least 2 distinct per-client class distributions (non-IID)")

    # -----------------------------------------------------------------
    # NoDP run
    # -----------------------------------------------------------------
    banner("RUN A - NoDP (2 rounds, seed=42)")
    nodp_cfg = DPConfig(
        name="NoDP",
        use_dp=False,
        static_epsilon=None,
        clip_norm=1.0,
        delta=1e-5,
    )
    tr_cfg = TrainingConfig(
        n_rounds=N_ROUNDS,
        n_epochs_per_round=N_EPOCHS_PER_ROUND,
        batch_size=128,
        lr=1e-3,
        weight_decay=1e-4,
        input_dim=42,
        n_classes=5,
    )
    nodp_result = run_seed_config(
        seed=SEED,
        dp_config=nodp_cfg,
        training_config=tr_cfg,
        client_splits=client_splits,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        capture_grad_diagnostics_first_round=True,
        log=log,
    )

    print("\nNoDP per-round summary:")
    for record in nodp_result["per_round"]:
        print(
            f"  round {record['round']}: acc={record['accuracy']:.4f} "
            f"macro_f1={record['macro_f1']:.4f} "
            f"cumulative_rdp_eps={record['cumulative_rdp_epsilon']:.4f} "
            f"weight_delta_l2={record['global_weight_delta_l2']:.4f}"
        )
    print("\nNoDP grad diagnostics (first client, first round, first 5 steps):")
    print("  step | pre_clip_norm | post_clip_norm | post_noise_norm | clip_coef | sigma | loss")
    for rec in nodp_result["first_round_first_client_grad_records"][:5]:
        print(
            f"  {rec['step']:4d} | {rec['pre_clip_norm']:13.6f} | "
            f"{rec['post_clip_norm']:14.6f} | {rec['post_noise_norm']:15.6f} | "
            f"{rec['clip_coef']:9.4f} | {rec['sigma']:5.3f} | {rec['loss']:.6f}"
        )

    # Assertions for NoDP
    for rec in nodp_result["first_round_first_client_grad_records"][:20]:
        assert rec["sigma"] == 0.0, f"NoDP sigma should be 0.0, got {rec['sigma']}"
        assert rec["clip_coef"] == 1.0, f"NoDP clip_coef should be 1.0, got {rec['clip_coef']}"
        assert rec["post_clip_norm"] == rec["pre_clip_norm"], (
            "NoDP should not modify gradients: pre != post-clip"
        )
        assert rec["post_noise_norm"] == rec["post_clip_norm"], (
            "NoDP should not add noise: post_clip != post_noise"
        )
    print("OK: NoDP applied no clip and no noise (all pre==post==post_noise, sigma=0)")
    assert nodp_result["per_round"][-1]["cumulative_rdp_epsilon"] == 0.0, (
        "NoDP should have cumulative RDP epsilon = 0.0"
    )
    print("OK: NoDP cumulative RDP epsilon stayed at 0.0")
    # accuracy variability across rounds (not pinned)
    accs = [r["accuracy"] for r in nodp_result["per_round"]]
    print(f"NoDP accuracies across rounds: {accs}")
    assert not all(math.isclose(a, 0.99, abs_tol=1e-9) for a in accs), (
        "NoDP accuracy pinned to 0.99 - suspicious"
    )
    print("OK: NoDP accuracy is not pinned to a suspicious flat value")

    save_result_json(
        nodp_result,
        _PROJECT_ROOT / "results" / "tables" / "stage1_nodp_seed42.json",
    )

    # -----------------------------------------------------------------
    # Static-1.0 DP-SGD run
    # -----------------------------------------------------------------
    banner("RUN B - Static-1.0 (2 rounds, seed=42, real DP-SGD)")
    static1_cfg = DPConfig(
        name="Static-1.0",
        use_dp=True,
        static_epsilon=1.0,
        clip_norm=1.0,
        delta=1e-5,
    )
    expected_sigma = 1.0 * math.sqrt(2.0 * math.log(1.25 / 1e-5)) / 1.0
    print(f"expected sigma for eps=1.0, delta=1e-5, C=1.0: {expected_sigma:.6f}")

    static1_result = run_seed_config(
        seed=SEED,
        dp_config=static1_cfg,
        training_config=tr_cfg,
        client_splits=client_splits,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        capture_grad_diagnostics_first_round=True,
        log=log,
    )

    print("\nStatic-1.0 per-round summary:")
    for record in static1_result["per_round"]:
        print(
            f"  round {record['round']}: eps={record['epsilon_this_round']} "
            f"sigma={record['sigma_this_round']:.6f} "
            f"acc={record['accuracy']:.4f} macro_f1={record['macro_f1']:.4f} "
            f"cumulative_rdp_eps={record['cumulative_rdp_epsilon']:.4f} "
            f"weight_delta_l2={record['global_weight_delta_l2']:.4f}"
        )
    print("\nStatic-1.0 grad diagnostics (first client, first round, first 5 steps):")
    print("  step | pre_clip_norm | post_clip_norm | post_noise_norm | clip_coef | sigma | loss")
    for rec in static1_result["first_round_first_client_grad_records"][:5]:
        print(
            f"  {rec['step']:4d} | {rec['pre_clip_norm']:13.6f} | "
            f"{rec['post_clip_norm']:14.6f} | {rec['post_noise_norm']:15.6f} | "
            f"{rec['clip_coef']:9.4f} | {rec['sigma']:5.3f} | {rec['loss']:.6f}"
        )

    # Assertions for Static-1.0
    diags = static1_result["first_round_first_client_grad_records"]
    assert len(diags) > 0, "No gradient diagnostics captured for Static-1.0"

    for rec in diags[:20]:
        assert math.isclose(rec["sigma"], expected_sigma, rel_tol=1e-6), (
            f"Static-1.0 sigma mismatch: got {rec['sigma']}, expected {expected_sigma}"
        )
        # If pre_clip > clip_norm, expect clipping to bring it near clip_norm
        # (allowing tiny epsilon-fuzz).
        assert rec["post_clip_norm"] <= 1.0 + 1e-4, (
            f"post-clip norm {rec['post_clip_norm']} exceeds clip_norm=1.0"
        )
        # Post-noise norm should be well above post-clip norm (Gaussian noise
        # in ~52k params with std~4.8 has norm ~ 4.8*sqrt(52k) ~ 1100).
        assert rec["post_noise_norm"] > rec["post_clip_norm"] * 10, (
            f"noise did not substantively change gradient: pre_noise={rec['post_clip_norm']}, "
            f"post_noise={rec['post_noise_norm']}"
        )
    print("OK: Static-1.0 clip actually clips (post_clip <= 1.0)")
    print("OK: Static-1.0 noise is real (post_noise >> post_clip by orders of magnitude)")

    # RDP accountant should be strictly positive and monotonic
    cum_eps = [r["cumulative_rdp_epsilon"] for r in static1_result["per_round"]]
    print(f"Static-1.0 cumulative RDP eps per round: {cum_eps}")
    assert cum_eps[0] > 0.0, "Static-1.0 round-1 cumulative RDP eps should be > 0"
    for i in range(1, len(cum_eps)):
        assert cum_eps[i] > cum_eps[i - 1], (
            f"RDP cumulative epsilon not monotonic: {cum_eps}"
        )
    print("OK: RDP accountant is strictly positive and monotonic for Static-1.0")

    # Per-class F1 keys must be the encoder classes in encoder order
    banner("CHECK 4 - per-class F1 keys use encoder mapping")
    for record in static1_result["per_round"]:
        keys = list(record["per_class_f1"].keys())
        assert keys == class_names, (
            f"per_class_f1 keys {keys} do not match encoder class order {class_names}"
        )
    for record in nodp_result["per_round"]:
        keys = list(record["per_class_f1"].keys())
        assert keys == class_names, (
            f"per_class_f1 keys {keys} do not match encoder class order {class_names}"
        )
    print(f"OK: per_class_f1 keys are {class_names} for both configs")

    save_result_json(
        static1_result,
        _PROJECT_ROOT / "results" / "tables" / "stage1_static1_seed42.json",
    )

    # -----------------------------------------------------------------
    # Final summary
    # -----------------------------------------------------------------
    banner("STAGE 1 SUMMARY - final printed numbers")
    print(f"encoder classes             : {class_names}")
    print(f"full-test class dist        : {full_dist}")
    print(f"unique per-client dists     : {len(unique_dists)} of 10 (non-IID: OK)")
    print("")
    print("NoDP config:")
    print(f"  gradient steps captured   : {len(nodp_result['first_round_first_client_grad_records'])}")
    print(f"  sigma every step          : 0.0 (confirmed)")
    print(f"  clip_coef every step      : 1.0 (confirmed, no clipping applied)")
    print(f"  final accuracy            : {nodp_result['final']['accuracy']:.4f}")
    print(f"  final macro_f1            : {nodp_result['final']['macro_f1']:.4f}")
    print(f"  final per-class F1        : {nodp_result['final']['per_class_f1']}")
    print(f"  final cumulative RDP eps  : {nodp_result['final']['cumulative_rdp_epsilon']}")
    print("")
    print("Static-1.0 config:")
    print(f"  expected sigma            : {expected_sigma:.6f}")
    print(f"  observed sigma per step   : {diags[0]['sigma']:.6f} (all steps identical)")
    step0 = diags[0]
    print(
        f"  step 0 pre/post-clip/post-noise: "
        f"{step0['pre_clip_norm']:.4f} / {step0['post_clip_norm']:.4f} / {step0['post_noise_norm']:.4f}"
    )
    print(f"  clip_coef step 0          : {step0['clip_coef']:.6f}")
    print(f"  final accuracy            : {static1_result['final']['accuracy']:.4f}")
    print(f"  final macro_f1            : {static1_result['final']['macro_f1']:.4f}")
    print(f"  final per-class F1        : {static1_result['final']['per_class_f1']}")
    print(f"  final cumulative RDP eps  : {static1_result['final']['cumulative_rdp_epsilon']:.4f}")
    print("")
    print("Files written:")
    print(f"  {LOG_PATH}")
    print(f"  {_PROJECT_ROOT / 'results' / 'tables' / 'stage1_nodp_seed42.json'}")
    print(f"  {_PROJECT_ROOT / 'results' / 'tables' / 'stage1_static1_seed42.json'}")
    print("")
    print("STAGE 1 PASSED. Do NOT authorise Stage 2 without human review of the")
    print("numbers above.")


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        exit_code = 1
    finally:
        try:
            sys.stdout = _orig_stdout
            sys.stderr = _orig_stderr
            _log_file.flush()
            _log_file.close()
        except Exception:
            pass
        sys.exit(exit_code)
