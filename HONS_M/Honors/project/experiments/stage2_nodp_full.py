"""
Stage 2: single full-scale run of the canonical DP-SGD FedAvg pipeline.

Locked-in spec (from user, do not change):
    seed                  = 42
    config                = NoDP only (single row this stage)
    n_rounds              = 50               (paper Tmax)
    n_epochs_per_round    = 5                (canonical pipeline default)
    batch_size            = 128              (canonical pipeline default)
    lr                    = 1e-3             (canonical pipeline default)
    weight_decay          = 1e-4             (canonical pipeline default)
    clip_norm (C)         = 1.0              (paper Eq. 1, unchanged)
    delta                 = 1e-5             (unchanged)
    partition             = Dirichlet(alpha=0.5) over full training pool
                            (partition_seed = 42, fixed for all future stages)
    test set              = full 31,563 rows
    row-overlap policy    = REPORT ONLY (fail at >10% overall)
    grad-diag rounds      = {1, 10, 25, 40, 50}, first 5 steps per round

Outputs written on completion:
    results/tables/stage2_nodp_seed42.json      full per-round trace + diagnostics
    results/tables/stage2_nodp_seed42.log       verbatim printed output
    results/tables/stage2_report.md             human-readable report (created by
                                                 a companion script after this run)

STOP CONDITION: user reviews numbers before Stage 3 (5 configs x 5 seeds).
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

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
    analyze_test_train_row_overlap,
    dirichlet_partition,
    load_global_test,
    load_training_pool,
    run_seed_config,
    save_result_json,
)

# ---- Locked spec constants
TRAIN_SEED = 42
PARTITION_SEED = 42
DIRICHLET_ALPHA = 0.5
N_CLIENTS = 10
N_ROUNDS = 50
N_EPOCHS_PER_ROUND = 5
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
CLIP_NORM = 1.0
DELTA = 1e-5
CAPTURE_ROUNDS = [1, 10, 25, 40, 50]
CAPTURE_STEPS_PER_ROUND = 5

EXPECTED_FULL_TEST_DIST = {
    "DDoS": 9894,
    "MITM": 244,
    "Malware": 10333,
    "Normal": 4860,
    "Reconnaissance": 6232,
}

LOG_PATH = _PROJECT_ROOT / "results" / "tables" / "stage2_nodp_seed42.log"
JSON_PATH = _PROJECT_ROOT / "results" / "tables" / "stage2_nodp_seed42.json"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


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
log = logging.getLogger("stage2_nodp")


def banner(t: str) -> None:
    print("")
    print("=" * 78)
    print(t)
    print("=" * 78)


def main() -> None:
    t_start = time.perf_counter()

    banner("STAGE 2 - NoDP full scale (seed=42, 50 rounds, Dirichlet alpha=0.5)")
    print(f"train_seed          = {TRAIN_SEED}")
    print(f"partition_seed      = {PARTITION_SEED}")
    print(f"dirichlet_alpha     = {DIRICHLET_ALPHA}")
    print(f"n_clients           = {N_CLIENTS}")
    print(f"n_rounds            = {N_ROUNDS}")
    print(f"n_epochs_per_round  = {N_EPOCHS_PER_ROUND}")
    print(f"batch_size          = {BATCH_SIZE}")
    print(f"lr                  = {LR}")
    print(f"weight_decay        = {WEIGHT_DECAY}")
    print(f"clip_norm (C)       = {CLIP_NORM}  (unchanged from Stage 1)")
    print(f"delta               = {DELTA}")
    print(f"capture rounds      = {CAPTURE_ROUNDS} (first {CAPTURE_STEPS_PER_ROUND} steps each)")
    print(f"log path            = {LOG_PATH}")
    print(f"json path           = {JSON_PATH}")

    class_names = load_class_names()
    print(f"\nencoder class order: {class_names}")

    # ---- Load full training pool
    banner("LOAD - full training pool")
    t0 = time.perf_counter()
    X_pool, y_pool = load_training_pool(n_clients=N_CLIENTS)
    print(f"pool X shape = {X_pool.shape}  y shape = {y_pool.shape}")
    pool_dist = class_distribution(y_pool)
    print(f"pool class distribution (encoder-labeled): {pool_dist}")
    print(f"pool load wallclock: {time.perf_counter() - t0:.2f}s")

    # ---- Dirichlet(alpha=0.5) partition
    banner("PARTITION - Dirichlet(alpha=0.5) over full pool")
    t0 = time.perf_counter()
    client_splits, partition_meta = dirichlet_partition(
        X_pool,
        y_pool,
        n_clients=N_CLIENTS,
        alpha=DIRICHLET_ALPHA,
        seed=PARTITION_SEED,
        min_samples_per_client=1,
    )
    print(f"partition wallclock: {time.perf_counter() - t0:.2f}s")
    print(f"per-client sizes: {partition_meta['per_client_sizes']}")
    print(f"per-client size range: min={min(partition_meta['per_client_sizes'])}, "
          f"max={max(partition_meta['per_client_sizes'])}, "
          f"total={sum(partition_meta['per_client_sizes'])}")
    print("per-client class distribution (encoder order):")
    for k, (_Xk, yk) in enumerate(client_splits):
        print(f"  client {k}: n={len(yk):>6}  {class_distribution(yk)}")

    # ---- Load full test set
    banner("LOAD - full held-out test set (31,563 rows expected)")
    X_test, y_test = load_global_test(subsample=None)
    print(f"test X shape = {X_test.shape}  y shape = {y_test.shape}")
    test_dist = assert_matches_expected_distribution(
        y_test, EXPECTED_FULL_TEST_DIST, tolerance_frac=0.0, label="stage2_full_test"
    )
    print(f"test class distribution (encoder-labeled): {test_dist}")

    # ---- Explicit row-overlap check on the FULL data (before any training)
    banner("INTEGRITY - row-overlap check on full training pool vs full test set")
    t0 = time.perf_counter()
    overlap_report = analyze_test_train_row_overlap(
        X_test, client_splits, max_overlap_frac=0.10, log=log
    )
    print(f"row-overlap wallclock: {time.perf_counter() - t0:.2f}s")
    print(f"overall_overlap_frac = {overlap_report['overall_overlap_frac']:.6f}")
    print(f"n_test_rows          = {overlap_report['n_test_rows']}")
    print(f"n_test_unique_hashes = {overlap_report['n_test_unique_hashes']}")
    print(f"n_test_internal_duplicates = {overlap_report['n_test_internal_duplicates']}")

    # ---- Run: NoDP, 50 rounds
    banner("RUN - NoDP, 50 rounds")
    nodp_cfg = DPConfig(
        name="NoDP",
        use_dp=False,
        static_epsilon=None,
        clip_norm=CLIP_NORM,
        delta=DELTA,
    )
    tr_cfg = TrainingConfig(
        n_rounds=N_ROUNDS,
        n_epochs_per_round=N_EPOCHS_PER_ROUND,
        batch_size=BATCH_SIZE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        input_dim=42,
        n_classes=5,
    )
    print(f"expected total gradient steps: ~{sum(N_EPOCHS_PER_ROUND * ((n + BATCH_SIZE - 1)//BATCH_SIZE) for n in partition_meta['per_client_sizes']) * N_ROUNDS}")

    t_train_start = time.perf_counter()
    result = run_seed_config(
        seed=TRAIN_SEED,
        dp_config=nodp_cfg,
        training_config=tr_cfg,
        client_splits=client_splits,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        epsilon_schedule=None,
        capture_grad_diagnostics_first_round=False,
        grad_diag_capture_rounds=CAPTURE_ROUNDS,
        grad_diag_capture_first_n_steps=CAPTURE_STEPS_PER_ROUND,
        log=log,
    )
    t_train_end = time.perf_counter()
    train_wallclock = t_train_end - t_train_start

    # ---- Post-hoc analysis
    banner("POST-HOC ANALYSIS")

    acc_series = [r["accuracy"] for r in result["per_round"]]
    macro_series = [r["macro_f1"] for r in result["per_round"]]
    weighted_series = [r["weighted_f1"] for r in result["per_round"]]
    delta_l2_series = [r["global_weight_delta_l2"] for r in result["per_round"]]

    unique_accs = len(set(round(a, 10) for a in acc_series))
    unique_macros = len(set(round(a, 10) for a in macro_series))
    print(f"distinct accuracy values across {N_ROUNDS} rounds:  {unique_accs}")
    print(f"distinct macro-F1 values across {N_ROUNDS} rounds:  {unique_macros}")

    # Flatline check: are consecutive rounds identical?
    flatline_pairs = sum(
        1
        for i in range(1, len(acc_series))
        if math.isclose(acc_series[i], acc_series[i - 1], abs_tol=1e-9)
    )
    print(f"consecutive-round identical-accuracy pairs (potential flatline): {flatline_pairs}")

    # Print per-round trace
    banner("PER-ROUND TRACE (full 50 rounds)")
    print(f"{'round':>5} | {'acc':>7} | {'macro_f1':>8} | {'weighted_f1':>11} | "
          f"{'delta_l2':>9} | {'DDoS':>6} | {'MITM':>6} | {'Malware':>7} | "
          f"{'Normal':>6} | {'Recon':>6}")
    for record in result["per_round"]:
        pc = record["per_class_f1"]
        print(
            f"{record['round']:>5} | {record['accuracy']:>7.4f} | "
            f"{record['macro_f1']:>8.4f} | {record['weighted_f1']:>11.4f} | "
            f"{record['global_weight_delta_l2']:>9.4f} | "
            f"{pc.get('DDoS', 0.0):>6.4f} | "
            f"{pc.get('MITM', 0.0):>6.4f} | "
            f"{pc.get('Malware', 0.0):>7.4f} | "
            f"{pc.get('Normal', 0.0):>6.4f} | "
            f"{pc.get('Reconnaissance', 0.0):>6.4f}"
        )

    banner("GRADIENT DIAGNOSTICS (client 0, first 5 steps of selected rounds)")
    print("Purpose: track pre-clip norm across training to see whether clip binds.")
    multi = result.get("multi_round_first_client_grad_records", {})
    for rnd in sorted(multi.keys(), key=int):
        print(f"\nRound {rnd}:")
        print("  step | pre_clip_norm | post_clip_norm | post_noise_norm | clip_coef | sigma | loss")
        for rec in multi[rnd]:
            print(
                f"  {rec['step']:>4} | {rec['pre_clip_norm']:>13.6f} | "
                f"{rec['post_clip_norm']:>14.6f} | {rec['post_noise_norm']:>15.6f} | "
                f"{rec['clip_coef']:>9.6f} | {rec['sigma']:>5.3f} | {rec['loss']:.6f}"
            )

    # ---- Save JSON
    result["_wallclock"] = {
        "train_seconds": train_wallclock,
        "train_hms": time.strftime("%H:%M:%S", time.gmtime(train_wallclock)),
        "total_seconds_including_setup": time.perf_counter() - t_start,
    }
    result["_partition_meta"] = partition_meta
    result["_row_overlap_report"] = overlap_report
    save_result_json(result, JSON_PATH)

    banner("WALL-CLOCK REPORT")
    print(f"training wallclock (50 rounds, 1 seed, NoDP, full data): "
          f"{train_wallclock:.1f}s  = {time.strftime('%H:%M:%S', time.gmtime(train_wallclock))}")
    print(f"total wallclock including setup+integrity+partition:    "
          f"{time.perf_counter() - t_start:.1f}s")

    # Rough Stage 3 projection: 5 configs x 5 seeds
    stage3_seconds = train_wallclock * 5 * 5
    stage3_hms = time.strftime("%H:%M:%S", time.gmtime(stage3_seconds))
    print("")
    print(f"PROJECTED Stage 3 cost (5 configs x 5 seeds x this-run wallclock):")
    print(f"  ~{stage3_seconds:.0f}s  = ~{stage3_hms}  = ~{stage3_seconds/3600:.1f} hours")
    print("  (linear projection; DQN-Adaptive will be slower per-seed due to")
    print("   additional agent training; treat this as a LOWER bound)")

    banner("STAGE 2 DONE - stop and report")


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
