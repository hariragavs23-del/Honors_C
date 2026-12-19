"""
Sigma-calibration comparison run: Static-9.68, seed 42, full scale.

Purpose
-------
Compare, on identical data + identical partition + identical training seed,
the two sigma-selection strategies:

- LEGACY (archived): paper Eq. 1 applied once per round and reused at every
  gradient step. Produces
      sigma = clip_norm * sqrt(2*ln(1.25/delta)) / epsilon
  For Static-9.68 with delta=1e-5, C=1.0 -> sigma = 0.5005.
  Real 1-round composed epsilon under this sigma is ~11.44 (18% over target),
  50-round cumulative ~165 (17x the nominal per-round target). Numbers
  reported at
      results/tables/archive_uncalibrated_sigma/stage3_Static_9_68_seed42.json

- CALIBRATED (new default): sigma is chosen per round via binary search
  over the same RenyiPrivacyAccountant machinery so that the round's
  RDP-composed epsilon equals the target 9.68 exactly. For the Stage 3a
  partition topology this gives sigma = 0.5710. 50-round cumulative
  epsilon at this calibrated sigma is ~133 (vs 165 legacy).

Everything else is byte-identical to the archived run: same Dirichlet(alpha=
0.5, partition_seed=42), same training seed 42, same clients, same test
set, same n_rounds=50, n_epochs=5, batch=128, lr=1e-3, C=1.0, delta=1e-5.

Outputs
-------
- results/tables/stage3_calibrated_Static_9_68_seed42.json
- results/tables/stage3a_sigma_calibration_comparison.log
- results/tables/stage3a_sigma_calibration_report.md    (companion, written
  after this run completes)

STOP condition: the entire Stage 3a Static matrix stays paused until this
comparison is reviewed. Do not restart Static-1.0/5.0/9.68 seeds without
explicit user approval.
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

from data.class_utils import class_distribution, load_class_names  # noqa: E402
from experiments.canonical_pipeline import (  # noqa: E402
    DPConfig,
    TrainingConfig,
    _round_composed_epsilon,
    calibrate_sigma_for_round,
    dirichlet_partition,
    load_global_test,
    load_training_pool,
    run_seed_config,
    save_result_json,
)

# Locked spec (mirrors Stage 3a exactly; the ONLY change is use_sigma_calibration)
SEED = 42
TARGET_EPSILON = 9.68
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

TABLES_DIR = _PROJECT_ROOT / "results" / "tables"
LOG_PATH = TABLES_DIR / "stage3a_sigma_calibration_comparison.log"
JSON_PATH = TABLES_DIR / "stage3_calibrated_Static_9_68_seed42.json"
ARCHIVE_PATH = TABLES_DIR / "archive_uncalibrated_sigma" / "stage3_Static_9_68_seed42.json"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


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
log = logging.getLogger("stage3a_calib_cmp")


def banner(t: str) -> None:
    print("")
    print("=" * 78)
    print(t)
    print("=" * 78)


def main() -> None:
    t_start = time.perf_counter()

    banner("STAGE 3a - sigma-calibration comparison run")
    print(f"config              = Static-{TARGET_EPSILON} (seed=42)")
    print(f"n_rounds            = {N_ROUNDS} (paper Tmax)")
    print(f"n_epochs_per_round  = {N_EPOCHS_PER_ROUND}")
    print(f"partition           = Dirichlet(alpha={DIRICHLET_ALPHA}, seed={PARTITION_SEED})")
    print(f"clip_norm C         = {CLIP_NORM}")
    print(f"delta               = {DELTA}")
    print(f"                    (unchanged from Stage 3a)")
    print(f"use_sigma_calibration = True   (this is the fix)")
    print(f"archived legacy run : {ARCHIVE_PATH}")
    print(f"output              : {JSON_PATH}")
    print(f"log                 : {LOG_PATH}")

    class_names = load_class_names()
    print(f"\nencoder class order: {class_names}")

    # ---- Data + partition (byte-identical to Stage 3a)
    banner("DATA + PARTITION")
    X_pool, y_pool = load_training_pool(n_clients=N_CLIENTS)
    print(f"pool: X={X_pool.shape} dist={class_distribution(y_pool)}")

    client_splits, partition_meta = dirichlet_partition(
        X_pool, y_pool,
        n_clients=N_CLIENTS,
        alpha=DIRICHLET_ALPHA,
        seed=PARTITION_SEED,
        min_samples_per_client=1,
    )
    print(f"per-client sizes: {partition_meta['per_client_sizes']}")

    X_test, y_test = load_global_test(subsample=None)
    print(f"test: X={X_test.shape} dist={class_distribution(y_test)}")

    # ---- Show sigma comparison table BEFORE running
    banner("SIGMA COMPARISON at target epsilon = 9.68")
    per_client_n = [
        N_EPOCHS_PER_ROUND * math.ceil(n / BATCH_SIZE)
        for n in partition_meta["per_client_sizes"]
    ]
    per_client_q = [
        BATCH_SIZE / n for n in partition_meta["per_client_sizes"]
    ]
    total_steps = sum(per_client_n)
    print(f"per-client n_steps per round: {per_client_n}  (total {total_steps})")
    print(f"per-client sampling rate q  : {[round(q, 4) for q in per_client_q]}")

    sigma_legacy = float(
        CLIP_NORM * math.sqrt(2.0 * math.log(1.25 / DELTA)) / TARGET_EPSILON
    )
    eps_legacy_1rd = _round_composed_epsilon(
        sigma_legacy, per_client_n, per_client_q, DELTA
    )

    sigma_calibrated = calibrate_sigma_for_round(
        TARGET_EPSILON, per_client_n, per_client_q, DELTA
    )
    eps_calibrated_1rd = _round_composed_epsilon(
        sigma_calibrated, per_client_n, per_client_q, DELTA
    )

    def cumulative_eps(sigma: float, n_rounds: int) -> float:
        return _round_composed_epsilon(
            sigma,
            [s * n_rounds for s in per_client_n],
            per_client_q,
            DELTA,
        )

    eps_legacy_50rd = cumulative_eps(sigma_legacy, N_ROUNDS)
    eps_calibrated_50rd = cumulative_eps(sigma_calibrated, N_ROUNDS)

    print("")
    print(f"{'mode':<12} | {'sigma':>10} | {'1-rd eps':>10} | {'50-rd eps':>10}")
    print(f"{'-' * 12}-+-{'-' * 10}-+-{'-' * 10}-+-{'-' * 10}")
    print(f"{'legacy Eq.1':<12} | {sigma_legacy:>10.6f} | {eps_legacy_1rd:>10.4f} | {eps_legacy_50rd:>10.4f}")
    print(f"{'calibrated':<12} | {sigma_calibrated:>10.6f} | {eps_calibrated_1rd:>10.4f} | {eps_calibrated_50rd:>10.4f}")
    print("")
    print(f"noise ratio (calibrated/legacy)  = {sigma_calibrated / sigma_legacy:.4f}x  "
          f"(1.0 = same noise; >1 = more noise)")
    print(f"1-rd eps improvement (legacy - calibrated) = {eps_legacy_1rd - eps_calibrated_1rd:.4f}")
    print(f"50-rd cum eps improvement (legacy - calibrated) = {eps_legacy_50rd - eps_calibrated_50rd:.4f}")

    # ---- Run: Static-9.68 seed 42 with calibration ON
    banner(f"RUN - Static-{TARGET_EPSILON} seed={SEED} use_sigma_calibration=True")
    dp_cfg = DPConfig(
        name=f"Static-{TARGET_EPSILON}",
        use_dp=True,
        static_epsilon=TARGET_EPSILON,
        clip_norm=CLIP_NORM,
        delta=DELTA,
        use_sigma_calibration=True,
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

    t_run_start = time.perf_counter()
    result = run_seed_config(
        seed=SEED,
        dp_config=dp_cfg,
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
    run_wall = time.perf_counter() - t_run_start

    result["_wallclock"] = {
        "run_seconds": run_wall,
        "run_hms": time.strftime("%H:%M:%S", time.gmtime(run_wall)),
    }
    result["_partition_meta"] = partition_meta
    result["_sigma_comparison"] = {
        "target_epsilon": TARGET_EPSILON,
        "sigma_legacy_eq1": sigma_legacy,
        "sigma_calibrated": sigma_calibrated,
        "predicted_1_round_epsilon_legacy": eps_legacy_1rd,
        "predicted_1_round_epsilon_calibrated": eps_calibrated_1rd,
        "predicted_50_round_epsilon_legacy": eps_legacy_50rd,
        "predicted_50_round_epsilon_calibrated": eps_calibrated_50rd,
        "per_client_n_steps": per_client_n,
        "per_client_sampling_rate": per_client_q,
    }
    save_result_json(result, JSON_PATH)

    # ---- Side-by-side comparison against archived legacy run
    banner("SIDE-BY-SIDE COMPARISON vs archived legacy run")
    if not ARCHIVE_PATH.exists():
        print(f"WARNING: archived legacy run not found at {ARCHIVE_PATH}")
        print("skipping side-by-side comparison; only new run is reported")
    else:
        with open(ARCHIVE_PATH, "r", encoding="utf-8") as f:
            archived = json.load(f)

        legacy_rounds = archived["per_round"]
        new_rounds = result["per_round"]

        print(f"{'rnd':>3} | "
              f"{'lgc_sig':>7} {'lgc_acc':>7} {'lgc_mf1':>7} {'lgc_cumE':>8} | "
              f"{'cal_sig':>7} {'cal_acc':>7} {'cal_mf1':>7} {'cal_cumE':>8} | "
              f"{'dAcc':>6} {'dMf1':>6} {'dCumE':>7}")
        for i in range(min(len(legacy_rounds), len(new_rounds))):
            L = legacy_rounds[i]
            N = new_rounds[i]
            d_acc = N["accuracy"] - L["accuracy"]
            d_mf1 = N["macro_f1"] - L["macro_f1"]
            d_cum = N["cumulative_rdp_epsilon"] - L["cumulative_rdp_epsilon"]
            print(
                f"{i+1:>3} | "
                f"{L['sigma_this_round']:>7.4f} {L['accuracy']:>7.4f} "
                f"{L['macro_f1']:>7.4f} {L['cumulative_rdp_epsilon']:>8.4f} | "
                f"{N['sigma_this_round']:>7.4f} {N['accuracy']:>7.4f} "
                f"{N['macro_f1']:>7.4f} {N['cumulative_rdp_epsilon']:>8.4f} | "
                f"{d_acc:>+6.4f} {d_mf1:>+6.4f} {d_cum:>+7.3f}"
            )

        # Summary stats
        L_final = legacy_rounds[-1]
        N_final = new_rounds[-1]
        print("")
        print("FINAL ROUND SUMMARY:")
        print(f"                       legacy       calibrated    delta")
        print(f"  accuracy           : {L_final['accuracy']:.4f}      {N_final['accuracy']:.4f}       "
              f"{N_final['accuracy'] - L_final['accuracy']:+.4f}")
        print(f"  macro_f1           : {L_final['macro_f1']:.4f}      {N_final['macro_f1']:.4f}       "
              f"{N_final['macro_f1'] - L_final['macro_f1']:+.4f}")
        print(f"  weighted_f1        : {L_final['weighted_f1']:.4f}      {N_final['weighted_f1']:.4f}       "
              f"{N_final['weighted_f1'] - L_final['weighted_f1']:+.4f}")
        print(f"  cum_rdp_epsilon    : {L_final['cumulative_rdp_epsilon']:.4f}    {N_final['cumulative_rdp_epsilon']:.4f}     "
              f"{N_final['cumulative_rdp_epsilon'] - L_final['cumulative_rdp_epsilon']:+.4f}")
        print(f"  sigma_this_round   : {L_final['sigma_this_round']:.4f}      {N_final['sigma_this_round']:.4f}       "
              f"{N_final['sigma_this_round'] - L_final['sigma_this_round']:+.4f}")

        print("")
        print(f"per-class F1 (final round):")
        for cn in class_names:
            L_f1 = L_final["per_class_f1"].get(cn, float("nan"))
            N_f1 = N_final["per_class_f1"].get(cn, float("nan"))
            print(f"  {cn:<15}: legacy={L_f1:.4f}  calibrated={N_f1:.4f}  delta={N_f1 - L_f1:+.4f}")

        # Save comparison to a compact JSON for the report generator
        comp_out = {
            "target_epsilon": TARGET_EPSILON,
            "seed": SEED,
            "n_rounds": N_ROUNDS,
            "legacy_final": L_final,
            "calibrated_final": N_final,
            "sigma_comparison": result["_sigma_comparison"],
            "legacy_per_round": legacy_rounds,
            "calibrated_per_round": new_rounds,
        }
        cmp_json = TABLES_DIR / "stage3a_sigma_calibration_comparison.json"
        with open(cmp_json, "w", encoding="utf-8") as f:
            json.dump(comp_out, f, indent=2, default=str)
        print(f"\nsaved side-by-side JSON: {cmp_json}")

    banner("STAGE 3a SIGMA-CALIBRATION COMPARISON DONE")
    print(f"total wallclock (this run): {run_wall:.1f}s = "
          f"{time.strftime('%H:%M:%S', time.gmtime(run_wall))}")
    print(f"total wallclock (incl setup): {time.perf_counter() - t_start:.1f}s")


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
