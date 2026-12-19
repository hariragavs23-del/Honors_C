."""
Stage 3a: full-scale static-baseline matrix (NoDP, Static-1.0, Static-5.0,
Static-9.68) x 5 seeds ({42, 123, 456, 789, 2024}).

Same canonical pipeline used in Stage 2, unchanged. Same Dirichlet(alpha=0.5,
partition_seed=42) partition across ALL runs (fixed data partition; training
seed varies to measure DP-SGD stochastic variance, not partition variance).
Real defaults: n_epochs=5, batch=128, lr=1e-3, C=1.0, delta=1e-5.

Per-seed JSON artifacts are written under results/tables/stage3_<config>_seed<seed>.json
so that a mid-run interruption never destroys completed work; the driver
skips any run whose output already exists (resume support).

After each config finishes all 5 seeds, a partial mean+/-std summary is
written to results/tables/stage3a_static_summary.csv so the user can inspect
intermediate progress without waiting for the full 6-8 hour matrix to
complete.

Wall-clock projection based on Stage 2: 4 x 5 x ~19 minutes ~= 6.3 hours.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402

from data.class_utils import class_distribution, load_class_names  # noqa: E402
from experiments.canonical_pipeline import (  # noqa: E402
    DPConfig,
    TrainingConfig,
    dirichlet_partition,
    load_global_test,
    load_training_pool,
    run_seed_config,
    save_result_json,
)

# Locked spec (mirrors Stage 2 exactly)
CONFIGS_SPEC = [
    ("NoDP", False, None),
    ("Static-1.0", True, 1.0),
    ("Static-5.0", True, 5.0),
    ("Static-9.68", True, 9.68),
]
SEEDS = [42, 123, 456, 789, 2024]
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
TABLES_DIR.mkdir(parents=True, exist_ok=True)
DRIVER_LOG_PATH = TABLES_DIR / "stage3a_driver.log"
SUMMARY_CSV_PATH = TABLES_DIR / "stage3a_static_summary.csv"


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


_driver_log = open(DRIVER_LOG_PATH, "w", encoding="utf-8")
_orig_stdout = sys.stdout
_orig_stderr = sys.stderr
sys.stdout = _Tee(_orig_stdout, _driver_log)
sys.stderr = _Tee(_orig_stderr, _driver_log)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
log = logging.getLogger("stage3a")


def config_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def output_path(config_name: str, seed: int) -> Path:
    return TABLES_DIR / f"stage3_{config_slug(config_name)}_seed{seed}.json"


def write_summary_csv(completed_results: Dict[str, List[Dict[str, Any]]]) -> None:
    """Aggregate mean+/-std for every (config with at least 1 completed seed)."""
    rows: List[str] = []
    header = (
        "config,use_dp,static_epsilon,n_seeds,"
        "accuracy_mean,accuracy_std,macro_f1_mean,macro_f1_std,"
        "weighted_f1_mean,weighted_f1_std,"
        "cumulative_rdp_epsilon_mean,cumulative_rdp_epsilon_std,"
        "DDoS_f1_mean,DDoS_f1_std,"
        "MITM_f1_mean,MITM_f1_std,"
        "Malware_f1_mean,Malware_f1_std,"
        "Normal_f1_mean,Normal_f1_std,"
        "Reconnaissance_f1_mean,Reconnaissance_f1_std,"
        "seeds_completed"
    )
    rows.append(header)
    for config_name, _use_dp, static_eps in CONFIGS_SPEC:
        results = completed_results.get(config_name, [])
        if not results:
            continue
        finals = [r["final"] for r in results]
        accs = [r["accuracy"] for r in finals]
        macros = [r["macro_f1"] for r in finals]
        weighteds = [r["weighted_f1"] for r in finals]
        rdps = [r["cumulative_rdp_epsilon"] for r in finals]
        per_class_by_name: Dict[str, List[float]] = {}
        for f in finals:
            for cname, v in f["per_class_f1"].items():
                per_class_by_name.setdefault(cname, []).append(v)

        def mean_std(vals):
            if not vals:
                return (float("nan"), float("nan"))
            return (float(np.mean(vals)), float(np.std(vals, ddof=0)))

        acc_m, acc_s = mean_std(accs)
        mac_m, mac_s = mean_std(macros)
        w_m, w_s = mean_std(weighteds)
        rdp_m, rdp_s = mean_std(rdps)
        per_class_stats = {}
        for cname in ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]:
            m, s = mean_std(per_class_by_name.get(cname, []))
            per_class_stats[cname] = (m, s)

        seeds_completed = ";".join(str(r["seed"]) for r in results)
        row = (
            f"{config_name},"
            f"{results[0]['config']['use_dp']},"
            f"{static_eps if static_eps is not None else ''},"
            f"{len(results)},"
            f"{acc_m:.6f},{acc_s:.6f},"
            f"{mac_m:.6f},{mac_s:.6f},"
            f"{w_m:.6f},{w_s:.6f},"
            f"{rdp_m:.6f},{rdp_s:.6f},"
            f"{per_class_stats['DDoS'][0]:.6f},{per_class_stats['DDoS'][1]:.6f},"
            f"{per_class_stats['MITM'][0]:.6f},{per_class_stats['MITM'][1]:.6f},"
            f"{per_class_stats['Malware'][0]:.6f},{per_class_stats['Malware'][1]:.6f},"
            f"{per_class_stats['Normal'][0]:.6f},{per_class_stats['Normal'][1]:.6f},"
            f"{per_class_stats['Reconnaissance'][0]:.6f},{per_class_stats['Reconnaissance'][1]:.6f},"
            f"{seeds_completed}"
        )
        rows.append(row)

    with open(SUMMARY_CSV_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")


def load_existing_result(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        log.warning("failed to reload %s: %s (will re-run)", path, e)
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-run even if output exists")
    args = parser.parse_args()

    print("=" * 78)
    print("STAGE 3a - static full matrix")
    print("=" * 78)
    print(f"configs         : {[c[0] for c in CONFIGS_SPEC]}")
    print(f"seeds           : {SEEDS}")
    print(f"partition_seed  : {PARTITION_SEED}")
    print(f"dirichlet_alpha : {DIRICHLET_ALPHA}")
    print(f"n_rounds        : {N_ROUNDS}")
    print(f"n_epochs/round  : {N_EPOCHS_PER_ROUND}")
    print(f"batch_size      : {BATCH_SIZE}")
    print(f"lr              : {LR}")
    print(f"C (clip_norm)   : {CLIP_NORM}")
    print(f"delta           : {DELTA}")
    print(f"output dir      : {TABLES_DIR}")
    print(f"driver log      : {DRIVER_LOG_PATH}")
    print(f"summary CSV     : {SUMMARY_CSV_PATH}")
    print(f"resume mode     : {'off (force)' if args.force else 'on (skip existing)'}")

    class_names = load_class_names()
    print(f"encoder class order: {class_names}")

    # ---- Load data once, reuse across all 20 runs
    t0 = time.perf_counter()
    X_pool, y_pool = load_training_pool(n_clients=N_CLIENTS)
    log.info("training pool loaded: shape=%s pool_dist=%s time=%.2fs",
             X_pool.shape, class_distribution(y_pool), time.perf_counter() - t0)

    t0 = time.perf_counter()
    client_splits, partition_meta = dirichlet_partition(
        X_pool, y_pool,
        n_clients=N_CLIENTS,
        alpha=DIRICHLET_ALPHA,
        seed=PARTITION_SEED,
        min_samples_per_client=1,
    )
    log.info("dirichlet partition (alpha=%.2f seed=%d): per-client sizes=%s time=%.2fs",
             DIRICHLET_ALPHA, PARTITION_SEED, partition_meta["per_client_sizes"],
             time.perf_counter() - t0)

    X_test, y_test = load_global_test(subsample=None)
    log.info("test set loaded: shape=%s dist=%s",
             X_test.shape, class_distribution(y_test))

    tr_cfg = TrainingConfig(
        n_rounds=N_ROUNDS,
        n_epochs_per_round=N_EPOCHS_PER_ROUND,
        batch_size=BATCH_SIZE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        input_dim=42,
        n_classes=5,
    )

    completed: Dict[str, List[Dict[str, Any]]] = {c[0]: [] for c in CONFIGS_SPEC}

    # ---- Load any already-completed results before starting
    for config_name, _use_dp, _eps in CONFIGS_SPEC:
        for seed in SEEDS:
            path = output_path(config_name, seed)
            existing = load_existing_result(path) if not args.force else None
            if existing is not None:
                completed[config_name].append(existing)
                log.info("[resume] loaded existing %s", path.name)

    # Write initial summary from resumed runs (if any)
    write_summary_csv(completed)

    t_matrix_start = time.perf_counter()

    for config_name, use_dp, static_eps in CONFIGS_SPEC:
        dp_cfg = DPConfig(
            name=config_name,
            use_dp=use_dp,
            static_epsilon=static_eps,
            clip_norm=CLIP_NORM,
            delta=DELTA,
        )
        for seed in SEEDS:
            out_path = output_path(config_name, seed)
            if out_path.exists() and not args.force:
                log.info("[skip] %s already exists", out_path.name)
                continue

            print("")
            print("+" + "-" * 76 + "+")
            print(f"| RUNNING: config={config_name}  seed={seed}")
            print("+" + "-" * 76 + "+")

            t_run_start = time.perf_counter()
            result = run_seed_config(
                seed=seed,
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
            t_run_end = time.perf_counter()
            run_wallclock = t_run_end - t_run_start

            result["_partition_meta"] = partition_meta
            result["_wallclock"] = {
                "run_seconds": run_wallclock,
                "run_hms": time.strftime("%H:%M:%S", time.gmtime(run_wallclock)),
            }
            save_result_json(result, out_path)
            completed[config_name].append(result)
            write_summary_csv(completed)

            elapsed = time.perf_counter() - t_matrix_start
            n_done = sum(len(v) for v in completed.values())
            n_total = len(CONFIGS_SPEC) * len(SEEDS)
            log.info(
                "[done] %s seed=%d in %.1fs. matrix progress: %d/%d complete, "
                "elapsed %.1fs (%.1f min)",
                config_name, seed, run_wallclock, n_done, n_total,
                elapsed, elapsed / 60,
            )

        # Extra summary after each config finishes
        write_summary_csv(completed)
        print(f"\n=== config {config_name}: all {len(SEEDS)} seeds done ===")

    total_elapsed = time.perf_counter() - t_matrix_start
    print("")
    print("=" * 78)
    print(f"STAGE 3a COMPLETE. total wallclock = {total_elapsed:.1f}s "
          f"= {time.strftime('%H:%M:%S', time.gmtime(total_elapsed))}")
    print(f"summary CSV: {SUMMARY_CSV_PATH}")
    print(f"per-run JSONs: {TABLES_DIR}/stage3_*_seed*.json")
    print("=" * 78)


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
            _driver_log.flush()
            _driver_log.close()
        except Exception:
            pass
        sys.exit(exit_code)
