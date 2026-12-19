"""
Full static matrix on the corrected DP-SGD core -- the replacement for Table III.

Rows : NoDP, Static-{0.1, 0.5, 1.0, 2.0, 5.0, 10.0}
       (0.1-5.0 is exactly the paper's action set A from Eq. 4; 10.0 extends
        the privacy-utility curve toward the non-private ceiling)
Seeds: 42, 123, 456, 789, 2024

Everything is shared across rows: the Dirichlet(0.5) partition (partition
seed 42, fixed so the data is identical for every row and seed), the model,
the optimiser, the aggregation rule (paper Eq. 2 weighted FedAvg), the
accountant, and the held-out test set. The ONLY thing that varies within a
seed is the per-round privacy target eps_t.

Per-seed JSON artifacts are written incrementally and the driver skips any
run whose artifact already exists, so an interruption never loses work.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from data.class_utils import class_distribution, load_class_names
from experiments.dpsgd_v2 import calibrate_noise_multiplier
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, load_global_test, load_training_pool,
    row_overlap_report, run_federated, save_json,
)

# ---- Locked experimental spec
SEEDS = [42, 123, 456, 789, 2024]
# The extended-training non-private reference costs 5x per run, so it is run
# on a 2-seed subset. It is a reference bound, not the comparison baseline.
SEEDS_EXTENDED_NODP = [42, 123]
# 0.1-5.0 is the paper's action set A (Eq. 4); 10.0 extends the curve toward
# the non-private ceiling; 0.2/0.3 add resolution in the STEEP region of the
# privacy-utility curve, which is where adaptive allocation can actually pay
# off (above eps_t ~ 0.5 the curve is flat, so there is nothing to exploit).
EPSILONS = [0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0]
PARTITION_SEED = 42
ALPHA = 0.5
N_CLIENTS = 10
N_ROUNDS = 50

# ---- Training config chosen by sweep_v2.py + confirm_lr_v2.py
Q = 0.05
LOCAL_EPOCHS = 1.0
CLIP_NORM = 1.0
DELTA = 1e-5
OPTIMIZER = "sgd"
LR = 0.5
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

CAPTURE_ROUNDS = (1, 10, 25, 40, 50)

TABLES = _ROOT / "results" / "tables"
V2 = TABLES / "v2"
V2.mkdir(parents=True, exist_ok=True)
LOG_PATH = V2 / "matrix_v2.log"
SUMMARY_CSV = V2 / "matrix_v2_summary.csv"


class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, d):
        for x in self.s: x.write(d); x.flush()
    def flush(self):
        for x in self.s: x.flush()


_f = open(LOG_PATH, "a", encoding="utf-8")
_so, _se = sys.stdout, sys.stderr
sys.stdout = _Tee(_so, _f); sys.stderr = _Tee(_se, _f)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)], force=True)
log = logging.getLogger("matrix")

CLASS_ORDER = ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def out_path(row: str, seed: int) -> Path:
    return V2 / f"v2_{slug(row)}_seed{seed}.json"


def row_specs() -> List[Dict[str, Any]]:
    """Rows of the rebuilt Table III.

    `NoDP` is the controlled non-private baseline: identical q, local_epochs,
    optimiser and rounds as every DP row, so the only difference is the DP
    mechanism. `NoDP-E5` is an additional reference that spends 5x the local
    compute (local_epochs=5) to show the non-private ceiling when training is
    not budget-matched -- it is NOT the comparison baseline, it bounds what is
    achievable without privacy.
    """
    specs: List[Dict[str, Any]] = [
        {"row": "NoDP", "use_dp": False, "eps": None, "local_epochs": LOCAL_EPOCHS},
    ]
    for e in EPSILONS:
        specs.append({
            "row": f"Static-{e}", "use_dp": True, "eps": float(e),
            "local_epochs": LOCAL_EPOCHS,
        })
    specs.append(
        {"row": "NoDP-E5", "use_dp": False, "eps": None, "local_epochs": 5.0,
         "seeds": SEEDS_EXTENDED_NODP}
    )
    return specs


def seeds_for(spec: Dict[str, Any]) -> List[int]:
    return list(spec.get("seeds", SEEDS))


def write_summary(loaded: Dict[str, List[Dict[str, Any]]]) -> None:
    cols = [
        "row", "use_dp", "epsilon_t", "n_seeds",
        "accuracy_mean", "accuracy_std",
        "macro_f1_mean", "macro_f1_std",
        "weighted_f1_mean", "weighted_f1_std",
        "cumulative_epsilon_mean", "cumulative_epsilon_std",
        "noise_multiplier_z",
        "mean_noise_to_signal", "mean_frac_clipped",
    ] + [f"{c}_f1_mean" for c in CLASS_ORDER] + [f"{c}_f1_std" for c in CLASS_ORDER] + [
        "best_accuracy_mean", "seeds"
    ]
    lines = [",".join(cols)]

    def ms(v):
        return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"),) * 2

    for spec in row_specs():
        runs = loaded.get(spec["row"], [])
        if not runs:
            continue
        fins = [r["final"] for r in runs]
        acc_m, acc_s = ms([f["accuracy"] for f in fins])
        mf_m, mf_s = ms([f["macro_f1"] for f in fins])
        wf_m, wf_s = ms([f["weighted_f1"] for f in fins])
        ce_m, ce_s = ms([f["cumulative_epsilon"] for f in fins])
        pc: Dict[str, List[float]] = {c: [] for c in CLASS_ORDER}
        for f in fins:
            for c in CLASS_ORDER:
                pc[c].append(f["per_class_f1"].get(c, float("nan")))
        row = [
            spec["row"], str(spec["use_dp"]),
            "" if spec["eps"] is None else f"{spec['eps']:g}",
            str(len(runs)),

            f"{acc_m:.6f}", f"{acc_s:.6f}",
            f"{mf_m:.6f}", f"{mf_s:.6f}",
            f"{wf_m:.6f}", f"{wf_s:.6f}",
            f"{ce_m:.6f}", f"{ce_s:.6f}",
            f"{fins[0]['noise_multiplier_z']:.6f}",
            f"{float(np.mean([f['mean_noise_to_signal'] for f in fins])):.6f}",
            f"{float(np.mean([f['mean_frac_clipped'] for f in fins])):.6f}",
        ]
        row += [f"{float(np.nanmean(pc[c])):.6f}" for c in CLASS_ORDER]
        row += [f"{float(np.nanstd(pc[c])):.6f}" for c in CLASS_ORDER]
        row += [
            f"{float(np.mean([r['best_accuracy'] for r in runs])):.6f}",
            ";".join(str(r["seed"]) for r in runs),
        ]
        lines.append(",".join(row))

    SUMMARY_CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    print("\n" + "=" * 78)
    print("MATRIX v2 - corrected DP-SGD core")
    print("=" * 78)
    print(f"rows          : NoDP + Static-{EPSILONS}")
    print(f"seeds         : {SEEDS}")
    print(f"n_rounds      : {N_ROUNDS}")
    print(f"partition     : Dirichlet(alpha={ALPHA}, seed={PARTITION_SEED}) [fixed]")
    print(f"q             : {Q}  (steps/round/client = {int(round(LOCAL_EPOCHS/Q))})")
    print(f"optimizer     : {OPTIMIZER} lr={LR} momentum={MOMENTUM} wd={WEIGHT_DECAY}")
    print(f"clip norm C   : {CLIP_NORM}")
    print(f"delta         : {DELTA}")
    print(f"aggregation   : weighted FedAvg (paper Eq. 2)")
    print(f"accounting    : exact subsampled-Gaussian RDP, example-level")
    print(f"output dir    : {V2}")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    cn = load_class_names()
    ov = row_overlap_report(Xt, splits)
    integrity = {
        "encoder_class_order": cn,
        "partition_meta": meta,
        "row_overlap": ov,
        "test_class_dist": class_distribution(yt),
        "client_class_dists": [class_distribution(s[1]) for s in splits],
    }
    print(f"\nper-client sizes: {meta['per_client_sizes']}")
    print(f"test class dist : {integrity['test_class_dist']}")
    print(f"row overlap     : {ov['train_rows_matching_test']}/{ov['total_train_rows']}"
          f" = {ov['overlap_frac']*100:.4f}%")
    assert cn == CLASS_ORDER, f"encoder order {cn} != expected {CLASS_ORDER}"

    steps = max(1, int(round(LOCAL_EPOCHS / Q)))
    print("\nnoise multipliers (calibrated to exact per-round cost):")
    for e in EPSILONS:
        z = calibrate_noise_multiplier(e, Q, steps, DELTA)
        print(f"  eps_t={e:<5g} -> z={z:.6f}  sigma_abs={z*CLIP_NORM:.6f}")

    loaded: Dict[str, List[Dict[str, Any]]] = {s["row"]: [] for s in row_specs()}
    for spec in row_specs():
        for sd in seeds_for(spec):
            p = out_path(spec["row"], sd)
            if p.exists() and not args.force:
                try:
                    loaded[spec["row"]].append(json.loads(p.read_text(encoding="utf-8")))
                    log.info("[resume] %s", p.name)
                except Exception as ex:
                    log.warning("could not read %s (%s); will re-run", p.name, ex)
    write_summary(loaded)

    total = sum(len(seeds_for(s)) for s in row_specs())
    done = sum(len(v) for v in loaded.values())
    t0 = time.perf_counter()

    for spec in row_specs():
        for sd in seeds_for(spec):
            p = out_path(spec["row"], sd)
            if p.exists() and not args.force:
                continue
            cfg = RunConfig(
                name=spec["row"], use_dp=spec["use_dp"], epsilon_t=spec["eps"],
                q=Q, local_epochs=float(spec.get("local_epochs", LOCAL_EPOCHS)),
                clip_norm=CLIP_NORM, delta=DELTA,
                optimizer=OPTIMIZER, lr=LR, momentum=MOMENTUM,
                weight_decay=WEIGHT_DECAY, n_rounds=N_ROUNDS,
            )
            print("\n" + "+" + "-" * 76 + "+")
            print(f"| {spec['row']}  seed={sd}   ({done+1}/{total})")
            print("+" + "-" * 76 + "+")
            r = run_federated(
                seed=sd, cfg=cfg, client_splits=splits, X_test=Xt, y_test=yt,
                class_names=cn, capture_step_diag_rounds=CAPTURE_ROUNDS,
                integrity=integrity, log=log, progress_every=5,
            )
            save_json(r, p)
            loaded[spec["row"]].append(r)
            write_summary(loaded)
            done += 1
            el = time.perf_counter() - t0
            fin = r["final"]
            log.info(
                "[done] %s seed=%d acc=%.4f mF1=%.4f cumEps=%.3f in %.0fs "
                "| %d/%d, elapsed %.1f min",
                spec["row"], sd, fin["accuracy"], fin["macro_f1"],
                fin["cumulative_epsilon"], r["wallclock_seconds"],
                done, total, el / 60,
            )

    write_summary(loaded)
    print("\n" + "=" * 78)
    print(f"MATRIX v2 COMPLETE in {(time.perf_counter()-t0)/60:.1f} min")
    print(f"summary: {SUMMARY_CSV}")
    print("=" * 78)
    print(SUMMARY_CSV.read_text(encoding="utf-8"))


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback; traceback.print_exc(); code = 1
    finally:
        try:
            sys.stdout, sys.stderr = _so, _se
            _f.flush(); _f.close()
        except Exception: pass
        sys.exit(code)
