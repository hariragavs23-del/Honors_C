"""
Stage 2.6: DP mechanism head-to-head.

    per_step_dpsgd        (Abadi et al. 2016, paper ref [7])
        noise added to the clipped gradient at EVERY local SGD step
        (~4,955 noise events per round for this partition)

    client_level_dpfedavg (Geyer et al. 2017, paper ref [10])
        local training runs CLEAN; the client's update delta_i is clipped to
        L2 norm C and noised ONCE before transmission; server FedAvg's the
        noised updates (10 noise events per round)

Both use per-round sigma calibration so the round's RDP-composed cost equals
the target epsilon exactly. Therefore the two mechanisms spend the SAME
privacy budget; they differ only in where the noise is injected.

Grid: {per_step_dpsgd, client_level_dpfedavg} x {epsilon 1.0, 9.68}
Seed 42 only, full scale (126,237-row pool, Dirichlet alpha=0.5 seed 42,
full 31,563-row test set, 50 rounds, n_epochs=5, batch=128, lr=1e-3, C=1.0,
delta=1e-5). Nothing else changes between cells.

Hypothesis under test
---------------------
Analytically the aggregate noise-to-signal ratio is comparable between the
two mechanisms (calibration forces the same budget). The structural
difference is the QUALITY OF THE SIGNAL:
  - per-step: every gradient is noise-dominated, so the client's update is
    a random walk containing little real signal.
  - client-level: the update is computed by clean local training, so it is
    a genuinely useful direction; noise is added once on top of real signal
    and averages down over clients (sqrt(N)) and rounds (sqrt(T)).
If that reasoning holds, client-level wins on utility at identical epsilon.
If it does not, the honest conclusion is that DP at these epsilon levels
destroys utility on this task regardless of mechanism.

Outputs
-------
results/tables/stage2_6_<mechanism>_eps<eps>_seed42.json   (one per cell)
results/tables/stage2_6_mechanism_comparison.log
results/tables/stage2_6_mechanism_comparison.json          (side-by-side)

STOP: does not touch the Stage 3a matrix and does not start Stage 3b.
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402

from data.class_utils import class_distribution, load_class_names  # noqa: E402
from experiments.canonical_pipeline import (  # noqa: E402
    DPConfig,
    TrainingConfig,
    _round_composed_epsilon,
    calibrate_sigma_client_level,
    calibrate_sigma_for_round,
    dirichlet_partition,
    load_global_test,
    load_training_pool,
    run_seed_config,
    save_result_json,
)

SEED = 42
EPSILONS = [1.0, 9.68]
MECHANISMS = ["per_step_dpsgd", "client_level_dpfedavg"]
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

TABLES_DIR = _PROJECT_ROOT / "results" / "tables"
LOG_PATH = TABLES_DIR / "stage2_6_mechanism_comparison.log"
CMP_JSON = TABLES_DIR / "stage2_6_mechanism_comparison.json"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

# Reuse the already-completed calibrated per-step eps=9.68 seed-42 run so we
# do not spend 20 minutes recomputing an identical configuration.
REUSE = {
    ("per_step_dpsgd", 9.68): TABLES_DIR / "stage3_calibrated_Static_9_68_seed42.json",
}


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
_orig_stdout, _orig_stderr = sys.stdout, sys.stderr
sys.stdout = _Tee(_orig_stdout, _log_file)
sys.stderr = _Tee(_orig_stderr, _log_file)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
log = logging.getLogger("stage2_6")


def banner(t: str) -> None:
    print("")
    print("=" * 78)
    print(t)
    print("=" * 78)


def cell_path(mechanism: str, eps: float) -> Path:
    return TABLES_DIR / f"stage2_6_{mechanism}_eps{eps}_seed42.json"


def main() -> None:
    t_start = time.perf_counter()

    banner("STAGE 2.6 - DP MECHANISM HEAD-TO-HEAD (seed 42, full scale)")
    print(f"mechanisms : {MECHANISMS}")
    print(f"epsilons   : {EPSILONS}")
    print(f"n_rounds   : {N_ROUNDS}   n_epochs/round: {N_EPOCHS_PER_ROUND}")
    print(f"batch={BATCH_SIZE} lr={LR} C={CLIP_NORM} delta={DELTA}")
    print(f"partition  : Dirichlet(alpha={DIRICHLET_ALPHA}, seed={PARTITION_SEED})")
    print(f"calibration: ON for both mechanisms (equal privacy budget)")

    class_names = load_class_names()
    X_pool, y_pool = load_training_pool(n_clients=N_CLIENTS)
    client_splits, partition_meta = dirichlet_partition(
        X_pool, y_pool, n_clients=N_CLIENTS,
        alpha=DIRICHLET_ALPHA, seed=PARTITION_SEED, min_samples_per_client=1,
    )
    X_test, y_test = load_global_test(subsample=None)
    print(f"\npool={X_pool.shape} test={X_test.shape}")
    print(f"per-client sizes: {partition_meta['per_client_sizes']}")

    # ---- Pre-flight sigma table
    banner("PRE-FLIGHT: calibrated sigma per mechanism per epsilon")
    sizes = partition_meta["per_client_sizes"]
    ns = [N_EPOCHS_PER_ROUND * math.ceil(n / BATCH_SIZE) for n in sizes]
    qs = [BATCH_SIZE / n for n in sizes]
    n_params = 42 * 256 + 256 + 256 * 128 + 128 + 128 * 64 + 64 + 64 * 5 + 5
    print(f"model parameter count d = {n_params}, sqrt(d) = {math.sqrt(n_params):.1f}")
    print(f"per-step noise events/round   = {sum(ns)}")
    print(f"client-level noise events/rd  = {N_CLIENTS}")
    print("")
    print(f"{'eps':>6} | {'mechanism':<22} | {'noise_mult z':>12} | {'1-rd eps':>9} | {'50-rd eps':>9}")
    preflight: Dict[str, Any] = {}
    for eps in EPSILONS:
        zp = calibrate_sigma_for_round(eps, ns, qs, DELTA)
        zc = calibrate_sigma_client_level(eps, N_CLIENTS, DELTA)
        p1 = _round_composed_epsilon(zp, ns, qs, DELTA)
        p50 = _round_composed_epsilon(zp, [s * N_ROUNDS for s in ns], qs, DELTA)
        c1 = _round_composed_epsilon(zc, [1] * N_CLIENTS, [1.0] * N_CLIENTS, DELTA)
        c50 = _round_composed_epsilon(zc, [N_ROUNDS] * N_CLIENTS, [1.0] * N_CLIENTS, DELTA)
        print(f"{eps:>6} | {'per_step_dpsgd':<22} | {zp:>12.4f} | {p1:>9.4f} | {p50:>9.3f}")
        print(f"{eps:>6} | {'client_level_dpfedavg':<22} | {zc:>12.4f} | {c1:>9.4f} | {c50:>9.3f}")
        preflight[str(eps)] = {
            "per_step_z": zp, "per_step_1rd": p1, "per_step_50rd": p50,
            "client_level_z": zc, "client_level_1rd": c1, "client_level_50rd": c50,
        }

    tr_cfg = TrainingConfig(
        n_rounds=N_ROUNDS, n_epochs_per_round=N_EPOCHS_PER_ROUND,
        batch_size=BATCH_SIZE, lr=LR, weight_decay=WEIGHT_DECAY,
        input_dim=42, n_classes=5,
    )

    results: Dict[Tuple[str, float], Dict[str, Any]] = {}

    for eps in EPSILONS:
        for mech in MECHANISMS:
            key = (mech, eps)
            out_path = cell_path(mech, eps)

            reuse_src = REUSE.get(key)
            if reuse_src is not None and reuse_src.exists():
                with open(reuse_src, "r", encoding="utf-8") as f:
                    results[key] = json.load(f)
                print(f"\n[reuse] {mech} eps={eps} <- {reuse_src.name}")
                continue
            if out_path.exists():
                with open(out_path, "r", encoding="utf-8") as f:
                    results[key] = json.load(f)
                print(f"\n[skip] {out_path.name} already exists")
                continue

            banner(f"RUN  mechanism={mech}  epsilon={eps}  seed={SEED}")
            dp_cfg = DPConfig(
                name=f"Static-{eps}", use_dp=True, static_epsilon=eps,
                clip_norm=CLIP_NORM, delta=DELTA,
                use_sigma_calibration=True, dp_mechanism=mech,
            )
            t0 = time.perf_counter()
            res = run_seed_config(
                seed=SEED, dp_config=dp_cfg, training_config=tr_cfg,
                client_splits=client_splits, X_test=X_test, y_test=y_test,
                class_names=class_names,
                grad_diag_capture_rounds=CAPTURE_ROUNDS,
                grad_diag_capture_first_n_steps=5,
                log=log,
            )
            wall = time.perf_counter() - t0
            res["_wallclock"] = {"run_seconds": wall,
                                 "run_hms": time.strftime("%H:%M:%S", time.gmtime(wall))}
            res["_partition_meta"] = partition_meta
            save_result_json(res, out_path)
            results[key] = res
            log.info("[done] %s eps=%s in %.1fs -> %s", mech, eps, wall, out_path.name)

    # ---- Side-by-side
    banner("SIDE-BY-SIDE: final round (50) per cell")
    print(f"{'eps':>6} | {'mechanism':<22} | {'acc':>7} | {'macroF1':>7} | "
          f"{'wtdF1':>7} | {'cumEps':>8} | {'noise:sig':>9}")
    summary: List[Dict[str, Any]] = []
    for eps in EPSILONS:
        for mech in MECHANISMS:
            r = results.get((mech, eps))
            if r is None:
                continue
            f = r["final"]
            ratio = f.get("mean_noise_to_signal_ratio", float("nan"))
            print(f"{eps:>6} | {mech:<22} | {f['accuracy']:>7.4f} | "
                  f"{f['macro_f1']:>7.4f} | {f['weighted_f1']:>7.4f} | "
                  f"{f['cumulative_rdp_epsilon']:>8.3f} | {ratio:>9.1f}")
            summary.append({
                "epsilon": eps, "mechanism": mech,
                "accuracy": f["accuracy"], "macro_f1": f["macro_f1"],
                "weighted_f1": f["weighted_f1"],
                "cumulative_rdp_epsilon": f["cumulative_rdp_epsilon"],
                "mean_noise_to_signal_ratio": ratio,
                "per_class_f1": f["per_class_f1"],
                "sigma_this_round": f.get("sigma_this_round"),
                "noise_multiplier": f.get("noise_multiplier"),
            })

    banner("PER-CLASS F1 (final round)")
    for eps in EPSILONS:
        print(f"\nepsilon = {eps}")
        for cn in class_names:
            row = f"  {cn:<15}"
            for mech in MECHANISMS:
                r = results.get((mech, eps))
                if r is None:
                    continue
                v = r["final"]["per_class_f1"].get(cn, float("nan"))
                row += f" | {mech[:12]}={v:.4f}"
            print(row)

    banner("ACCURACY TRAJECTORY (is the plateau gone?)")
    marks = [1, 2, 3, 5, 10, 15, 20, 25, 30, 40, 50]
    for eps in EPSILONS:
        print(f"\nepsilon = {eps}")
        print(f"{'round':>6} | " + " | ".join(f"{m[:18]:>18}" for m in MECHANISMS))
        for rd in marks:
            cells = []
            for mech in MECHANISMS:
                r = results.get((mech, eps))
                if r is None or rd > len(r["per_round"]):
                    cells.append(f"{'--':>18}")
                    continue
                cells.append(f"{r['per_round'][rd-1]['accuracy']:>18.4f}")
            print(f"{rd:>6} | " + " | ".join(cells))
        # distinct-value / plateau check
        for mech in MECHANISMS:
            r = results.get((mech, eps))
            if r is None:
                continue
            accs = [x["accuracy"] for x in r["per_round"]]
            last10 = accs[-10:]
            print(f"  {mech}: distinct={len(set(round(a,6) for a in accs))}/{len(accs)} "
                  f"min={min(accs):.4f} max={max(accs):.4f} "
                  f"last10_spread={max(last10)-min(last10):.4f}")

    payload = {
        "seed": SEED, "n_rounds": N_ROUNDS, "epsilons": EPSILONS,
        "mechanisms": MECHANISMS, "preflight_sigma": preflight,
        "summary": summary,
        "per_round_by_cell": {
            f"{mech}_eps{eps}": [
                {k: v for k, v in rec.items() if k != "client_level_records"}
                for rec in results[(mech, eps)]["per_round"]
            ]
            for eps in EPSILONS for mech in MECHANISMS
            if (mech, eps) in results
        },
    }
    with open(CMP_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\nsaved: {CMP_JSON}")

    banner("STAGE 2.6 DONE")
    print(f"total wallclock: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        try:
            sys.stdout, sys.stderr = _orig_stdout, _orig_stderr
            _log_file.flush()
            _log_file.close()
        except Exception:
            pass
        sys.exit(code)
