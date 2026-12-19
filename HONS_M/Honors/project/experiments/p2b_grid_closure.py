"""
P2b: close the Stage-A learning-rate grids.

Why this run exists
-------------------
In P2 stage A the best configuration in BOTH optimizer families landed on the
edge of its grid:

    SGD : lr in {0.01, 0.05, 0.1, 0.5}   -> best was lr=0.5   (upper edge)
    Adam: lr in {1e-3, 1e-2}             -> best was lr=1e-2  (upper edge)

An optimum on a grid boundary is not an optimum, it is an unexplored direction.
Reporting "Adam lr=0.01 is the best Adam configuration" on a two-point grid
would also make Adam a check-box rather than a first-class candidate, which is
exactly what this phase was asked to stop doing. This script extends both grids
outward and inward until the selected point is INTERIOR:

    Adam: lr in {0.003, 0.03, 0.1}
    SGD : lr in {1.0} x momentum {0.9}

Everything else is identical to P2 stage A: NoDP, clipping on, q=0.05 fixed,
20 local steps/round x 50 rounds, seeds {42,123,456}, same Dirichlet partition
(alpha=0.5, seed 42, 10 clients), same global test set. Per-run artifacts are
written to the SAME results/tables/v3/p2_runs/ directory, so any run already
completed is reused and the two stages stay directly comparable.

Note that SGD lr=1.0 may diverge. That is a reportable outcome, not a failure:
P1 already showed SGD lr=0.5/m=0.9 diverges centrally without clipping, so the
question of how much headroom is left above lr=0.5 is exactly what we need.

Outputs: results/tables/v3/p2b_grid_closure.csv
         results/tables/v3/p2b_raw.json
         results/tables/v3/p2b_grid_closure.log
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from data.class_utils import load_class_names
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, load_global_test, load_training_pool,
    run_federated, save_json,
)

SEEDS = [42, 123, 456]
PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
Q = 0.05
CLIP_NORM, DELTA = 1.0, 1e-5
STEPS, ROUNDS = 20, 50           # identical to P2 stage A

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p2_runs"            # shared with P2 -> resume + comparability
V3.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p2b_grid_closure.log"
CSV_PATH = V3 / "p2b_grid_closure.csv"
RAW_PATH = V3 / "p2b_raw.json"

# incumbents from P2 stage A (for the interior/edge verdict)
INCUMBENT = {
    "adam": {"tag": "A_adam_lr0.01", "lr": 0.01, "acc": 0.771803, "mf1": 0.713449},
    "sgd": {"tag": "A_sgd_lr0.5_m0.9", "lr": 0.5, "acc": 0.734688, "mf1": 0.673006},
}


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
log = logging.getLogger("p2b")


def run_key(tag: str, seed: int) -> Path:
    safe = tag.replace(".", "p").replace("=", "").replace(",", "_").replace(" ", "")
    return RUNS / f"{safe}_seed{seed}.json"


def do_run(tag: str, seed: int, *, optimizer: str, lr: float, momentum: float,
           splits, Xt, yt, cn) -> Dict[str, Any]:
    p = run_key(tag, seed)
    if p.exists():
        log.info("[resume] %s", p.name)
        return json.loads(p.read_text(encoding="utf-8"))
    cfg = RunConfig(
        name=tag, use_dp=False, epsilon_t=None, q=Q,
        local_epochs=STEPS * Q, clip_norm=CLIP_NORM, delta=DELTA,
        optimizer=optimizer, lr=lr, momentum=momentum, weight_decay=1e-4,
        n_rounds=ROUNDS, clip_enabled=True,
    )
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits, X_test=Xt,
                      y_test=yt, class_names=cn, log=log, progress_every=10)
    r["tag"] = tag
    r["meta"] = {"optimizer": optimizer, "lr": lr, "momentum": momentum,
                 "steps_per_round": STEPS, "rounds": ROUNDS,
                 "use_dp": False, "epsilon_t": None, "clip_enabled": True,
                 "total_gradient_steps": STEPS * ROUNDS}
    save_json(r, p)
    fin = r["final"]
    log.info("[done] %s seed=%d acc=%.4f mF1=%.4f %.0fs",
             tag, seed, fin["accuracy"], fin["macro_f1"], r["wallclock_seconds"])
    return r


def agg(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    fin = [r["final"] for r in runs]
    diverged = any((not math.isfinite(x["global_update_l2"]))
                   for r in runs for x in r["per_round"])
    return {
        "n_seeds": len(runs),
        "accuracy_mean": float(np.mean([f["accuracy"] for f in fin])),
        "accuracy_std": float(np.std([f["accuracy"] for f in fin])),
        "macro_f1_mean": float(np.mean([f["macro_f1"] for f in fin])),
        "macro_f1_std": float(np.std([f["macro_f1"] for f in fin])),
        "weighted_f1_mean": float(np.mean([f["weighted_f1"] for f in fin])),
        "weighted_f1_std": float(np.std([f["weighted_f1"] for f in fin])),
        "wallclock_s_mean": float(np.mean([r["wallclock_seconds"] for r in runs])),
        "diverged": bool(diverged),
        "meta": runs[0]["meta"],
    }


def main() -> None:
    print("\n" + "=" * 78)
    print("P2b: STAGE-A GRID CLOSURE (NoDP, 20 steps/round x 50 rounds)")
    print("=" * 78)
    print(f"seeds={SEEDS}  q={Q} (fixed)  C={CLIP_NORM}  clipping ON  NoDP")
    print("purpose: make the selected lr INTERIOR to its grid in both families")
    for fam, inc in INCUMBENT.items():
        print(f"  incumbent {fam:<4}: {inc['tag']:<20} "
              f"acc={inc['acc']:.4f} mF1={inc['mf1']:.4f}  (grid edge)")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    cn = load_class_names()
    print(f"\nper-client sizes: {meta['per_client_sizes']}")

    spec: List[Tuple[str, str, float, float]] = [
        ("A2_adam_lr0.003", "adam", 0.003, 0.0),
        ("A2_adam_lr0.03", "adam", 0.03, 0.0),
        ("A2_adam_lr0.1", "adam", 0.1, 0.0),
        ("A2_sgd_lr1.0_m0.9", "sgd", 1.0, 0.9),
    ]

    table: List[Dict[str, Any]] = []
    for tag, opt, lr, mom in spec:
        runs = [do_run(tag, sd, optimizer=opt, lr=lr, momentum=mom,
                       splits=splits, Xt=Xt, yt=yt, cn=cn) for sd in SEEDS]
        a = agg(runs); a["tag"] = tag; a["stage"] = "A2"
        table.append(a)

    print("\n--- STAGE A2 RESULTS (NoDP, 20x50) ---")
    print(f"{'config':<24}{'acc':>18}{'macroF1':>18}{'div':>5}{'sec':>7}")
    for a in table:
        print(f"{a['tag']:<24}{a['accuracy_mean']:>11.4f}+/-{a['accuracy_std']:.4f}"
              f"{a['macro_f1_mean']:>11.4f}+/-{a['macro_f1_std']:.4f}"
              f"{'YES' if a['diverged'] else '':>5}{a['wallclock_s_mean']:>7.0f}")

    # ---- interior/edge verdict per family
    print("\n--- GRID CLOSURE VERDICT ---")
    for fam in ("adam", "sgd"):
        inc = INCUMBENT[fam]
        cands = [a for a in table if a["meta"]["optimizer"] == fam
                 and not a["diverged"]]
        better = [a for a in cands if a["macro_f1_mean"] > inc["mf1"]]
        print(f"\n{fam.upper()}  incumbent {inc['tag']} mF1={inc['mf1']:.4f}")
        for a in cands:
            d = a["macro_f1_mean"] - inc["mf1"]
            print(f"   lr={a['meta']['lr']:<7} mF1={a['macro_f1_mean']:.4f} "
                  f"({d:+.4f} vs incumbent)")
        for a in [x for x in table if x["meta"]["optimizer"] == fam
                  and x["diverged"]]:
            print(f"   lr={a['meta']['lr']:<7} DIVERGED")
        if better:
            b = max(better, key=lambda z: z["macro_f1_mean"])
            print(f"   >>> incumbent SUPERSEDED by {b['tag']} "
                  f"mF1={b['macro_f1_mean']:.4f}")
        else:
            print(f"   >>> incumbent {inc['tag']} CONFIRMED as a local optimum "
                  f"(now interior to the grid)")

    cols = ["stage", "tag", "optimizer", "lr", "momentum", "steps_per_round",
            "rounds", "total_gradient_steps", "n_seeds", "accuracy_mean",
            "accuracy_std", "macro_f1_mean", "macro_f1_std", "weighted_f1_mean",
            "weighted_f1_std", "diverged", "wallclock_s_mean"]
    lines = [",".join(cols)]
    for a in table:
        m = a["meta"]
        lines.append(",".join([
            a["stage"], a["tag"], m["optimizer"], f"{m['lr']}", f"{m['momentum']}",
            str(m["steps_per_round"]), str(m["rounds"]),
            str(m["total_gradient_steps"]), str(a["n_seeds"]),
            f"{a['accuracy_mean']:.6f}", f"{a['accuracy_std']:.6f}",
            f"{a['macro_f1_mean']:.6f}", f"{a['macro_f1_std']:.6f}",
            f"{a['weighted_f1_mean']:.6f}", f"{a['weighted_f1_std']:.6f}",
            str(a["diverged"]), f"{a['wallclock_s_mean']:.1f}",
        ]))
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"seeds": SEEDS, "q": Q, "steps_per_round": STEPS,
               "rounds": ROUNDS, "incumbents": INCUMBENT, "table": table},
              RAW_PATH)
    print(f"\nwrote {CSV_PATH}")
    print(f"wrote {RAW_PATH}")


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
        except Exception:
            pass
        sys.exit(code)
