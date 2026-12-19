"""
P2c: finish closing the SGD grid, then re-run the DP comparison at each
optimizer family's GENUINE best NoDP configuration.

Why this run exists
-------------------
P2b closed the Adam grid (interior plateau: lr=0.003 and lr=0.01 are tied at
mF1 ~0.713, and lr=0.03 / 0.1 are clearly worse). It did NOT close the SGD
grid: lr=1.0/m=0.9 (mF1 0.6845) beat the lr=0.5/m=0.9 incumbent (0.6730), so
the SGD optimum was still sitting on the upper edge.

Two consequences, both handled here:

1. Walk the SGD learning rate upward (1.0 -> 2.0 -> 4.0) until macro-F1 stops
   improving or the run diverges, so the reported SGD optimum is interior.
   The ladder stops as soon as a rung fails to improve; it is capped at 4.0.

2. P2 stage C compared Adam against SGD *at lr=0.5*, which we now know is not
   SGD's best NoDO configuration. A cross-family claim ("Adam wins at NoDP but
   loses under DP") is only worth reporting if each family is represented by
   its own best configuration. So the winning SGD configuration found in (1) is
   re-run under DP at eps_t in {0.1, 0.5, 1.0}, 3 seeds, at the baseline
   budget -- identical protocol to stage C. Adam lr=0.003 is run under DP too,
   because it ties Adam lr=0.01 at NoDP and a tie must not be broken silently
   by whichever member happened to be tested.

Selection discipline: the NoDP ladder in (1) is resolved on NoDP macro-F1 only,
and it is resolved BEFORE any DP run in (2) starts. No configuration is added
or removed after seeing a DP number.

Everything else matches P2: q=0.05 fixed, C=1.0, clipping on, 20 local steps
per round x 50 rounds, seeds {42,123,456}, Dirichlet alpha=0.5 seed 42 over 10
clients, shared per-run artifact directory results/tables/v3/p2_runs/.

Outputs: results/tables/v3/p2c_family_best_dp.csv
         results/tables/v3/p2c_raw.json
         results/tables/v3/p2c_family_best_dp.log
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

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
STEPS, ROUNDS = 20, 50
DP_EPS = [0.1, 0.5, 1.0]
SGD_LADDER = [2.0, 4.0]          # rungs above the current lr=1.0 winner

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p2_runs"
V3.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p2c_family_best_dp.log"
CSV_PATH = V3 / "p2c_family_best_dp.csv"
RAW_PATH = V3 / "p2c_raw.json"

# NoDP results already banked (P2 stage A + P2b), macro-F1 mean
KNOWN_NODP = {
    "A_sgd_lr0.5_m0.9": {"lr": 0.5, "mom": 0.9, "mf1": 0.673006, "acc": 0.734688},
    "A2_sgd_lr1.0_m0.9": {"lr": 1.0, "mom": 0.9, "mf1": 0.684530, "acc": 0.744551},
    "A_adam_lr0.01": {"lr": 0.01, "mom": 0.0, "mf1": 0.713449, "acc": 0.771803},
    "A2_adam_lr0.003": {"lr": 0.003, "mom": 0.0, "mf1": 0.713530, "acc": 0.770272},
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
log = logging.getLogger("p2c")


def run_key(tag: str, seed: int) -> Path:
    safe = tag.replace(".", "p").replace("=", "").replace(",", "_").replace(" ", "")
    return RUNS / f"{safe}_seed{seed}.json"


def do_run(tag: str, seed: int, *, use_dp: bool, eps: Optional[float],
           optimizer: str, lr: float, momentum: float,
           splits, Xt, yt, cn) -> Dict[str, Any]:
    p = run_key(tag, seed)
    if p.exists():
        log.info("[resume] %s", p.name)
        return json.loads(p.read_text(encoding="utf-8"))
    cfg = RunConfig(
        name=tag, use_dp=use_dp, epsilon_t=eps, q=Q,
        local_epochs=STEPS * Q, clip_norm=CLIP_NORM, delta=DELTA,
        optimizer=optimizer, lr=lr, momentum=momentum, weight_decay=1e-4,
        n_rounds=ROUNDS, clip_enabled=True,
    )
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits, X_test=Xt,
                      y_test=yt, class_names=cn, log=log, progress_every=10)
    r["tag"] = tag
    r["meta"] = {"optimizer": optimizer, "lr": lr, "momentum": momentum,
                 "steps_per_round": STEPS, "rounds": ROUNDS,
                 "use_dp": use_dp, "epsilon_t": eps, "clip_enabled": True,
                 "total_gradient_steps": STEPS * ROUNDS}
    save_json(r, p)
    fin = r["final"]
    log.info("[done] %s seed=%d acc=%.4f mF1=%.4f cumEps=%.3f %.0fs",
             tag, seed, fin["accuracy"], fin["macro_f1"],
             fin["cumulative_epsilon"], r["wallclock_seconds"])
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
        "cum_epsilon_mean": float(np.mean([f["cumulative_epsilon"] for f in fin])),
        "wallclock_s_mean": float(np.mean([r["wallclock_seconds"] for r in runs])),
        "diverged": bool(diverged),
        "per_seed_macro_f1": {str(r["seed"]): r["final"]["macro_f1"] for r in runs},
        "per_seed_accuracy": {str(r["seed"]): r["final"]["accuracy"] for r in runs},
        "meta": runs[0]["meta"],
    }


def main() -> None:
    print("\n" + "=" * 78)
    print("P2c: SGD GRID CLOSURE + DP AT EACH FAMILY'S BEST NoDP CONFIG")
    print("=" * 78)
    print(f"seeds={SEEDS}  q={Q} (fixed)  C={CLIP_NORM}  budget={STEPS}x{ROUNDS}")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    cn = load_class_names()
    print(f"per-client sizes: {meta['per_client_sizes']}")

    table: List[Dict[str, Any]] = []

    # ---------------- PART 1: SGD ladder (NoDP), resolved before any DP run
    print("\n" + "=" * 78)
    print("PART 1: SGD learning-rate ladder (NoDP) until macro-F1 turns over")
    print("=" * 78)
    best_lr, best_mf1 = 1.0, KNOWN_NODP["A2_sgd_lr1.0_m0.9"]["mf1"]
    best_tag = "A2_sgd_lr1.0_m0.9"
    print(f"starting rung: lr={best_lr} mF1={best_mf1:.4f} (from P2b)")
    for lr in SGD_LADDER:
        tag = f"A3_sgd_lr{lr}_m0.9"
        runs = [do_run(tag, sd, use_dp=False, eps=None, optimizer="sgd",
                       lr=lr, momentum=0.9, splits=splits, Xt=Xt, yt=yt, cn=cn)
                for sd in SEEDS]
        a = agg(runs); a["tag"] = tag; a["stage"] = "A3"
        table.append(a)
        print(f"  lr={lr:<5} acc={a['accuracy_mean']:.4f} "
              f"mF1={a['macro_f1_mean']:.4f}+/-{a['macro_f1_std']:.4f} "
              f"diverged={a['diverged']}")
        if a["diverged"] or a["macro_f1_mean"] <= best_mf1:
            print(f"  >>> ladder stops: lr={lr} does not improve on "
                  f"lr={best_lr} (mF1 {a['macro_f1_mean']:.4f} vs {best_mf1:.4f})")
            break
        best_lr, best_mf1, best_tag = lr, a["macro_f1_mean"], tag
    print(f"\n>>> SGD family best (NoDP macro-F1): lr={best_lr} mF1={best_mf1:.4f}")
    if best_lr == SGD_LADDER[-1]:
        print("    WARNING: still on the ladder cap; report as an upper bound.")

    # ---------------- PART 2: DP at each family's best NoDP config
    print("\n" + "=" * 78)
    print("PART 2: DP at family bests, eps_t in {0.1, 0.5, 1.0}")
    print("=" * 78)
    dp_targets = [
        ("sgd", best_lr, 0.9),
        ("adam", 0.003, 0.0),   # ties Adam lr=0.01 at NoDP -> break the tie under DP
    ]
    for opt, lr, mom in dp_targets:
        for e in DP_EPS:
            tag = f"C2_{opt}_lr{lr}_m{mom}_eps{e}"
            runs = [do_run(tag, sd, use_dp=True, eps=e, optimizer=opt, lr=lr,
                           momentum=mom, splits=splits, Xt=Xt, yt=yt, cn=cn)
                    for sd in SEEDS]
            a = agg(runs); a["tag"] = tag; a["stage"] = "C2"
            table.append(a)

    print("\n--- P2c DP RESULTS (20x50) ---")
    print(f"{'config':<34}{'cumEps':>9}{'acc':>12}{'macroF1':>12}")
    for a in [x for x in table if x["stage"] == "C2"]:
        print(f"{a['tag']:<34}{a['cum_epsilon_mean']:>9.3f}"
              f"{a['accuracy_mean']:>12.4f}{a['macro_f1_mean']:>12.4f}"
              f"  +/-{a['macro_f1_std']:.4f}")

    cols = ["stage", "tag", "optimizer", "lr", "momentum", "use_dp", "epsilon_t",
            "total_gradient_steps", "n_seeds", "accuracy_mean", "accuracy_std",
            "macro_f1_mean", "macro_f1_std", "weighted_f1_mean", "weighted_f1_std",
            "cum_epsilon_mean", "diverged", "wallclock_s_mean"]
    lines = [",".join(cols)]
    for a in table:
        m = a["meta"]
        lines.append(",".join([
            a["stage"], a["tag"], m["optimizer"], f"{m['lr']}", f"{m['momentum']}",
            str(m["use_dp"]),
            "" if m["epsilon_t"] is None else f"{m['epsilon_t']}",
            str(m["total_gradient_steps"]), str(a["n_seeds"]),
            f"{a['accuracy_mean']:.6f}", f"{a['accuracy_std']:.6f}",
            f"{a['macro_f1_mean']:.6f}", f"{a['macro_f1_std']:.6f}",
            f"{a['weighted_f1_mean']:.6f}", f"{a['weighted_f1_std']:.6f}",
            f"{a['cum_epsilon_mean']:.6f}", str(a["diverged"]),
            f"{a['wallclock_s_mean']:.1f}",
        ]))
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"seeds": SEEDS, "q": Q, "steps_per_round": STEPS,
               "rounds": ROUNDS, "sgd_family_best_lr": best_lr,
               "sgd_family_best_mf1": best_mf1, "known_nodp": KNOWN_NODP,
               "table": table}, RAW_PATH)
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
