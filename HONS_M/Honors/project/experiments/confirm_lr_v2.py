"""
Final config confirmation: SGD learning rate at the FULL 50-round horizon.

The 15-round sweep picked q=0.05, local_epochs=1, SGD(momentum=0.9), C=1.0.
Everything was still improving at round 15, so the learning rate has to be
confirmed over the real horizon before the 5-seed matrix is launched.

Checks lr in {0.3, 0.5, 1.0} on the hard privacy setting (eps_t=1.0) and on
NoDP, seed 42, 50 rounds, full scale.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.class_utils import load_class_names
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, load_global_test, load_training_pool,
    run_federated, save_json,
)

TABLES = _ROOT / "results" / "tables"
LOG = TABLES / "confirm_lr_v2.log"
OUT = TABLES / "confirm_lr_v2_results.json"
SEED, ROUNDS, ALPHA, NC = 42, 50, 0.5, 10
LRS = [0.3, 0.5, 1.0]


class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, d):
        for x in self.s: x.write(d); x.flush()
    def flush(self):
        for x in self.s: x.flush()


_f = open(LOG, "w", encoding="utf-8")
_so, _se = sys.stdout, sys.stderr
sys.stdout = _Tee(_so, _f); sys.stderr = _Tee(_se, _f)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)], force=True)
log = logging.getLogger("lr")


def main() -> None:
    X, y = load_training_pool(NC)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, NC, ALPHA, SEED)
    cn = load_class_names()
    print("=" * 78)
    print(f"LR CONFIRMATION at {ROUNDS} rounds  (q=0.05, E=1, SGD mom=0.9, C=1.0)")
    print("=" * 78)
    print(f"per-client sizes: {meta['per_client_sizes']}")

    res = []
    for lr in LRS:
        for row, eps, dp in [("NoDP", None, False), ("Static-1.0", 1.0, True)]:
            cfg = RunConfig(
                name=f"sgd{lr}|{row}", use_dp=dp, epsilon_t=eps,
                q=0.05, local_epochs=1.0, clip_norm=1.0,
                optimizer="sgd", lr=lr, momentum=0.9, n_rounds=ROUNDS,
            )
            print("\n" + "-" * 78)
            print(f"RUN {cfg.name}")
            print("-" * 78)
            r = run_federated(seed=SEED, cfg=cfg, client_splits=splits,
                              X_test=Xt, y_test=yt, class_names=cn, log=log,
                              progress_every=5)
            fin = r["final"]
            accs = [x["accuracy"] for x in r["per_round"]]
            res.append({
                "lr": lr, "row": row,
                "final_accuracy": fin["accuracy"],
                "final_macro_f1": fin["macro_f1"],
                "final_weighted_f1": fin["weighted_f1"],
                "best_accuracy": r["best_accuracy"],
                "best_round": r["best_accuracy_round"],
                "cumulative_epsilon": fin["cumulative_epsilon"],
                "last10_spread": max(accs[-10:]) - min(accs[-10:]),
                "per_class_f1": fin["per_class_f1"],
                "accuracy_trace": accs,
                "wallclock_seconds": r["wallclock_seconds"],
            })
            save_json({"results": res, "partition_meta": meta}, OUT)

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"{'lr':>5} {'row':<12} {'acc':>7} {'macroF1':>8} {'best':>7} "
          f"{'bestRd':>7} {'cumEps':>8} {'last10sp':>9} {'sec':>6}")
    for r in res:
        print(f"{r['lr']:>5} {r['row']:<12} {r['final_accuracy']:>7.4f} "
              f"{r['final_macro_f1']:>8.4f} {r['best_accuracy']:>7.4f} "
              f"{r['best_round']:>7} {r['cumulative_epsilon']:>8.3f} "
              f"{r['last10_spread']:>9.4f} {r['wallclock_seconds']:>6.0f}")
    print("\nRanked by macro-F1 at eps_t=1.0:")
    for i, r in enumerate(
        sorted([x for x in res if x["row"] != "NoDP"],
               key=lambda z: -z["final_macro_f1"]), 1):
        print(f"  {i}. lr={r['lr']}: macroF1={r['final_macro_f1']:.4f} "
              f"acc={r['final_accuracy']:.4f} stability={r['last10_spread']:.4f}")
    print("\nNoDP ceiling:")
    for r in sorted([x for x in res if x["row"] == "NoDP"],
                    key=lambda z: -z["final_macro_f1"]):
        print(f"  lr={r['lr']}: acc={r['final_accuracy']:.4f} "
              f"macroF1={r['final_macro_f1']:.4f}")
    print(f"\nsaved: {OUT}")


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
