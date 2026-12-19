"""
FINAL item 1: two additional seeds (n=12) on the claim-family cells.

Why
---
The exact two-sided Wilcoxon signed-rank test has a p-value floor of 2^-(n-1).
At n=10 the floor is 0.00195, so Holm at alpha=0.05 can reject only while the
family has at most 0.05/0.00195 = 25 tests. Our asserted family has 14, which
clears it, but only by a factor of ~1.8 -- close enough that a reviewer could
reasonably argue about the family definition and move every conclusion.

At n=12 the floor is 2^-11 = 0.000488, which supports a family of up to
0.05/0.000488 = 102 tests. That removes the family-size question as an attack
surface entirely, and it costs ~70 runs.

Cells: every cell appearing in the asserted claim family of p3b_claims_audit.py,
in the 85% regime. Tags and paths are identical to the earlier scripts, so the
ten existing seeds resume and only the two new ones are executed.

Outputs: results/tables/v3/p4_seeds12.log (runs land in results/tables/v3/p3_runs)
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.class_utils import load_class_names
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, load_global_test, load_training_pool,
    load_validation_split, run_federated, save_json,
)

SEEDS_ALL = [42, 123, 456, 789, 2024, 1011, 1213, 1415, 1617, 1819, 2021, 2223]
NEW_SEEDS = [2021, 2223]
PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
Q, DELTA = 0.05, 1e-5
STEPS, ROUNDS = 20, 50
BIG_C = 1e9

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p3_runs"
LOG_PATH = V3 / "p4_seeds12.log"

# (optimizer, lr, momentum, C, epsilon_t) for every cell in the claim family
CELLS: List[Tuple[str, float, float, float, Optional[float]]] = []
for C in (1.0, 8.0, 64.0, 128.0):
    for e in (None, 0.1, 0.5, 1.0):
        CELLS.append(("adam", 0.01, 0.0, C, e))
for lr in (0.5, 2.0):
    for C in (1.0, 8.0):
        for e in (None, 0.1, 0.5, 1.0):
            CELLS.append(("sgd", lr, 0.9, C, e))
for opt, lr, mom in (("adam", 0.01, 0.0), ("sgd", 0.5, 0.9), ("sgd", 2.0, 0.9)):
    CELLS.append((opt, lr, mom, BIG_C, None))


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
log = logging.getLogger("p4s12")


def main() -> None:
    print("\n" + "=" * 78)
    print("FINAL item 1: n=12 insurance on the claim-family cells")
    print("=" * 78)
    print(f"new seeds: {NEW_SEEDS}   cells: {len(CELLS)}   "
          f"runs to add: {len(CELLS) * len(NEW_SEEDS)}")
    print("Wilcoxon exact floor: n=10 -> 0.00195 (family <= 25); "
          "n=12 -> 0.000488 (family <= 102)")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    full, _ = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    splits, Xv, yv, _ = load_validation_split(full)
    cn = load_class_names()

    n_new = n_skip = 0
    for i, (opt, lr, mom, C, e) in enumerate(CELLS, 1):
        lvl = "nodp" if e is None else f"eps{e}"
        tag = f"V_{opt}_lr{lr:g}_m{mom:g}_C{C:g}_{lvl}"
        for sd in NEW_SEEDS:
            p = RUNS / f"{tag.replace('.', 'p')}_seed{sd}.json"
            if p.exists():
                n_skip += 1
                continue
            cfg = RunConfig(name=tag, use_dp=e is not None, epsilon_t=e, q=Q,
                            local_epochs=STEPS * Q, clip_norm=C, delta=DELTA,
                            optimizer=opt, lr=lr, momentum=mom,
                            weight_decay=1e-4, n_rounds=ROUNDS,
                            clip_enabled=True)
            r = run_federated(seed=sd, cfg=cfg, client_splits=splits,
                              X_test=Xv, y_test=yv, X_eval2=Xt, y_eval2=yt,
                              eval2_label="test_eval", class_names=cn, log=log,
                              progress_every=10 ** 9)
            r["tag"] = tag
            save_json(r, p)
            n_new += 1
            log.info("[done] %s seed=%d VAL mF1=%.4f | TEST mF1=%.4f  "
                     "(cell %d/%d, new %d)", tag, sd, r["final"]["macro_f1"],
                     r["final"]["test_eval"]["macro_f1"], i, len(CELLS), n_new)
    print(f"\nnew runs executed: {n_new}   already present: {n_skip}")
    save_json({"seeds_all": SEEDS_ALL, "new_seeds": NEW_SEEDS,
               "n_cells": len(CELLS), "n_new": n_new},
              V3 / "p4_seeds12_manifest.json")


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
