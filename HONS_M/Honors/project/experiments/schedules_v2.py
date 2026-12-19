"""
Oracle adaptive schedules at a matched privacy budget.

Purpose: establish how much an adaptive epsilon schedule can possibly gain over
the best constant policy at the SAME total budget. Without this, a DQN result
is uninterpretable -- if the DQN loses to a static policy we cannot tell
whether adaptivity is useless here or whether the agent simply failed to learn.

Setting: budget B = 2.0, action set A = {0.1, 0.5, 1.0, 2.0, 5.0} (paper Eq. 4),
50 rounds, everything else identical to the static matrix.

Affordability (exact RDP composition, computed in advance):
    const 0.1                     -> 0.791   FITS, but leaves 1.209 unused
    const 0.5                     -> 3.483   over budget
    15 rounds @0.5 + 35 @0.1      -> 1.965   FITS  (max k for e_hi=0.5)
     5 rounds @1.0 + 45 @0.1      -> 2.000   FITS  (max k for e_hi=1.0)
    any single round @2.0 or @5.0 -> over budget once the rest is at 0.1

These schedules are hand-designed, not learned. They upper-bound what the DQN
could achieve at this budget, and they test whether WHERE the budget is spent
matters (front-loaded vs back-loaded vs spread).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from data.class_utils import load_class_names
from experiments.dpsgd_v2 import (
    calibrate_noise_multiplier, eps_from_rdp, steps_rdp,
)
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, load_global_test, load_training_pool,
    run_federated, save_json,
)

SEEDS = [42, 123, 456, 789, 2024]
PARTITION_SEED, ALPHA, N_CLIENTS, N_ROUNDS = 42, 0.5, 10, 50
Q, LOCAL_EPOCHS, CLIP_NORM, DELTA = 0.05, 1.0, 1.0, 1e-5
OPTIMIZER, LR, MOMENTUM, WEIGHT_DECAY = "sgd", 0.5, 0.9, 1e-4
BUDGET = 2.0

V2 = _ROOT / "results" / "tables" / "v2"
V2.mkdir(parents=True, exist_ok=True)
LOG_PATH = V2 / "schedules_v2.log"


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
log = logging.getLogger("sched")


def build_schedules() -> Dict[str, List[float]]:
    T = N_ROUNDS
    s: Dict[str, List[float]] = {}
    s["const-0.1"] = [0.1] * T
    s["front-15x0.5"] = [0.5] * 15 + [0.1] * (T - 15)
    s["back-15x0.5"] = [0.1] * (T - 15) + [0.5] * 15
    # 15 boosted rounds spread evenly across the horizon
    spread = [0.1] * T
    for i in np.linspace(0, T - 1, 15).astype(int):
        spread[int(i)] = 0.5
    s["spread-15x0.5"] = spread
    s["front-5x1.0"] = [1.0] * 5 + [0.1] * (T - 5)
    # decaying: high early, low late, respecting the budget
    s["decay-0.5to0.1"] = [0.5] * 10 + [0.3] * 8 + [0.1] * (T - 18)
    return s


def cost_of(sched: List[float]) -> float:
    zc: Dict[float, float] = {}
    v = None
    for e in sched:
        if e not in zc:
            zc[e] = calibrate_noise_multiplier(e, Q, int(round(LOCAL_EPOCHS / Q)), DELTA)
        r = steps_rdp(Q, zc[e], int(round(LOCAL_EPOCHS / Q)))
        v = r if v is None else v + r
    return eps_from_rdp(v, DELTA) if v is not None else 0.0


def main() -> None:
    print("\n" + "=" * 78)
    print(f"ORACLE ADAPTIVE SCHEDULES at budget {BUDGET}")
    print("=" * 78)

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    cn = load_class_names()

    scheds = build_schedules()
    print(f"\n{'schedule':<20} {'cost':>8} {'fits':>6}  composition")
    keep: Dict[str, List[float]] = {}
    costs: Dict[str, float] = {}
    for name, sch in scheds.items():
        c = cost_of(sch)
        costs[name] = c
        fits = c <= BUDGET + 1e-9
        uniq = {}
        for e in sch:
            uniq[e] = uniq.get(e, 0) + 1
        comp = ", ".join(f"{n}x{e:g}" for e, n in sorted(uniq.items()))
        print(f"{name:<20} {c:>8.3f} {'YES' if fits else 'no':>6}  {comp}")
        if fits:
            keep[name] = sch
    print(f"\nrunning {len(keep)} affordable schedules x {len(SEEDS)} seeds")

    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for name, sch in keep.items():
        for sd in SEEDS:
            p = V2 / f"v2_sched_{name.replace('.','_')}_seed{sd}.json"
            if p.exists():
                results.append(json.loads(p.read_text(encoding="utf-8")))
                log.info("[resume] %s", p.name)
                continue
            cfg = RunConfig(
                name=f"Sched-{name}", use_dp=True, epsilon_t=None,
                q=Q, local_epochs=LOCAL_EPOCHS, clip_norm=CLIP_NORM, delta=DELTA,
                optimizer=OPTIMIZER, lr=LR, momentum=MOMENTUM,
                weight_decay=WEIGHT_DECAY, n_rounds=N_ROUNDS,
            )
            r = run_federated(
                seed=sd, cfg=cfg, client_splits=splits, X_test=Xt, y_test=yt,
                class_names=cn, epsilon_schedule=sch, log=log, progress_every=25,
            )
            r["schedule_name"] = name
            r["schedule"] = sch
            r["schedule_cost"] = costs[name]
            r["budget"] = BUDGET
            save_json(r, p)
            results.append(r)
            log.info("[done] %s seed=%d acc=%.4f mF1=%.4f cumEps=%.3f",
                     name, sd, r["final"]["accuracy"], r["final"]["macro_f1"],
                     r["final"]["cumulative_epsilon"])

    print("\n" + "=" * 78)
    print("RESULTS (mean +/- std over seeds)")
    print("=" * 78)
    print(f"{'schedule':<20} {'cum eps':>9} {'accuracy':>18} {'macro-F1':>18}")
    summary = []
    for name in keep:
        rs = [r for r in results if r.get("schedule_name") == name]
        if not rs:
            continue
        acc = [r["final"]["accuracy"] for r in rs]
        mf = [r["final"]["macro_f1"] for r in rs]
        ce = [r["final"]["cumulative_epsilon"] for r in rs]
        print(f"{name:<20} {np.mean(ce):>9.3f} "
              f"{np.mean(acc):>11.4f}+/-{np.std(acc):.4f} "
              f"{np.mean(mf):>11.4f}+/-{np.std(mf):.4f}")
        summary.append({
            "schedule": name, "cost": costs[name],
            "cum_epsilon_mean": float(np.mean(ce)),
            "accuracy_mean": float(np.mean(acc)),
            "accuracy_std": float(np.std(acc)),
            "macro_f1_mean": float(np.mean(mf)),
            "macro_f1_std": float(np.std(mf)),
            "n_seeds": len(rs),
            "per_class_f1_mean": {
                c: float(np.mean([r["final"]["per_class_f1"][c] for r in rs]))
                for c in cn
            },
        })
    save_json({"budget": BUDGET, "summary": summary,
               "schedules": {k: v for k, v in keep.items()},
               "costs": costs},
              V2 / "schedules_v2_summary.json")
    print(f"\ntotal wallclock {(time.perf_counter()-t0)/60:.1f} min")
    print(f"saved {V2/'schedules_v2_summary.json'}")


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
