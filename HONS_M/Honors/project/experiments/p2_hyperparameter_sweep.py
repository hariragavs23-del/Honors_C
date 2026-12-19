"""
P2 (BLOCKING): tune the FEDERATED NoDP baseline on its own terms.

Motivation (from P1)
--------------------
The v2 configuration (SGD lr=0.5, momentum=0.9) was selected from a pilot run
at eps_t=1.0 and then applied unchanged to NoDP. P1 showed that this exact
configuration DIVERGES TO NaN when trained centrally without gradient clipping:
clipping was silently stabilising a divergent learning rate. Every "cost of
privacy" delta in v2 is therefore measured from a broken origin.

Stages
------
A. Optimizer sweep at the baseline training budget (NoDP).
   SGD lr in {0.01, 0.05, 0.1, 0.5} x momentum in {0.0, 0.9}  (8 configs)
   Adam lr in {1e-3, 1e-2}                                    (2 configs)
   3 seeds each. Adam is a first-class candidate here, not a check-box: the
   v2 rejection of Adam rested on the eps_t=1.0-only pilot that we now know
   was reading the divergent-lr symptom.

B. Training-budget sweep, as its own axis, for the best config in each
   optimizer family. The sampling rate q is held FIXED at 0.05 throughout so
   that (i) the expected batch size is constant and (ii) the DP accounting in
   stage C stays comparable; the number of local steps per round is varied via
   local_epochs (steps = local_epochs / q). Budgets:
       (steps/round, rounds) = (20, 50)    1,000 steps   [v2 baseline]
                               (100, 50)   5,000 steps   [5x local work]
                               (20, 250)   5,000 steps   [5x rounds]
                               (100, 100) 10,000 steps   [~ centralized]
   The two 5,000-step points separate "more local work per round" from "more
   communication rounds" at EQUAL total gradient steps -- a distinction with
   direct deployment consequences (communication cost), so wall-clock and
   total gradient steps are recorded for every run.

C. DP re-verification. The top TWO configs from each optimizer family (4 total)
   are run under DP at eps_t in {0.1, 0.5, 1.0}, 3 seeds, at the baseline
   budget. Both families are reported in full. If Adam wins at NoDP but loses
   under DP, that trade-off is stated explicitly rather than resolved silently.
   The analytical privacy cost of the larger training budgets is also reported,
   because more local steps means more composition.

D. Clipping-disabled diagnostic (NoDP only, selected config, 3 seeds). If it
   trains stably, clipping is doing only privacy work at that learning rate and
   the "identical algorithm minus noise" claim holds. If it diverges, clipping
   is doing optimisation work and that claim must be rewritten.

Nothing is tuned after seeing a DP result in order to flip a conclusion: the
NoDP winner is selected on NoDP macro-F1 before any stage-C run happens, and
every stage-C configuration is reported whether or not it flatters the winner.

Outputs: results/tables/v3/p2_hyperparameter_sweep.csv  (all stages, one row/config)
         results/tables/v3/p2_raw.json
         results/tables/v3/p2_hyperparameter_sweep.log
"""

from __future__ import annotations

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from data.class_utils import load_class_names
from experiments.dpsgd_v2 import (
    ExampleLevelAccountant, calibrate_noise_multiplier,
)
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, load_global_test, load_training_pool,
    run_federated, save_json,
)

SEEDS = [42, 123, 456]
PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
Q = 0.05                # held fixed: batch size and DP comparability
CLIP_NORM, DELTA = 1.0, 1e-5
DP_EPS = [0.1, 0.5, 1.0]

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p2_runs"
V3.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p2_hyperparameter_sweep.log"
CSV_PATH = V3 / "p2_hyperparameter_sweep.csv"
RAW_PATH = V3 / "p2_raw.json"

# P1 reference points
CENTRAL_MLP_ACC, CENTRAL_MLP_MF1 = 0.8596, 0.7874
CENTRAL_RF_ACC, CENTRAL_RF_MF1 = 0.9347, 0.8558
V2_FED_NODP_ACC, V2_FED_NODP_MF1 = 0.7355, 0.6719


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
log = logging.getLogger("p2")


def local_epochs_for(steps: int) -> float:
    return steps * Q


def run_key(tag: str, seed: int) -> Path:
    safe = tag.replace(".", "p").replace("=", "").replace(",", "_").replace(" ", "")
    return RUNS / f"{safe}_seed{seed}.json"


def do_run(tag: str, seed: int, *, use_dp: bool, eps: Optional[float],
           optimizer: str, lr: float, momentum: float,
           steps: int, rounds: int, clip_enabled: bool,
           splits, Xt, yt, cn) -> Dict[str, Any]:
    p = run_key(tag, seed)
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        log.info("[resume] %s", p.name)
        return d
    cfg = RunConfig(
        name=tag, use_dp=use_dp, epsilon_t=eps, q=Q,
        local_epochs=local_epochs_for(steps), clip_norm=CLIP_NORM, delta=DELTA,
        optimizer=optimizer, lr=lr, momentum=momentum, weight_decay=1e-4,
        n_rounds=rounds, clip_enabled=clip_enabled,
    )
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits, X_test=Xt,
                      y_test=yt, class_names=cn, log=log,
                      progress_every=max(10, rounds // 5))
    r["tag"] = tag
    r["meta"] = {"optimizer": optimizer, "lr": lr, "momentum": momentum,
                 "steps_per_round": steps, "rounds": rounds,
                 "use_dp": use_dp, "epsilon_t": eps,
                 "clip_enabled": clip_enabled,
                 "total_gradient_steps": steps * rounds}
    save_json(r, p)
    fin = r["final"]
    log.info("[done] %s seed=%d acc=%.4f mF1=%.4f cumEps=%.3f %.0fs",
             tag, seed, fin["accuracy"], fin["macro_f1"],
             fin["cumulative_epsilon"], r["wallclock_seconds"])
    return r


def agg(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    fin = [r["final"] for r in runs]
    acc = [f["accuracy"] for f in fin]
    mf = [f["macro_f1"] for f in fin]
    wf = [f["weighted_f1"] for f in fin]
    ce = [f["cumulative_epsilon"] for f in fin]
    wall = [r["wallclock_seconds"] for r in runs]
    # divergence detector: NaN update norm or degenerate accuracy
    diverged = any(
        (not math.isfinite(x["global_update_l2"])) for r in runs
        for x in r["per_round"]
    )
    return {
        "n_seeds": len(runs),
        "accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc)),
        "macro_f1_mean": float(np.mean(mf)), "macro_f1_std": float(np.std(mf)),
        "weighted_f1_mean": float(np.mean(wf)), "weighted_f1_std": float(np.std(wf)),
        "cum_epsilon_mean": float(np.mean(ce)),
        "wallclock_s_mean": float(np.mean(wall)),
        "diverged": bool(diverged),
        "meta": runs[0]["meta"],
    }


def main() -> None:
    print("\n" + "=" * 78)
    print("P2: FEDERATED NoDP HYPERPARAMETER SWEEP (+ DP re-verification)")
    print("=" * 78)
    print(f"seeds={SEEDS}  q={Q} (fixed)  C={CLIP_NORM}  delta={DELTA}")
    print(f"P1 references: centralized MLP acc={CENTRAL_MLP_ACC:.4f} "
          f"mF1={CENTRAL_MLP_MF1:.4f} | centralized RF acc={CENTRAL_RF_ACC:.4f}")
    print(f"v2 federated NoDP (to be superseded): acc={V2_FED_NODP_ACC:.4f} "
          f"mF1={V2_FED_NODP_MF1:.4f}")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    cn = load_class_names()
    print(f"\nper-client sizes: {meta['per_client_sizes']}")

    table: List[Dict[str, Any]] = []   # aggregated rows for the CSV

    # ---------------- STAGE A: optimizer sweep (NoDP, baseline budget)
    print("\n" + "=" * 78)
    print("STAGE A: optimizer sweep, NoDP, baseline budget (20 steps/round x 50 rounds)")
    print("=" * 78)
    specA: List[Tuple[str, str, float, float]] = []
    for lr in [0.01, 0.05, 0.1, 0.5]:
        for mom in [0.0, 0.9]:
            specA.append((f"A_sgd_lr{lr}_m{mom}", "sgd", lr, mom))
    for lr in [1e-3, 1e-2]:
        specA.append((f"A_adam_lr{lr}", "adam", lr, 0.0))

    for tag, opt, lr, mom in specA:
        runs = [do_run(tag, sd, use_dp=False, eps=None, optimizer=opt, lr=lr,
                       momentum=mom, steps=20, rounds=50, clip_enabled=True,
                       splits=splits, Xt=Xt, yt=yt, cn=cn) for sd in SEEDS]
        a = agg(runs); a["stage"] = "A"; a["tag"] = tag
        table.append(a)

    print("\n--- STAGE A RESULTS (NoDP, 20x50) ---")
    print(f"{'config':<24}{'acc':>18}{'macroF1':>18}{'div':>5}{'sec':>7}")
    for a in [x for x in table if x["stage"] == "A"]:
        print(f"{a['tag']:<24}{a['accuracy_mean']:>11.4f}+/-{a['accuracy_std']:.4f}"
              f"{a['macro_f1_mean']:>11.4f}+/-{a['macro_f1_std']:.4f}"
              f"{'YES' if a['diverged'] else '':>5}{a['wallclock_s_mean']:>7.0f}")

    def best_of(family: str, rows) -> List[Dict[str, Any]]:
        fam = [x for x in rows if x["meta"]["optimizer"] == family
               and not x["diverged"]]
        return sorted(fam, key=lambda z: -z["macro_f1_mean"])

    stageA = [x for x in table if x["stage"] == "A"]
    best_sgd = best_of("sgd", stageA)
    best_adam = best_of("adam", stageA)
    print(f"\nbest SGD  (by macro-F1): {[b['tag'] for b in best_sgd[:2]]}")
    print(f"best Adam (by macro-F1): {[b['tag'] for b in best_adam[:2]]}")

    # ---------------- STAGE B: training-budget axis
    print("\n" + "=" * 78)
    print("STAGE B: training-budget sweep (q fixed; steps via local_epochs)")
    print("=" * 78)
    budgets = [(20, 50), (100, 50), (20, 250), (100, 100)]
    famtop = [b for b in (best_sgd[:1] + best_adam[:1])]
    for top in famtop:
        m = top["meta"]
        for steps, rounds in budgets:
            if (steps, rounds) == (20, 50):
                continue  # already have it from stage A
            tag = (f"B_{m['optimizer']}_lr{m['lr']}_m{m['momentum']}"
                   f"_s{steps}_r{rounds}")
            runs = [do_run(tag, sd, use_dp=False, eps=None,
                           optimizer=m["optimizer"], lr=m["lr"],
                           momentum=m["momentum"], steps=steps, rounds=rounds,
                           clip_enabled=True, splits=splits, Xt=Xt, yt=yt, cn=cn)
                    for sd in SEEDS]
            a = agg(runs); a["stage"] = "B"; a["tag"] = tag
            table.append(a)

    print("\n--- STAGE B RESULTS (NoDP, budget axis) ---")
    print(f"{'config':<40}{'steps':>7}{'acc':>12}{'macroF1':>12}{'sec':>8}")
    for a in [x for x in table if x["stage"] in ("A", "B")]:
        m = a["meta"]
        if a["stage"] == "A" and a["tag"] not in [t["tag"] for t in famtop]:
            continue
        print(f"{a['tag']:<40}{m['total_gradient_steps']:>7}"
              f"{a['accuracy_mean']:>12.4f}{a['macro_f1_mean']:>12.4f}"
              f"{a['wallclock_s_mean']:>8.0f}")

    # select overall NoDP winner (before any DP run)
    nodp_rows = [x for x in table if not x["diverged"]]
    winner = max(nodp_rows, key=lambda z: z["macro_f1_mean"])
    print(f"\n>>> NoDP WINNER (selected on NoDP macro-F1, before any DP run): "
          f"{winner['tag']}")
    print(f"    acc={winner['accuracy_mean']:.4f} mF1={winner['macro_f1_mean']:.4f} "
          f"steps={winner['meta']['total_gradient_steps']} "
          f"({winner['wallclock_s_mean']:.0f}s/run)")

    # ---------------- STAGE C: DP re-verification
    print("\n" + "=" * 78)
    print("STAGE C: DP re-verification of top-2 per optimizer family")
    print("=" * 78)
    print("Analytical per-round privacy cost of each training budget:")
    for steps, rounds in budgets:
        line = f"  steps/round={steps:>3} rounds={rounds:>3}: "
        for e in DP_EPS:
            z = calibrate_noise_multiplier(e, Q, steps, DELTA)
            acct = ExampleLevelAccountant(delta=DELTA)
            for _ in range(rounds):
                acct.add_round(Q, z, steps)
            line += f"eps_t={e}->z={z:.3f},cum={acct.epsilon():.2f}  "
        print(line)

    cand = (best_sgd[:2] + best_adam[:2])
    for c in cand:
        m = c["meta"]
        for e in DP_EPS:
            tag = f"C_{m['optimizer']}_lr{m['lr']}_m{m['momentum']}_eps{e}"
            runs = [do_run(tag, sd, use_dp=True, eps=e,
                           optimizer=m["optimizer"], lr=m["lr"],
                           momentum=m["momentum"], steps=20, rounds=50,
                           clip_enabled=True, splits=splits, Xt=Xt, yt=yt, cn=cn)
                    for sd in SEEDS]
            a = agg(runs); a["stage"] = "C"; a["tag"] = tag
            table.append(a)

    print("\n--- STAGE C RESULTS (DP, 20x50) ---")
    print(f"{'config':<40}{'cumEps':>9}{'acc':>12}{'macroF1':>12}")
    for a in [x for x in table if x["stage"] == "C"]:
        print(f"{a['tag']:<40}{a['cum_epsilon_mean']:>9.3f}"
              f"{a['accuracy_mean']:>12.4f}{a['macro_f1_mean']:>12.4f}")

    # ---------------- STAGE D: clipping-disabled diagnostic
    print("\n" + "=" * 78)
    print("STAGE D: clipping-disabled diagnostic (NoDP, winner config)")
    print("=" * 78)
    wm = winner["meta"]
    tagD = (f"D_noclip_{wm['optimizer']}_lr{wm['lr']}_m{wm['momentum']}"
            f"_s{wm['steps_per_round']}_r{wm['rounds']}")
    runsD = [do_run(tagD, sd, use_dp=False, eps=None,
                    optimizer=wm["optimizer"], lr=wm["lr"],
                    momentum=wm["momentum"], steps=wm["steps_per_round"],
                    rounds=wm["rounds"], clip_enabled=False,
                    splits=splits, Xt=Xt, yt=yt, cn=cn) for sd in SEEDS]
    aD = agg(runsD); aD["stage"] = "D"; aD["tag"] = tagD
    table.append(aD)
    print(f"\nwith clipping    : acc={winner['accuracy_mean']:.4f} "
          f"mF1={winner['macro_f1_mean']:.4f}")
    print(f"without clipping : acc={aD['accuracy_mean']:.4f} "
          f"mF1={aD['macro_f1_mean']:.4f}  diverged={aD['diverged']}")
    if aD["diverged"] or aD["accuracy_mean"] < winner["accuracy_mean"] - 0.05:
        print(">>> Clipping is doing OPTIMISATION work as well as privacy work.")
        print("    The 'identical algorithm minus noise' claim must be rewritten.")
    else:
        print(">>> Clipping is doing only privacy work at this lr.")
        print("    The 'identical algorithm minus noise' claim holds.")

    # ---------------- CSV + raw
    cols = ["stage", "tag", "optimizer", "lr", "momentum", "steps_per_round",
            "rounds", "total_gradient_steps", "use_dp", "epsilon_t",
            "clip_enabled", "n_seeds", "accuracy_mean", "accuracy_std",
            "macro_f1_mean", "macro_f1_std", "weighted_f1_mean",
            "weighted_f1_std", "cum_epsilon_mean", "diverged", "wallclock_s_mean"]
    lines = [",".join(cols)]
    for a in table:
        m = a["meta"]
        lines.append(",".join([
            a["stage"], a["tag"], m["optimizer"], f"{m['lr']}", f"{m['momentum']}",
            str(m["steps_per_round"]), str(m["rounds"]),
            str(m["total_gradient_steps"]), str(m["use_dp"]),
            "" if m["epsilon_t"] is None else f"{m['epsilon_t']}",
            str(m["clip_enabled"]), str(a["n_seeds"]),
            f"{a['accuracy_mean']:.6f}", f"{a['accuracy_std']:.6f}",
            f"{a['macro_f1_mean']:.6f}", f"{a['macro_f1_std']:.6f}",
            f"{a['weighted_f1_mean']:.6f}", f"{a['weighted_f1_std']:.6f}",
            f"{a['cum_epsilon_mean']:.6f}", str(a["diverged"]),
            f"{a['wallclock_s_mean']:.1f}",
        ]))
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"seeds": SEEDS, "q": Q, "budgets": budgets,
               "p1_references": {"central_mlp_acc": CENTRAL_MLP_ACC,
                                 "central_rf_acc": CENTRAL_RF_ACC},
               "v2_fed_nodp": {"acc": V2_FED_NODP_ACC, "mf1": V2_FED_NODP_MF1},
               "winner": winner, "table": table}, RAW_PATH)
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
        except Exception: pass
        sys.exit(code)
