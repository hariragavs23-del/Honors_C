"""
P3 item A2/A3: re-rank the configuration on a validation shard, not on test.

What is audited
---------------
P2 selected the optimizer family and learning rate by macro-F1 on the test set;
P2.5 then selected the clipping norm C the same way. This script repeats BOTH
selections scoring on the held-out validation shard built by
p3_validation_shard.py, using the same seeds so the comparison is paired, and
reports whether the ranking agrees with the test-split ranking.

The confound, and the control
-----------------------------
A validation run differs from the run it audits in two ways: it trains on 85% of
each client's shard, and it is scored on validation instead of test. So every run
here is scored on BOTH sets from the same global model each round:

    val_*   : the 15% held-out shard  -> the selection signal
    test_*  : the untouched test set  -> the control

Comparing val against test *within* these runs isolates the scoring-set effect
(identical model, identical training data, different scoring set). Comparing the
test scores here against the existing 100%-data runs isolates the data-volume
effect. A3's verdict uses the first.

Stages, mirroring the original selection order
----------------------------------------------
V1  Optimizer sweep at C=1.0 (the value in force when P2 selected the
    optimizer): Adam lr in {1e-3, 3e-3, 1e-2, 3e-2}, SGD lr in
    {0.1, 0.5, 1.0, 2.0} at momentum 0.9, each at NoDP and eps_t in
    {0.1, 0.5, 1.0}. 32 cells.
V2  Clipping-norm sweep at the optimizer V1 selects (and additionally at Adam
    lr=1e-2 if V1 selects something else, so the incumbent is always measured):
    C in {0.5, 1, 2, 4, 8, 16, 32} at NoDP and eps_t in {0.1, 0.5, 1.0}.
    28 cells per optimizer.

Boundary closure is applied to both stages, as in P2/P2.5: an optimum on a grid
edge is an unexplored direction, not an optimum, so the grid is extended.

Seeds {42,123,456} -- the same seeds as the test-split selection, so every
comparison is paired.

Outputs: results/tables/v3/p3_validation_reranking.csv
         results/tables/v3/p3_validation_rerank_raw.json
         results/tables/v3/p3_validation_rerank.log
"""

from __future__ import annotations

import json
import logging
import math
import statistics as st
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

SEEDS = [42, 123, 456]
PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
Q, DELTA = 0.05, 1e-5
STEPS, ROUNDS = 20, 50
DP_EPS = [0.1, 0.5, 1.0]
LEVELS: List[Optional[float]] = [None] + DP_EPS

ADAM_LRS = [1e-3, 3e-3, 1e-2, 3e-2]
SGD_LRS = [0.1, 0.5, 1.0, 2.0]
ADAM_LADDER = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
SGD_LADDER = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0]
BASE_C = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
C_LADDER = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
MAX_EXT = 2

# incumbent declared by P2/P2.5 on the TEST split, for the agreement check
INCUMBENT = {"optimizer": "adam", "lr": 1e-2, "momentum": 0.0, "C": 8.0}

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p3_runs"
V3.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p3_validation_rerank.log"
CSV_PATH = V3 / "p3_validation_reranking.csv"
RAW_PATH = V3 / "p3_validation_rerank_raw.json"

CLASSES = ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]
E2 = "test_eval"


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
log = logging.getLogger("p3a")


def do_run(tag: str, seed: int, *, opt: str, lr: float, mom: float,
           C: float, eps: Optional[float], splits, Xv, yv, Xt, yt,
           cn) -> Dict[str, Any]:
    p = RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    cfg = RunConfig(
        name=tag, use_dp=eps is not None, epsilon_t=eps, q=Q,
        local_epochs=STEPS * Q, clip_norm=C, delta=DELTA, optimizer=opt,
        lr=lr, momentum=mom, weight_decay=1e-4, n_rounds=ROUNDS,
        clip_enabled=True,
    )
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits,
                      X_test=Xv, y_test=yv,           # PRIMARY = validation
                      X_eval2=Xt, y_eval2=yt, eval2_label=E2,  # control = test
                      class_names=cn, log=log, progress_every=50)
    r["tag"] = tag
    r["meta"] = {"optimizer": opt, "lr": lr, "momentum": mom, "clip_norm": C,
                 "epsilon_t": eps, "steps_per_round": STEPS, "rounds": ROUNDS}
    save_json(r, p)
    fin = r["final"]
    log.info("[done] %s seed=%d VAL acc=%.4f mF1=%.4f | TEST acc=%.4f mF1=%.4f "
             "cumEps=%.3f %.0fs", tag, seed, fin["accuracy"], fin["macro_f1"],
             fin[E2]["accuracy"], fin[E2]["macro_f1"],
             fin["cumulative_epsilon"], r["wallclock_seconds"])
    return r


def agg(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    fin = [r["final"] for r in runs]
    a: Dict[str, Any] = {
        "n_seeds": len(runs),
        "val_acc_mean": st.mean([f["accuracy"] for f in fin]),
        "val_acc_std": st.stdev([f["accuracy"] for f in fin]) if len(fin) > 1 else 0.0,
        "val_mf1_mean": st.mean([f["macro_f1"] for f in fin]),
        "val_mf1_std": st.stdev([f["macro_f1"] for f in fin]) if len(fin) > 1 else 0.0,
        "test_acc_mean": st.mean([f[E2]["accuracy"] for f in fin]),
        "test_acc_std": st.stdev([f[E2]["accuracy"] for f in fin]) if len(fin) > 1 else 0.0,
        "test_mf1_mean": st.mean([f[E2]["macro_f1"] for f in fin]),
        "test_mf1_std": st.stdev([f[E2]["macro_f1"] for f in fin]) if len(fin) > 1 else 0.0,
        "cum_eps": st.mean([f["cumulative_epsilon"] for f in fin]),
        "clip_frac": st.mean([f["mean_frac_clipped"] for f in fin]),
        "nan_diverged": any(not math.isfinite(x["global_update_l2"])
                            for r in runs for x in r["per_round"]),
        "val_dead": st.mean([sum(1 for c in CLASSES
                                 if f["per_class_f1"][c] < 0.01) for f in fin]),
        "wall_s": st.mean([r["wallclock_seconds"] for r in runs]),
        "per_seed_val_mf1": [round(f["macro_f1"], 4) for f in fin],
        "per_seed_test_mf1": [round(f[E2]["macro_f1"], 4) for f in fin],
        "meta": runs[0]["meta"],
    }
    for c in CLASSES:
        a[f"val_f1_{c}"] = st.mean([f["per_class_f1"][c] for f in fin])
        a[f"test_f1_{c}"] = st.mean([f[E2]["per_class_f1"][c] for f in fin])
    return a


def main() -> None:
    print("\n" + "=" * 78)
    print("P3 A2/A3: VALIDATION RE-RANKING (scored on validation, control on test)")
    print("=" * 78)
    print(f"seeds={SEEDS} (paired with the test-split selection)  "
          f"budget={STEPS}x{ROUNDS}  q={Q}")
    print(f"incumbent declared on test: {INCUMBENT}")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    full, pmeta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    splits, Xv, yv, vmeta = load_validation_split(full)
    cn = load_class_names()
    print(f"training on 85% shards: {[len(a[1]) for a in splits]}")
    print(f"validation shard: {Xv.shape}  test: {Xt.shape}")

    cells: Dict[Tuple, Dict[str, Any]] = {}

    def cell(opt: str, lr: float, mom: float, C: float,
             eps: Optional[float]) -> Dict[str, Any]:
        key = (opt, lr, mom, C, eps)
        if key in cells:
            return cells[key]
        lvl = "nodp" if eps is None else f"eps{eps}"
        tag = f"V_{opt}_lr{lr:g}_m{mom:g}_C{C:g}_{lvl}"
        runs = [do_run(tag, sd, opt=opt, lr=lr, mom=mom, C=C, eps=eps,
                       splits=splits, Xv=Xv, yv=yv, Xt=Xt, yt=yt, cn=cn)
                for sd in SEEDS]
        a = agg(runs)
        a.update({"tag": tag, "optimizer": opt, "lr": lr, "momentum": mom,
                  "C": C, "epsilon_t": eps, "stage": "V1" if C == 1.0 else "V2"})
        cells[key] = a
        return a

    # ================= V1: optimizer sweep at C=1.0
    print("\n" + "=" * 78)
    print("V1: OPTIMIZER SWEEP at C=1.0 (the C in force when P2 chose the optimizer)")
    print("=" * 78)
    fam: Dict[str, List[float]] = {"adam": list(ADAM_LRS), "sgd": list(SGD_LRS)}
    ladder = {"adam": ADAM_LADDER, "sgd": SGD_LADDER}
    mom_of = {"adam": 0.0, "sgd": 0.9}
    for f_ in ("adam", "sgd"):
        for lr in fam[f_]:
            for lv in LEVELS:
                cell(f_, lr, mom_of[f_], 1.0, lv)

    # boundary closure per family, on VALIDATION macro-F1 at NoDP and each eps
    print("\n--- V1 boundary closure (on validation macro-F1) ---")
    for f_ in ("adam", "sgd"):
        for it in range(MAX_EXT + 1):
            lrs = sorted(fam[f_])
            # rank on the mean validation macro-F1 across the DP levels plus
            # NoDP, exactly as the ranking that is being audited would
            def score(l: float) -> float:
                return st.mean([cell(f_, l, mom_of[f_], 1.0, lv)["val_mf1_mean"]
                                for lv in LEVELS])
            best = max(lrs, key=score)
            if best not in (lrs[0], lrs[-1]):
                print(f"  {f_:<5} best lr={best:g} INTERIOR")
                break
            if it == MAX_EXT:
                print(f"  {f_:<5} best lr={best:g} still on boundary -> BOUND")
                break
            nxt = None
            if best == lrs[-1]:
                above = [l for l in ladder[f_] if l > lrs[-1]]
                nxt = above[0] if above else None
            if nxt is None and best == lrs[0]:
                below = [l for l in ladder[f_] if l < lrs[0]]
                nxt = below[-1] if below else None
            if nxt is None:
                print(f"  {f_:<5} best lr={best:g} boundary, ladder exhausted -> BOUND")
                break
            print(f"  {f_:<5} best lr={best:g} on boundary -> extending to {nxt:g}")
            for lv in LEVELS:
                cell(f_, nxt, mom_of[f_], 1.0, lv)
            fam[f_].append(nxt)

    def show(title: str, rows: List[Dict[str, Any]]) -> None:
        print(f"\n{title}")
        print(f"{'config':<30}{'eps':>6}{'VAL mF1':>16}{'TEST mF1':>16}"
              f"{'val-test':>10}")
        for a in rows:
            e = "NoDP" if a["epsilon_t"] is None else f"{a['epsilon_t']}"
            print(f"{a['tag'][2:]:<30}{e:>6}"
                  f"{a['val_mf1_mean']:>9.4f}+/-{a['val_mf1_std']:.4f}"
                  f"{a['test_mf1_mean']:>9.4f}+/-{a['test_mf1_std']:.4f}"
                  f"{a['val_mf1_mean']-a['test_mf1_mean']:>+10.4f}")

    print("\n" + "=" * 78)
    print("V1 RESULTS")
    print("=" * 78)
    for lv in LEVELS:
        rows = sorted([a for k, a in cells.items()
                       if k[3] == 1.0 and k[4] == lv],
                      key=lambda z: -z["val_mf1_mean"])
        lab = "NoDP" if lv is None else f"eps_t={lv}"
        show(f"--- {lab} (ranked by VALIDATION macro-F1) ---", rows)
        best_val = rows[0]
        best_test = max(rows, key=lambda z: z["test_mf1_mean"])
        agree = best_val["tag"] == best_test["tag"]
        print(f"  best on VAL : {best_val['tag'][2:]} ({best_val['val_mf1_mean']:.4f})")
        print(f"  best on TEST: {best_test['tag'][2:]} ({best_test['test_mf1_mean']:.4f})")
        print(f"  {'AGREE' if agree else 'DISAGREE'}")

    # overall optimizer selection on validation, averaged over levels as above
    def fam_best(f_: str) -> Tuple[float, float]:
        lrs = sorted(fam[f_])
        b = max(lrs, key=lambda l: st.mean(
            [cell(f_, l, mom_of[f_], 1.0, lv)["val_mf1_mean"] for lv in LEVELS]))
        return b, st.mean([cell(f_, b, mom_of[f_], 1.0, lv)["val_mf1_mean"]
                           for lv in LEVELS])

    ab, asc = fam_best("adam")
    sb, ssc = fam_best("sgd")
    print("\n--- V1 optimizer selection on VALIDATION (mean over the 4 levels) ---")
    print(f"  adam best lr={ab:g}  mean val mF1={asc:.4f}")
    print(f"  sgd  best lr={sb:g}  mean val mF1={ssc:.4f}")
    sel_opt, sel_lr = ("adam", ab) if asc >= ssc else ("sgd", sb)
    print(f"  >>> validation selects {sel_opt} lr={sel_lr:g}")
    print(f"      test-split incumbent: {INCUMBENT['optimizer']} "
          f"lr={INCUMBENT['lr']:g}")

    # ================= V2: C sweep at the selected optimizer (+ incumbent)
    print("\n" + "=" * 78)
    print("V2: CLIPPING-NORM SWEEP")
    print("=" * 78)
    targets = [(sel_opt, sel_lr, mom_of[sel_opt])]
    inc = (INCUMBENT["optimizer"], INCUMBENT["lr"], INCUMBENT["momentum"])
    if (sel_opt, sel_lr) != (INCUMBENT["optimizer"], INCUMBENT["lr"]):
        targets.append(inc)
        print(f"  validation optimizer differs from the incumbent; sweeping C at "
              f"BOTH so the incumbent is always measured")
    Cs: Dict[Tuple[str, float], List[float]] = {}
    for opt, lr, mom in targets:
        Cs[(opt, lr)] = list(BASE_C)
        for C in BASE_C:
            for lv in LEVELS:
                cell(opt, lr, mom, C, lv)
        # boundary closure per privacy level
        for lv in LEVELS:
            for it in range(MAX_EXT + 1):
                cl = sorted(Cs[(opt, lr)])
                best = max(cl, key=lambda c: cell(opt, lr, mom, c, lv)["val_mf1_mean"])
                lab = "NoDP" if lv is None else f"eps_t={lv}"
                if best not in (cl[0], cl[-1]):
                    print(f"  {opt} lr={lr:g} {lab:<12} best C={best:g} INTERIOR")
                    break
                if it == MAX_EXT:
                    print(f"  {opt} lr={lr:g} {lab:<12} best C={best:g} BOUND")
                    break
                nxt = None
                if best == cl[-1]:
                    above = [c for c in C_LADDER if c > cl[-1]]
                    nxt = above[0] if above else None
                if nxt is None and best == cl[0]:
                    below = [c for c in C_LADDER if c < cl[0]]
                    nxt = below[-1] if below else None
                if nxt is None:
                    print(f"  {opt} lr={lr:g} {lab:<12} best C={best:g} BOUND "
                          f"(ladder exhausted)")
                    break
                print(f"  {opt} lr={lr:g} {lab:<12} best C={best:g} on boundary "
                      f"-> extending to C={nxt:g}")
                for l2 in LEVELS:
                    cell(opt, lr, mom, nxt, l2)
                Cs[(opt, lr)].append(nxt)

    print("\n" + "=" * 78)
    print("V2 RESULTS: best C per privacy level, VALIDATION vs TEST")
    print("=" * 78)
    v2summary: Dict[str, Any] = {}
    for opt, lr, mom in targets:
        print(f"\n### {opt} lr={lr:g}")
        print(f"{'level':<12}{'best C (VAL)':>14}{'val mF1':>10}"
              f"{'best C (TEST)':>15}{'test mF1':>10}{'agree':>8}")
        for lv in LEVELS:
            cl = sorted(Cs[(opt, lr)])
            bv = max(cl, key=lambda c: cell(opt, lr, mom, c, lv)["val_mf1_mean"])
            bt = max(cl, key=lambda c: cell(opt, lr, mom, c, lv)["test_mf1_mean"])
            lab = "NoDP" if lv is None else f"eps_t={lv}"
            print(f"{lab:<12}{bv:>14g}"
                  f"{cell(opt,lr,mom,bv,lv)['val_mf1_mean']:>10.4f}"
                  f"{bt:>15g}"
                  f"{cell(opt,lr,mom,bt,lv)['test_mf1_mean']:>10.4f}"
                  f"{('YES' if bv == bt else 'NO'):>8}")
            v2summary[f"{opt}_lr{lr:g}_{lab}"] = {
                "best_C_val": bv, "best_C_test": bt,
                "val_mf1_at_best_val": cell(opt, lr, mom, bv, lv)["val_mf1_mean"],
                "test_mf1_at_best_test": cell(opt, lr, mom, bt, lv)["test_mf1_mean"],
                "agree": bv == bt,
                "tested_C": cl,
            }
        # full grid, both scorings
        print(f"\n{'C':>8}" + "".join(
            f"{('NoDP' if lv is None else f'e={lv}'):>22}" for lv in LEVELS))
        print(f"{'':>8}" + "".join(f"{'val / test':>22}" for _ in LEVELS))
        for C in sorted(Cs[(opt, lr)]):
            line = f"{C:>8g}"
            for lv in LEVELS:
                a = cell(opt, lr, mom, C, lv)
                line += f"{a['val_mf1_mean']:>11.4f}{a['test_mf1_mean']:>11.4f}"
            print(line)

    # ================= A3 verdict
    print("\n" + "=" * 78)
    print("A3 VERDICT")
    print("=" * 78)
    inc_key = (INCUMBENT["optimizer"], INCUMBENT["lr"])
    val_C_at_inc = None
    if inc_key in Cs:
        mom_i = INCUMBENT["momentum"]
        # the incumbent C is declared for the DP regime; audit it there
        dp_best = {}
        for lv in DP_EPS:
            cl = sorted(Cs[inc_key])
            dp_best[lv] = max(cl, key=lambda c: cell(
                INCUMBENT["optimizer"], INCUMBENT["lr"], mom_i, c, lv)["val_mf1_mean"])
        print(f"validation best C at the incumbent optimizer, per DP level: "
              f"{ {k: f'{v:g}' for k, v in dp_best.items()} }")
        val_C_at_inc = dp_best

    opt_agree = (sel_opt, sel_lr) == (INCUMBENT["optimizer"], INCUMBENT["lr"])
    print(f"\noptimizer: validation selects {sel_opt} lr={sel_lr:g}; "
          f"incumbent {INCUMBENT['optimizer']} lr={INCUMBENT['lr']:g} -> "
          f"{'AGREE' if opt_agree else 'DISAGREE'}")

    verdict = {
        "optimizer_agrees": bool(opt_agree),
        "validation_optimizer": {"optimizer": sel_opt, "lr": sel_lr},
        "incumbent": INCUMBENT,
        "validation_best_C_per_dp_level":
            {str(k): float(v) for k, v in (val_C_at_inc or {}).items()},
        "v2_summary": v2summary,
    }

    # ================= CSV
    cols = ["stage", "tag", "optimizer", "lr", "momentum", "C", "epsilon_t",
            "n_seeds", "val_acc_mean", "val_acc_std", "val_mf1_mean",
            "val_mf1_std", "test_acc_mean", "test_acc_std", "test_mf1_mean",
            "test_mf1_std", "cum_eps", "clip_frac", "nan_diverged", "val_dead",
            "wall_s", "per_seed_val_mf1", "per_seed_test_mf1"] + \
           [f"val_f1_{c}" for c in CLASSES] + [f"test_f1_{c}" for c in CLASSES]
    lines = [",".join(cols)]
    for k in sorted(cells, key=lambda z: (z[0], z[1], z[3],
                                          -1 if z[4] is None else z[4])):
        a = cells[k]
        vals = []
        for c in cols:
            v = a.get(c, "")
            if c == "epsilon_t":
                vals.append("" if v is None else f"{v}")
            elif c in ("per_seed_val_mf1", "per_seed_test_mf1"):
                vals.append('"' + " ".join(str(x) for x in v) + '"')
            elif isinstance(v, float):
                vals.append(f"{v:.6f}")
            else:
                vals.append(str(v))
        lines.append(",".join(vals))
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"seeds": SEEDS, "budget": [STEPS, ROUNDS], "q": Q,
               "validation_meta": {k: vmeta[k] for k in
                                   ("val_frac", "val_seed", "audit")},
               "incumbent": INCUMBENT, "verdict": verdict,
               "cells": [{**v} for v in cells.values()]}, RAW_PATH)
    print(f"\nwrote {CSV_PATH}")
    print(f"wrote {RAW_PATH}")
    print(f"\ntotal cells: {len(cells)}  runs: {len(cells)*len(SEEDS)}")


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
