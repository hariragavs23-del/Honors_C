"""
P2.5 items A2/A3/A4: sweep the clipping norm C, and separate clipping-bias cost
from noise cost.

Why this run exists
-------------------
C has been fixed at 1.0 across every version of this project and never swept. It
is the most standard DP-SGD hyperparameter and the last untuned axis. P2 showed
that clipping bias, not Gaussian noise, dominates the utility cost at moderate
budgets (-0.0515 macro-F1 from clipping alone versus -0.0039 from noise at
eps_t=1.0), which makes C the largest remaining lever.

C is NOT a free-utility knob. Because sigma = z*C, raising C reduces clipping
bias but scales the injected noise by exactly the same factor. There is a
genuine interior optimum under DP and it need not coincide with the NoDP
optimum. At NoDP (z=0) there is no noise term at all, so utility should be
monotone non-decreasing in C up to the point where large raw gradients start to
destabilise training -- which is itself worth measuring.

Design
------
Grid: C in {0.5, 1.0, 2.0, 4.0, 8.0, 16.0}, evaluated at NoDP and at
eps_t in {0.1, 0.5, 1.0}. 3 seeds per cell. Adam lr=0.01, 20 steps/round x 50
rounds, q=0.05 fixed, delta=1e-5, same partition as every other phase.

BOUNDARY CLOSURE (the rule that changed the P2 result): after the base grid,
each privacy level is checked independently. If that level's best C sits at the
edge of the tested set, the grid is extended outward along the ladder
[0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128] and the level is re-checked,
up to MAX_EXTENSIONS times per level. No boundary point is reported as an
optimum.

Two reference runs make the decomposition possible:
  R_unclip_nodp  C=1e9, NoDP -- effectively unclipped (the clipping factor is
                 always clamped to 1) through the identical code path
  R_noclipflag_nodp  clip_enabled=False, NoDP -- the separate code path used by
                 P2 stage D. Running both validates that "C=1e9" and "clipping
                 physically disabled" agree, so the unclipped reference is not
                 an artifact of one implementation.

DECOMPOSITION (item A3). For every (C, eps_t) cell, with U = the unclipped NoDP
result:
    clipping_bias_cost(C)   = U            - NoDP(C)
    noise_cost(C, eps_t)    = NoDP(C)      - DP(C, eps_t)
    total_cost(C, eps_t)    = U            - DP(C, eps_t)
                            = clipping_bias_cost + noise_cost   (exactly)
The crossover between the bias-dominated and noise-dominated regimes is where
these two terms cross, and locating it is the scientifically interesting output
of this item -- more than the winning C value.

SELECTION DISCIPLINE: the best C is reported PER PRIVACY LEVEL (item A4). If the
optimum differs between NoDP and tight budgets, that is a reportable interaction
of the same class as the optimizer inversion found in P2, and it is disclosed as
a finding rather than resolved by silently picking one value for everything
downstream.

Outputs: results/tables/v3/p2_5_clipping_sweep.csv
         results/tables/v3/p2_5_clipping_decomposition.csv
         results/tables/v3/p2_5_clipping_raw.json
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
    run_federated, save_json,
)

SEEDS = [42, 123, 456]
PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
Q, DELTA = 0.05, 1e-5
STEPS, ROUNDS = 20, 50
OPT, LR, MOM = "adam", 0.01, 0.0
DP_EPS = [0.1, 0.5, 1.0]
BASE_C = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
LADDER = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
MAX_EXTENSIONS = 3
BIG_C = 1e9

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p2_5_runs"
V3.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p2_5_clipping_sweep.log"
CSV_PATH = V3 / "p2_5_clipping_sweep.csv"
DEC_PATH = V3 / "p2_5_clipping_decomposition.csv"
RAW_PATH = V3 / "p2_5_clipping_raw.json"

CLASSES = ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]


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
log = logging.getLogger("p2_5a2")


def tag_for(C: float, eps: Optional[float]) -> str:
    lvl = "nodp" if eps is None else f"eps{eps}"
    return f"S_C{C:g}_{lvl}"


def do_run(tag: str, seed: int, *, clip_norm: float, use_dp: bool,
           eps: Optional[float], clip_enabled: bool,
           splits, Xt, yt, cn) -> Dict[str, Any]:
    p = RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    cfg = RunConfig(
        name=tag, use_dp=use_dp, epsilon_t=eps, q=Q, local_epochs=STEPS * Q,
        clip_norm=clip_norm, delta=DELTA, optimizer=OPT, lr=LR, momentum=MOM,
        weight_decay=1e-4, n_rounds=ROUNDS, clip_enabled=clip_enabled,
    )
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits, X_test=Xt,
                      y_test=yt, class_names=cn, log=log, progress_every=25)
    r["tag"] = tag
    save_json(r, p)
    fin = r["final"]
    log.info("[done] %s seed=%d acc=%.4f mF1=%.4f cumEps=%.3f clip%%=%.3f %.0fs",
             tag, seed, fin["accuracy"], fin["macro_f1"],
             fin["cumulative_epsilon"], fin["mean_frac_clipped"],
             r["wallclock_seconds"])
    return r


def agg(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    fin = [r["final"] for r in runs]
    nan_div = any(not math.isfinite(x["global_update_l2"])
                  for r in runs for x in r["per_round"])
    a = {
        "n_seeds": len(runs),
        "acc_mean": st.mean([f["accuracy"] for f in fin]),
        "acc_std": st.stdev([f["accuracy"] for f in fin]) if len(fin) > 1 else 0.0,
        "mf1_mean": st.mean([f["macro_f1"] for f in fin]),
        "mf1_std": st.stdev([f["macro_f1"] for f in fin]) if len(fin) > 1 else 0.0,
        "wf1_mean": st.mean([f["weighted_f1"] for f in fin]),
        "cum_eps": st.mean([f["cumulative_epsilon"] for f in fin]),
        "clip_frac": st.mean([f["mean_frac_clipped"] for f in fin]),
        "noise_to_signal": st.mean([f["mean_noise_to_signal"] for f in fin]),
        "grad_norm": st.mean([f["mean_per_example_grad_norm"] for f in fin]),
        "client_loss": st.mean([f["mean_client_loss"] for f in fin]),
        "sigma_abs": st.mean([f["sigma_abs"] for f in fin]),
        "z": st.mean([f["noise_multiplier_z"] for f in fin]),
        "nan_diverged": nan_div,
        "dead_classes": st.mean([sum(1 for c in CLASSES
                                     if f["per_class_f1"][c] < 0.01) for f in fin]),
        "wall_s": st.mean([r["wallclock_seconds"] for r in runs]),
        "per_seed_mf1": [round(f["macro_f1"], 4) for f in fin],
    }
    for c in CLASSES:
        a[f"f1_{c}"] = st.mean([f["per_class_f1"][c] for f in fin])
    return a


def main() -> None:
    print("\n" + "=" * 78)
    print("P2.5 A2/A3/A4: CLIPPING NORM SWEEP")
    print("=" * 78)
    print(f"config: {OPT} lr={LR}, {STEPS} steps/round x {ROUNDS} rounds, "
          f"q={Q} fixed, seeds={SEEDS}")
    print(f"base C grid: {BASE_C}")
    print(f"privacy levels: NoDP + eps_t in {DP_EPS}")
    print("note: sigma = z*C, so raising C reduces clipping bias AND scales "
          "noise by the same factor")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    cn = load_class_names()

    cells: Dict[Tuple[float, Optional[float]], Dict[str, Any]] = {}

    def evaluate_cell(C: float, eps: Optional[float]) -> Dict[str, Any]:
        key = (C, eps)
        if key in cells:
            return cells[key]
        tag = tag_for(C, eps)
        runs = [do_run(tag, sd, clip_norm=C, use_dp=eps is not None, eps=eps,
                       clip_enabled=True, splits=splits, Xt=Xt, yt=yt, cn=cn)
                for sd in SEEDS]
        a = agg(runs); a["C"] = C; a["epsilon_t"] = eps; a["tag"] = tag
        cells[key] = a
        return a

    # ---------------- unclipped references
    print("\n" + "-" * 78)
    print("REFERENCES: unclipped NoDP, by two independent code paths")
    print("-" * 78)
    ref_big = agg([do_run("R_unclip_nodp", sd, clip_norm=BIG_C, use_dp=False,
                          eps=None, clip_enabled=True, splits=splits, Xt=Xt,
                          yt=yt, cn=cn) for sd in SEEDS])
    ref_flag = agg([do_run("R_noclipflag_nodp", sd, clip_norm=1.0, use_dp=False,
                           eps=None, clip_enabled=False, splits=splits, Xt=Xt,
                           yt=yt, cn=cn) for sd in SEEDS])
    print(f"  C=1e9 (factor always 1)      : acc={ref_big['acc_mean']:.4f} "
          f"mF1={ref_big['mf1_mean']:.4f} clip%={ref_big['clip_frac']:.4f}")
    print(f"  clip_enabled=False (P2 path) : acc={ref_flag['acc_mean']:.4f} "
          f"mF1={ref_flag['mf1_mean']:.4f} clip%={ref_flag['clip_frac']:.4f}")
    dref = abs(ref_big["mf1_mean"] - ref_flag["mf1_mean"])
    print(f"  |difference| in macro-F1     : {dref:.4f} "
          f"({'AGREE' if dref < 0.01 else 'DISAGREE -- investigate'})")
    U_acc, U_mf1 = ref_big["acc_mean"], ref_big["mf1_mean"]
    print(f"  unclipped reference U        : acc={U_acc:.4f} mF1={U_mf1:.4f}")

    # ---------------- base grid
    print("\n" + "-" * 78)
    print("BASE GRID")
    print("-" * 78)
    levels: List[Optional[float]] = [None] + list(DP_EPS)
    tested: Dict[Optional[float], List[float]] = {lv: list(BASE_C) for lv in levels}
    for lv in levels:
        for C in BASE_C:
            evaluate_cell(C, lv)

    # ---------------- boundary closure, per privacy level
    print("\n" + "-" * 78)
    print("BOUNDARY CLOSURE (per privacy level)")
    print("-" * 78)
    closure_log: List[Dict[str, Any]] = []
    for lv in levels:
        name = "NoDP" if lv is None else f"eps_t={lv}"
        for it in range(MAX_EXTENSIONS + 1):
            cs = sorted(tested[lv])
            best = max(cs, key=lambda c: cells[(c, lv)]["mf1_mean"])
            at_low, at_high = best == cs[0], best == cs[-1]
            if not (at_low or at_high):
                print(f"  {name:<12} best C={best:g} is INTERIOR "
                      f"(mF1={cells[(best, lv)]['mf1_mean']:.4f})")
                closure_log.append({"level": name, "best_C": best,
                                    "interior": True, "extensions": it})
                break
            if it == MAX_EXTENSIONS:
                print(f"  {name:<12} best C={best:g} still on boundary after "
                      f"{it} extensions -- report as a BOUND, not an optimum")
                closure_log.append({"level": name, "best_C": best,
                                    "interior": False, "extensions": it})
                break
            nxt = None
            if at_high:
                above = [c for c in LADDER if c > cs[-1]]
                nxt = above[0] if above else None
            if nxt is None and at_low:
                below = [c for c in LADDER if c < cs[0]]
                nxt = below[-1] if below else None
            if nxt is None:
                print(f"  {name:<12} best C={best:g} on boundary and ladder "
                      f"exhausted -- report as a BOUND")
                closure_log.append({"level": name, "best_C": best,
                                    "interior": False, "extensions": it})
                break
            print(f"  {name:<12} best C={best:g} on {'upper' if at_high else 'lower'}"
                  f" boundary -> extending to C={nxt:g}")
            evaluate_cell(nxt, lv)
            tested[lv].append(nxt)

    # ---------------- results table
    all_C = sorted({c for lv in levels for c in tested[lv]})
    print("\n" + "=" * 78)
    print("CLIPPING SWEEP RESULTS (macro-F1, mean over 3 seeds)")
    print("=" * 78)
    hdr = f"{'C':>8}" + "".join(f"{('NoDP' if lv is None else f'eps={lv}'):>14}"
                                for lv in levels)
    print(hdr)
    for C in all_C:
        line = f"{C:>8g}"
        for lv in levels:
            if (C, lv) in cells:
                line += f"{cells[(C, lv)]['mf1_mean']:>14.4f}"
            else:
                line += f"{'-':>14}"
        print(line)
    print(f"{'unclip':>8}{U_mf1:>14.4f}")

    print("\nAccuracy, and the noise actually injected (sigma = z*C):")
    print(f"{'C':>8}{'level':>10}{'z':>10}{'sigma':>12}{'acc':>10}{'mF1':>10}"
          f"{'clip%':>9}{'n/s':>9}{'dead':>6}")
    for C in all_C:
        for lv in levels:
            if (C, lv) not in cells:
                continue
            a = cells[(C, lv)]
            print(f"{C:>8g}{('NoDP' if lv is None else f'{lv}'):>10}"
                  f"{a['z']:>10.3f}{a['sigma_abs']:>12.3f}{a['acc_mean']:>10.4f}"
                  f"{a['mf1_mean']:>10.4f}{100*a['clip_frac']:>8.1f}%"
                  f"{a['noise_to_signal']:>9.2f}{a['dead_classes']:>6.1f}")

    # ---------------- A4: best C per level
    print("\n" + "=" * 78)
    print("A4: DOES THE OPTIMAL C DEPEND ON THE PRIVACY BUDGET?")
    print("=" * 78)
    bests: Dict[str, Any] = {}
    for lv in levels:
        name = "NoDP" if lv is None else f"eps_t={lv}"
        cs = sorted(tested[lv])
        best = max(cs, key=lambda c: cells[(c, lv)]["mf1_mean"])
        a = cells[(best, lv)]
        at1 = cells[(1.0, lv)]
        bests[name] = {
            "best_C": best, "mf1": a["mf1_mean"], "acc": a["acc_mean"],
            "mf1_at_C1": at1["mf1_mean"], "acc_at_C1": at1["acc_mean"],
            "gain_mf1": a["mf1_mean"] - at1["mf1_mean"],
            "gain_acc": a["acc_mean"] - at1["acc_mean"],
            "per_seed_mf1": a["per_seed_mf1"],
            "per_seed_mf1_at_C1": at1["per_seed_mf1"],
        }
        print(f"  {name:<12} best C={best:<6g} mF1={a['mf1_mean']:.4f}  "
              f"(C=1.0 gives {at1['mf1_mean']:.4f}, "
              f"gain {a['mf1_mean']-at1['mf1_mean']:+.4f} mF1 / "
              f"{a['acc_mean']-at1['acc_mean']:+.4f} acc)")
    uniq = sorted({v["best_C"] for v in bests.values()})
    if len(uniq) == 1:
        print(f"\n  >>> The optimal C is the SAME ({uniq[0]:g}) at every privacy "
              f"level tested.")
    else:
        print(f"\n  >>> The optimal C DIFFERS across privacy levels: {uniq}.")
        print("      This is a budget-dependent hyperparameter interaction of the")
        print("      same class as the optimizer inversion found in P2, and must")
        print("      be reported as a finding rather than resolved silently.")

    # ---------------- A3: bias / noise decomposition
    print("\n" + "=" * 78)
    print("A3: CLIPPING-BIAS COST vs NOISE COST (macro-F1)")
    print("=" * 78)
    print(f"unclipped NoDP reference U: mF1={U_mf1:.4f} acc={U_acc:.4f}")
    print(f"\n{'C':>8}{'eps_t':>8}{'bias':>10}{'noise':>10}{'total':>10}"
          f"{'dominant':>12}{'noise/bias':>12}")
    dec_rows: List[Dict[str, Any]] = []
    for C in all_C:
        if (C, None) not in cells:
            continue
        nodp = cells[(C, None)]
        bias_mf1 = U_mf1 - nodp["mf1_mean"]
        bias_acc = U_acc - nodp["acc_mean"]
        for lv in DP_EPS:
            if (C, lv) not in cells:
                continue
            dp = cells[(C, lv)]
            noise_mf1 = nodp["mf1_mean"] - dp["mf1_mean"]
            noise_acc = nodp["acc_mean"] - dp["acc_mean"]
            tot_mf1 = U_mf1 - dp["mf1_mean"]
            dom = "clipping" if bias_mf1 > noise_mf1 else "noise"
            ratio = (noise_mf1 / bias_mf1) if abs(bias_mf1) > 1e-9 else float("inf")
            print(f"{C:>8g}{lv:>8}{bias_mf1:>10.4f}{noise_mf1:>10.4f}"
                  f"{tot_mf1:>10.4f}{dom:>12}{ratio:>12.2f}")
            dec_rows.append({
                "C": C, "epsilon_t": lv,
                "unclipped_mf1": U_mf1, "nodp_mf1": nodp["mf1_mean"],
                "dp_mf1": dp["mf1_mean"],
                "clipping_bias_cost_mf1": bias_mf1,
                "noise_cost_mf1": noise_mf1, "total_cost_mf1": tot_mf1,
                "unclipped_acc": U_acc, "nodp_acc": nodp["acc_mean"],
                "dp_acc": dp["acc_mean"],
                "clipping_bias_cost_acc": bias_acc,
                "noise_cost_acc": noise_acc,
                "total_cost_acc": U_acc - dp["acc_mean"],
                "dominant_term": dom, "noise_over_bias": ratio,
                "z": dp["z"], "sigma_abs": dp["sigma_abs"],
                "clip_frac_nodp": nodp["clip_frac"],
                "noise_to_signal": dp["noise_to_signal"],
            })

    print("\nCrossover, per privacy level (smallest tested C at which noise "
          "cost exceeds clipping-bias cost):")
    for lv in DP_EPS:
        cand = [r for r in dec_rows if r["epsilon_t"] == lv
                and r["noise_cost_mf1"] > r["clipping_bias_cost_mf1"]]
        if cand:
            c0 = min(cand, key=lambda r: r["C"])
            print(f"  eps_t={lv}: crossover at or below C={c0['C']:g} "
                  f"(bias {c0['clipping_bias_cost_mf1']:.4f} vs "
                  f"noise {c0['noise_cost_mf1']:.4f})")
        else:
            print(f"  eps_t={lv}: clipping bias dominates at EVERY tested C")

    # ---------------- write CSVs
    cols = ["tag", "C", "epsilon_t", "n_seeds", "z", "sigma_abs", "acc_mean",
            "acc_std", "mf1_mean", "mf1_std", "wf1_mean", "cum_eps",
            "clip_frac", "noise_to_signal", "grad_norm", "client_loss",
            "nan_diverged", "dead_classes", "wall_s", "per_seed_mf1"] + \
           [f"f1_{c}" for c in CLASSES]
    lines = [",".join(cols)]

    def emit(a: Dict[str, Any]) -> None:
        vals = []
        for c in cols:
            v = a.get(c, "")
            if c == "epsilon_t":
                vals.append("" if v is None else f"{v}")
            elif c == "per_seed_mf1":
                vals.append('"' + " ".join(str(x) for x in v) + '"')
            elif isinstance(v, float):
                vals.append(f"{v:.6f}")
            else:
                vals.append(str(v))
        lines.append(",".join(vals))

    for C in all_C:
        for lv in levels:
            if (C, lv) in cells:
                emit(cells[(C, lv)])
    for nm, a in (("R_unclip_nodp", ref_big), ("R_noclipflag_nodp", ref_flag)):
        a = dict(a); a["tag"] = nm; a["C"] = BIG_C if "unclip" in nm else 1.0
        a["epsilon_t"] = None
        emit(a)
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    dcols = list(dec_rows[0].keys())
    dl = [",".join(dcols)]
    for r in dec_rows:
        dl.append(",".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c])
                           for c in dcols))
    DEC_PATH.write_text("\n".join(dl) + "\n", encoding="utf-8")

    save_json({
        "seeds": SEEDS, "q": Q, "steps": STEPS, "rounds": ROUNDS,
        "optimizer": OPT, "lr": LR, "base_C": BASE_C, "ladder": LADDER,
        "tested_C_per_level": {("NoDP" if k is None else f"eps{k}"): sorted(v)
                               for k, v in tested.items()},
        "unclipped_reference": {"big_C": ref_big, "clip_disabled_flag": ref_flag,
                                "agreement_mf1_abs_diff": dref},
        "best_per_level": bests, "closure_log": closure_log,
        "cells": [{**v, "C": k[0], "epsilon_t": k[1]} for k, v in cells.items()],
        "decomposition": dec_rows,
    }, RAW_PATH)
    print(f"\nwrote {CSV_PATH}")
    print(f"wrote {DEC_PATH}")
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
