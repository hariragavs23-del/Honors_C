"""
P3 item B2: optimizer comparison at 10 seeds, at the C declared per level by B1.

Reads `p3b_clipping_verdicts.csv` for the C to use at each privacy level, so the
optimizer comparison is run at the clipping norm B1 actually declared rather than
at a value assumed in advance. Where B1's verdict is UNRESOLVED or MONOTONE the
rule is stated explicitly below and applied mechanically.

Arms (85% regime, validation-scored selection, test-scored reporting):
  Adam lr=1e-2, beta2=0.999   -- the declared optimizer
  SGD  lr=0.5,  momentum 0.9  -- the secondary arm; best SGD under DP in P2
  SGD  lr=2.0,  momentum 0.9  -- best SGD without privacy, and the configuration
                                 that collapses at eps_t=0.1

Every conclusion carries the beta2=0.999 qualifier: beta2 governs how much of the
NOISED gradient accumulates into Adam's second-moment estimate, so an
Adam-versus-SGD result under DP is not separable from the choice of beta2, and
beta2 was not swept (see the constant register).

SGD exists only at C=1 in this regime, so the SGD cells are fresh runs.

Outputs: results/tables/v3/p3b_optimizer_seeds10.csv
         results/tables/v3/p3b_optimizer_raw.json
         results/tables/v3/p3b_optimizer.log
"""

from __future__ import annotations

import csv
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

import numpy as np
from scipy import stats

from data.class_utils import load_class_names
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, load_global_test, load_training_pool,
    load_validation_split, run_federated, save_json,
)

from experiments.seeds import SEEDS  # single definition; see experiments/seeds.py
PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
Q, DELTA = 0.05, 1e-5
STEPS, ROUNDS = 20, 50
DP_EPS = [0.1, 0.5, 1.0]
LEVELS: List[Optional[float]] = [None] + DP_EPS
ARMS = [("adam", 0.01, 0.0), ("sgd", 0.5, 0.9), ("sgd", 2.0, 0.9)]
ALPHA_SIG = 0.05
FALLBACK_C = 4.0     # used only if the verdicts file is unreadable

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p3_runs"
LOG_PATH = V3 / "p3b_optimizer.log"
CSV_PATH = V3 / "p3b_optimizer_seeds10.csv"
RAW_PATH = V3 / "p3b_optimizer_raw.json"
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
log = logging.getLogger("p3b2")


DP_C = 8.0        # declared for all levels in the PRIMARY comparison
BIG_C = 1e9       # effectively unclipped: the clipping factor is always 1

# (epsilon_t, C, role). The PRIMARY comparison holds C CONSTANT at 8 across all
# four privacy levels, so that a change in the optimizer ranking can only be
# attributed to privacy. An earlier version of this script ran NoDP unclipped
# while the DP levels ran at C=8, which moved privacy and the clipping norm at
# the same time and made the inversion untestable -- the whole point of the
# comparison. The unclipped NoDP row is retained as a SECONDARY reference,
# labelled as such, because it is the correct non-private ceiling (B1 located no
# non-private optimum in C) and because whether SGD diverges there is itself a
# measured result about clipping doing optimisation work.
GRID: List[Tuple[Optional[float], float, str]] = [
    (None, DP_C, "primary"),
    (0.1, DP_C, "primary"),
    (0.5, DP_C, "primary"),
    (1.0, DP_C, "primary"),
    (None, BIG_C, "secondary_reference"),
]


def level_label(e: Optional[float]) -> str:
    return "NoDP" if e is None else f"eps_t={e}"


def b1_verdicts() -> Dict[str, str]:
    """B1's per-level verdicts, reported alongside but NOT used to choose C.

    B1 returned UNRESOLVED at every privacy level. C=8 is therefore declared as
    A CHOICE INSIDE AN UNRESOLVED RANGE, not an optimum: it is the validation
    argmax at eps_t in {0.5, 1.0}, the test argmax at eps_t=0.1, inside the
    unresolved set at every level, and well below the C >= 32 region B1 showed
    is harmful under privacy at every budget.
    """
    out: Dict[str, str] = {}
    p = V3 / "p3b_clipping_verdicts.csv"
    if p.exists():
        for r in csv.DictReader(open(p, encoding="utf-8")):
            out[r["level"]] = r["verdict"]
    return out


def tag_for(opt: str, lr: float, mom: float, C: float,
            eps: Optional[float]) -> str:
    lvl = "nodp" if eps is None else f"eps{eps}"
    return f"V_{opt}_lr{lr:g}_m{mom:g}_C{C:g}_{lvl}"


def do_run(opt: str, lr: float, mom: float, C: float, eps: Optional[float],
           seed: int, splits, Xv, yv, Xt, yt, cn) -> Dict[str, Any]:
    tag = tag_for(opt, lr, mom, C, eps)
    p = RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    cfg = RunConfig(name=tag, use_dp=eps is not None, epsilon_t=eps, q=Q,
                    local_epochs=STEPS * Q, clip_norm=C, delta=DELTA,
                    optimizer=opt, lr=lr, momentum=mom, weight_decay=1e-4,
                    n_rounds=ROUNDS, clip_enabled=True)
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits, X_test=Xv,
                      y_test=yv, X_eval2=Xt, y_eval2=yt, eval2_label=E2,
                      class_names=cn, log=log, progress_every=10**9)
    r["tag"] = tag
    save_json(r, p)
    fin = r["final"]
    log.info("[done] %s seed=%d VAL mF1=%.4f | TEST mF1=%.4f %.0fs", tag, seed,
             fin["macro_f1"], fin[E2]["macro_f1"], r["wallclock_seconds"])
    return r


def vec(runs: Dict[int, Dict[str, Any]], which: str,
        metric: str = "macro_f1") -> np.ndarray:
    seeds = sorted(runs)
    if which == "val":
        return np.asarray([runs[s]["final"][metric] for s in seeds], dtype=float)
    return np.asarray([runs[s]["final"][E2][metric] for s in seeds], dtype=float)


def paired(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    d = b - a
    o: Dict[str, Any] = {"n": int(d.size), "mean_diff": float(d.mean()),
                         "sd_diff": float(d.std(ddof=1)) if d.size > 1 else 0.0,
                         "n_pos": int((d > 0).sum())}
    o["cohen_dz"] = (float(d.mean() / d.std(ddof=1))
                     if d.size > 1 and d.std(ddof=1) > 0 else float("nan"))
    try:
        o["wilcoxon_p"] = float(stats.wilcoxon(
            b, a, alternative="two-sided", zero_method="wilcox",
            method="exact").pvalue)
    except Exception:
        o["wilcoxon_p"] = float("nan")
    try:
        o["t_p"] = float(stats.ttest_rel(b, a).pvalue)
    except Exception:
        o["t_p"] = float("nan")
    return o


def holm(ps: Dict[Any, float], alpha: float = ALPHA_SIG):
    valid = [(k, p) for k, p in ps.items() if p == p]
    m = len(valid)
    out: Dict[Any, Dict[str, Any]] = {}
    prev = 0.0
    for i, (k, p) in enumerate(sorted(valid, key=lambda kv: kv[1])):
        adj = min(1.0, max(prev, (m - i) * p)); prev = adj
        out[k] = {"p_raw": p, "p_holm": adj, "reject": adj < alpha}
    for k, p in ps.items():
        out.setdefault(k, {"p_raw": p, "p_holm": float("nan"), "reject": False})
    return out


def diverged(runs: Dict[int, Dict[str, Any]]) -> Tuple[int, int]:
    """(number of NaN-diverged seeds, total seeds)."""
    n = 0
    for s in runs:
        if any(not math.isfinite(x["global_update_l2"])
               for x in runs[s]["per_round"]):
            n += 1
    return n, len(runs)


def main() -> None:
    verd = b1_verdicts()
    print("\n" + "=" * 78)
    print(f"P3 B2: OPTIMIZER COMPARISON AT {len(SEEDS)} SEEDS (85% regime)")
    print("=" * 78)
    print(f"seeds ({len(SEEDS)}): {SEEDS}")
    print("Adam is at beta2=0.999 (PyTorch default, NOT swept). Every "
          "Adam-vs-SGD conclusion below is scoped to that value.")
    print(f"\nPRIMARY comparison holds C CONSTANT at {DP_C:g} across all four "
          "privacy levels, so a ranking change can only be attributed to")
    print("privacy. C=8 is a CHOICE INSIDE AN UNRESOLVED RANGE (B1 verdicts "
          "below), not an optimum.")
    print("SECONDARY: unclipped NoDP, as the non-private ceiling reference.")
    for e, C, role in GRID:
        print(f"  {level_label(e):<12} C={C:<8g} {role:<20} "
              f"(B1: {verd.get(level_label(e), 'n/a')})")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    full, _ = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    splits, Xv, yv, _ = load_validation_split(full)
    cn = load_class_names()

    cells: Dict[Tuple[str, float, float, Optional[float], float],
                Dict[int, Dict[str, Any]]] = {}
    n_new = n_reuse = 0
    total = len(ARMS) * len(GRID)
    done = 0
    for e, C, role in GRID:
        for opt, lr, mom in ARMS:
            got: Dict[int, Dict[str, Any]] = {}
            for sd in SEEDS:
                tg = tag_for(opt, lr, mom, C, e)
                existed = (RUNS / f"{tg.replace('.', 'p')}_seed{sd}.json").exists()
                got[sd] = do_run(opt, lr, mom, C, e, sd, splits, Xv, yv, Xt,
                                 yt, cn)
                if existed:
                    n_reuse += 1
                else:
                    n_new += 1
            cells[(opt, lr, mom, e, C)] = got
            done += 1
            log.info(">>> progress %d/%d (%s lr=%g C=%g %s %s) reuse %d new %d",
                     done, total, opt, lr, C, level_label(e), role,
                     n_reuse, n_new)

    # ---------------- divergence census FIRST: a diverged cell is not a utility
    # number and must never enter a comparison as one.
    print("\n" + "=" * 78)
    print("DIVERGENCE CENSUS (NaN global update at any round)")
    print("=" * 78)
    print(f"{'arm':<24}{'level':<12}{'C':>9}{'role':<22}{'diverged':>10}"
          f"{'usable':>8}")
    div: Dict[Tuple, Tuple[int, int]] = {}
    for e, C, role in GRID:
        for opt, lr, mom in ARMS:
            k = (opt, lr, mom, e, C)
            nd, nt = diverged(cells[k])
            div[k] = (nd, nt)
            nm = f"{opt} lr={lr:g}" + (f" m={mom:g}" if opt == "sgd" else "")
            print(f"{nm:<24}{level_label(e):<12}{C:>9g}{role:<22}"
                  f"{f'{nd}/{nt}':>10}{f'{nt-nd}/{nt}':>8}")
    any_div = [k for k, (nd, _n) in div.items() if nd > 0]
    if any_div:
        print("\nDiverged cells are EXCLUDED from all paired tests below and "
              "reported as DIVERGED, not as utility values.")

    # ---------------- results, primary grid (constant C)
    prim_levels = [e for e, C, role in GRID if role == "primary"]
    print("\n" + "=" * 78)
    print(f"PRIMARY: MACRO-F1 at CONSTANT C={DP_C:g} ({len(SEEDS)} seeds)  "
          "validation / test")
    print("=" * 78)
    print(f"{'arm':<24}" + "".join(f"{level_label(e):>24}"
                                   for e in prim_levels))
    for opt, lr, mom in ARMS:
        nm = f"{opt} lr={lr:g}" + (f" m={mom:g}" if opt == "sgd" else "")
        line = f"{nm:<24}"
        for e in prim_levels:
            k = (opt, lr, mom, e, DP_C)
            nd, nt = div[k]
            if nd == nt:
                line += f"{'DIVERGED':>24}"
            else:
                line += (f"{vec(cells[k],'val').mean():>11.4f}"
                         f"{vec(cells[k],'test').mean():>13.4f}")
        print(line)

    print("\n" + "-" * 78)
    print("SECONDARY reference: unclipped NoDP")
    print("-" * 78)
    for opt, lr, mom in ARMS:
        k = (opt, lr, mom, None, BIG_C)
        nd, nt = div[k]
        nm = f"{opt} lr={lr:g}" + (f" m={mom:g}" if opt == "sgd" else "")
        if nd == nt:
            print(f"  {nm:<24} DIVERGED in {nd}/{nt} seeds -- no utility value")
        else:
            print(f"  {nm:<24} val {vec(cells[k],'val').mean():.4f}  "
                  f"test {vec(cells[k],'test').mean():.4f}"
                  + (f"  ({nd}/{nt} seeds diverged)" if nd else ""))

    # ---------------- primary inversion test at constant C
    print("\n" + "=" * 78)
    print(f"PRIMARY TEST: optimizer ranking across privacy at CONSTANT "
          f"C={DP_C:g}")
    print("Adam(beta2=0.999) minus SGD arm, validation-scored, Holm within "
          "level")
    print("=" * 78)
    rows: List[Dict[str, Any]] = []
    for e in prim_levels:
        lab = level_label(e)
        ka = ("adam", 0.01, 0.0, e, DP_C)
        if div[ka][0] == div[ka][1]:
            print(f"\n--- {lab}: Adam DIVERGED, comparison skipped ---")
            continue
        a = vec(cells[ka], "val")
        tests: Dict[str, Dict[str, Any]] = {}
        skipped: List[str] = []
        for opt, lr, mom in ARMS[1:]:
            k = (opt, lr, mom, e, DP_C)
            nd, nt = div[k]
            nmk = f"sgd_lr{lr:g}"
            if nd > 0:
                skipped.append(f"{nmk} ({nd}/{nt} diverged)")
                continue
            tests[nmk] = paired(vec(cells[k], "val"), a)   # adam minus sgd
        adj = holm({k: v["wilcoxon_p"] for k, v in tests.items()})
        print(f"\n--- {lab} (C={DP_C:g}, B1 verdict "
              f"{verd.get(lab, 'n/a')}) ---")
        print(f"{'comparison':<28}{'mean diff':>11}{'d_z':>8}{'signs':>8}"
              f"{'W p':>9}{'Holm p':>9}{'separated':>11}")
        for k, t in tests.items():
            t.update(adj[k])
            print(f"{'adam - ' + k:<28}{t['mean_diff']:>+11.4f}"
                  f"{t['cohen_dz']:>8.2f}{str(t['n_pos'])+'/'+str(t['n']):>8}"
                  f"{t['wilcoxon_p']:>9.4f}{t['p_holm']:>9.4f}"
                  f"{('yes' if t['reject'] else 'NO'):>11}")
            rows.append({"level": lab, "C": DP_C, "role": "primary",
                         "b1_verdict": verd.get(lab, ""),
                         "comparison": f"adam_lr0.01 - {k}", **t})
        for s in skipped:
            print(f"{'adam - ' + s:<28}{'EXCLUDED (divergence)':>50}")
        if tests:
            best = max(tests.items(), key=lambda kv: -kv[1]["mean_diff"])
            win = ("Adam" if all(t["mean_diff"] > 0 for t in tests.values())
                   else "SGD" if all(t["mean_diff"] < 0 for t in tests.values())
                   else "mixed")
            sepd = [k for k, t in tests.items() if t["reject"]]
            print(f"  >>> {lab}: sign favours {win}; separated from "
                  f"{sepd if sepd else 'nothing'}")

    # ---------------- does clipping do optimisation work at lr=2.0?
    print("\n" + "=" * 78)
    print("DOES CLIPPING DO OPTIMISATION WORK AT SGD lr=2.0?")
    print("=" * 78)
    k_un = ("sgd", 2.0, 0.9, None, BIG_C)
    k_c8 = ("sgd", 2.0, 0.9, None, DP_C)
    nd_un, nt_un = div[k_un]
    nd_c8, nt_c8 = div[k_c8]
    print(f"  SGD lr=2.0 m=0.9, NoDP, unclipped : diverged {nd_un}/{nt_un}")
    print(f"  SGD lr=2.0 m=0.9, NoDP, C=8       : diverged {nd_c8}/{nt_c8}", end="")
    if nd_c8 < nt_c8:
        print(f", val macro-F1 {vec(cells[k_c8],'val').mean():.4f}")
    else:
        print()
    if nd_un == nt_un and nd_c8 == 0:
        print("  >>> MEASURED: clipping at C=8 is doing OPTIMISATION work at "
              "this learning rate.")
        print("      Unclipped diverges in every seed; clipped trains stably. "
              "This is a measured")
        print("      result, not an inference, and it qualifies the "
              "'identical algorithm minus noise'")
        print("      framing: the NoDP baseline is a clean control only at "
              "learning rates where")
        print("      clipping is not load-bearing.")
    elif nd_un == 0 and nd_c8 == 0:
        print("  >>> Both train stably; clipping is not load-bearing at this "
              "learning rate.")
    else:
        print("  >>> Mixed or both diverged; reported as measured.")
    rows.append({"level": "clipping_optimisation_work", "C": DP_C,
                 "role": "diagnostic", "b1_verdict": "",
                 "comparison": "sgd_lr2.0 NoDP unclipped vs C=8",
                 "n": nt_un, "mean_diff": float("nan"),
                 "sd_diff": float("nan"), "cohen_dz": float("nan"),
                 "n_pos": 0, "wilcoxon_p": float("nan"), "t_p": float("nan"),
                 "p_holm": float("nan"), "reject": False,
                 "diverged_unclipped": nd_un, "diverged_C8": nd_c8})

    # ---------------- the CLIPPED collapse at eps_t=0.1 (distinct from the above)
    print("\n" + "=" * 78)
    print("SGD lr=2.0 CLIPPED COLLAPSE AT eps_t=0.1 "
          "(distinct from unclipped divergence)")
    print("=" * 78)
    ka = ("sgd", 2.0, 0.9, None, DP_C)
    kb = ("sgd", 2.0, 0.9, 0.1, DP_C)
    if div[ka][0] == div[ka][1] or div[kb][0] == div[kb][1]:
        print("  one of the two cells diverged; the clipped-collapse "
              "comparison is not made")
    else:
        a = vec(cells[ka], "val")
        b = vec(cells[kb], "val")
        t = paired(a, b)
        dead = st.mean([sum(1 for c in CLASSES
                            if cells[kb][s]["final"]["per_class_f1"][c] < 0.01)
                        for s in sorted(cells[kb])])
        print(f"  at C={DP_C:g}: NoDP macro-F1 {a.mean():.4f} -> eps_t=0.1 "
              f"{b.mean():.4f}")
        print(f"  mean diff {t['mean_diff']:+.4f}  d_z {t['cohen_dz']:+.2f}  "
              f"signs {t['n_pos']}/{t['n']}  Wilcoxon p {t['wilcoxon_p']:.5f}")
        print(f"  mean dead classes at eps_t=0.1: {dead:.2f} of 5")
        if t["wilcoxon_p"] < ALPHA_SIG and t["mean_diff"] < 0:
            print(f"  >>> CLIPPED COLLAPSE CONFIRMED at {len(SEEDS)} seeds. This is a "
                  "NOISE-driven failure with")
            print("      finite update norms, and is a different phenomenon "
                  "from the unclipped divergence above.")
        else:
            print("  >>> CLIPPED COLLAPSE NOT CONFIRMED -- reported as "
                  "measured.")
        rows.append({"level": "sgd2.0_C8_nodp_vs_eps0.1", "C": DP_C,
                     "role": "diagnostic", "b1_verdict": "",
                     "comparison": "sgd_lr2.0 C=8 NoDP - eps0.1",
                     **t, "dead_classes_eps0.1": dead})

    # ---------------- CSV
    base = ["level", "C", "role", "b1_verdict", "comparison", "n", "mean_diff",
            "sd_diff", "cohen_dz", "n_pos", "wilcoxon_p", "t_p", "p_holm",
            "reject", "dead_classes_eps0.1", "diverged_unclipped",
            "diverged_C8"]
    lines = [",".join(base)]
    for r in rows:
        lines.append(",".join(
            ("" if r.get(c) is None else
             (f"{r[c]:.6g}" if isinstance(r.get(c), float) else str(r.get(c, ""))))
            for c in base))
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    role_of = {(e, C): role for e, C, role in GRID}
    cell_rows = []
    for (opt, lr, mom, lv, C), runs in cells.items():
        v, tt = vec(runs, "val"), vec(runs, "test")
        nd, nt = div[(opt, lr, mom, lv, C)]
        cell_rows.append({
            "optimizer": opt, "lr": lr, "momentum": mom,
            "epsilon_t": lv, "C": C, "role": role_of.get((lv, C), ""),
            "n_seeds": len(runs), "n_diverged": nd,
            "val_mf1_mean": None if nd == nt else float(v.mean()),
            "val_mf1_sd": None if nd == nt else float(v.std(ddof=1)),
            "test_mf1_mean": None if nd == nt else float(tt.mean()),
            "test_mf1_sd": None if nd == nt else float(tt.std(ddof=1)),
            "per_seed_val_mf1": [round(float(x), 4) for x in v],
            "dead": st.mean([sum(1 for c in CLASSES
                                 if runs[s]["final"]["per_class_f1"][c] < 0.01)
                             for s in sorted(runs)]),
        })
    save_json({"seeds": SEEDS, "beta2": 0.999, "beta2_swept": False,
               "primary_C": DP_C,
               "primary_C_status": "CHOICE INSIDE AN UNRESOLVED RANGE, not an "
                                   "optimum (B1 returned UNRESOLVED at every "
                                   "level)",
               "grid": [{"epsilon_t": e, "C": C, "role": r} for e, C, r in GRID],
               "b1_verdicts": verd, "arms": ARMS, "cells": cell_rows,
               "tests": rows, "n_new": n_new, "n_reused": n_reuse}, RAW_PATH)
    print(f"\nruns reused {n_reuse}  newly executed {n_new}")
    print(f"wrote {CSV_PATH}")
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
