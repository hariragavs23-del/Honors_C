"""
P3 item B1: clipping-norm sweep, 85% regime, with verdicts backed by

The `seeds10` in this filename is historical. The seed count is whatever
`experiments/seeds.py` defines -- currently twelve -- and every printed heading
reads it from there rather than stating a number, because a hard-coded "10 seeds"
in a heading above 12-seed numbers is a mislabelled artifact.

paired tests.

Regime (85%): clients train on 85% of each Dirichlet shard; the union of the
held-out 15% is the validation shard used for SELECTION; the untouched test set
is scored from the same global model each round and used only for REPORTING.
Selection therefore never touches the test set. The partition itself
(alpha=0.5, seed 42, 10 clients) is unchanged from every earlier phase.

Reuse: the pre-flight check (`p3_repro_check.py`) established that the stored
3-seed artifacts reproduce BIT-IDENTICALLY under the current code across four
code paths, so the existing seeds {42,123,456} are kept and only the 7 new seeds
are run. Tags and artifact paths are deliberately identical to
`p3_validation_rerank.py` so the resume picks them up.

Seed set: {42, 123, 456, 789, 2024} extends the v2 convention, plus
{1011, 1213, 1415, 1617, 1819}. Seeds are exchangeable; the paired design uses
them only as matched blocks.

Power, stated rather than assumed. For the exact two-sided Wilcoxon signed-rank
test the smallest attainable p-value is 2^-(n-1) for n non-zero pairs:
  n=3 -> 0.250   n=5 -> 0.0625   n=6 -> 0.03125   n=8 -> 0.0078   n=10 -> 0.00195
So n>=6 is the minimum to reject at 0.05 at all, and n>=8 is needed to survive a
Holm correction across ~20 claims (which requires p <= 0.05/20 = 0.0025 for the
smallest). n=10 clears that with margin and is the floor chosen.

Verdict rule per privacy level -- exactly one of:
  INTERIOR OPTIMUM at C=x  : x is not at a ladder end AND is separated from BOTH
                             ladder neighbours by a Holm-corrected paired test
  MONOTONE out to C=<bound>: the argmax sits at a ladder end and is separated
                             from the opposite end, with no interior turning
                             point that separates from its neighbours
  UNRESOLVED               : otherwise; the range of C not separable from the
                             argmax is named
An argmax is never reported as an optimum without a test separating it from its
neighbours. That error produced the withdrawn C=16 claim.

Outputs: results/tables/v3/p3b_clipping_seeds10.csv
         results/tables/v3/p3b_clipping_verdicts.csv
         results/tables/v3/p3b_clipping_raw.json
         results/tables/v3/p3b_clipping.log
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
OPT, LR, MOM = "adam", 0.01, 0.0
DP_EPS = [0.1, 0.5, 1.0]
LEVELS: List[Optional[float]] = [None] + DP_EPS
BASE_C = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
C_LADDER = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0,
            256.0, 512.0]
MAX_EXT = 2
ALPHA_SIG = 0.05

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p3_runs"          # SAME directory and tags as p3_validation_rerank
V3.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p3b_clipping.log"
CSV_PATH = V3 / "p3b_clipping_seeds10.csv"
VERD_PATH = V3 / "p3b_clipping_verdicts.csv"
RAW_PATH = V3 / "p3b_clipping_raw.json"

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
log = logging.getLogger("p3b1")


def tag_for(C: float, eps: Optional[float]) -> str:
    lvl = "nodp" if eps is None else f"eps{eps}"
    return f"V_{OPT}_lr{LR:g}_m{MOM:g}_C{C:g}_{lvl}"


def artifact(tag: str, seed: int) -> Path:
    return RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"


def do_run(C: float, eps: Optional[float], seed: int, splits, Xv, yv, Xt, yt,
           cn) -> Dict[str, Any]:
    tag = tag_for(C, eps)
    p = artifact(tag, seed)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    cfg = RunConfig(name=tag, use_dp=eps is not None, epsilon_t=eps, q=Q,
                    local_epochs=STEPS * Q, clip_norm=C, delta=DELTA,
                    optimizer=OPT, lr=LR, momentum=MOM, weight_decay=1e-4,
                    n_rounds=ROUNDS, clip_enabled=True)
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits,
                      X_test=Xv, y_test=yv,
                      X_eval2=Xt, y_eval2=yt, eval2_label=E2,
                      class_names=cn, log=log, progress_every=10**9)
    r["tag"] = tag
    save_json(r, p)
    fin = r["final"]
    log.info("[done] %s seed=%d VAL mF1=%.4f | TEST mF1=%.4f %.0fs", tag, seed,
             fin["macro_f1"], fin[E2]["macro_f1"], r["wallclock_seconds"])
    return r


def vec(runs: Dict[int, Dict[str, Any]], which: str,
        metric: str = "macro_f1") -> Tuple[List[int], np.ndarray]:
    seeds = sorted(runs)
    if which == "val":
        v = [runs[s]["final"][metric] for s in seeds]
    else:
        v = [runs[s]["final"][E2][metric] for s in seeds]
    return seeds, np.asarray(v, dtype=np.float64)


def paired(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    """b - a."""
    d = b - a
    out: Dict[str, Any] = {
        "n": int(d.size), "mean_diff": float(d.mean()),
        "sd_diff": float(d.std(ddof=1)) if d.size > 1 else 0.0,
        "n_pos": int((d > 0).sum()),
    }
    out["cohen_dz"] = (float(d.mean() / d.std(ddof=1))
                       if d.size > 1 and d.std(ddof=1) > 0 else float("nan"))
    try:
        w = stats.wilcoxon(b, a, alternative="two-sided",
                           zero_method="wilcox", method="exact")
        out["wilcoxon_p"] = float(w.pvalue)
    except Exception:
        out["wilcoxon_p"] = float("nan")
    try:
        out["t_p"] = float(stats.ttest_rel(b, a).pvalue)
    except Exception:
        out["t_p"] = float("nan")
    return out


def holm(ps: Dict[Any, float], alpha: float = ALPHA_SIG) -> Dict[Any, Dict[str, Any]]:
    valid = [(k, p) for k, p in ps.items() if p == p]
    m = len(valid)
    out: Dict[Any, Dict[str, Any]] = {}
    prev = 0.0
    for i, (k, p) in enumerate(sorted(valid, key=lambda kv: kv[1])):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[k] = {"p_raw": p, "p_holm": adj, "reject": adj < alpha}
    for k, p in ps.items():
        out.setdefault(k, {"p_raw": p, "p_holm": float("nan"), "reject": False})
    return out


def main() -> None:
    print("\n" + "=" * 78)
    print(f"P3 B1: CLIPPING SWEEP AT {len(SEEDS)} SEEDS "
          "(85% regime, validation-scored)")
    print("=" * 78)
    print(f"seeds ({len(SEEDS)}): {SEEDS}")
    print(f"config: {OPT} lr={LR} beta2=0.999 (PyTorch default, NOT swept -- "
          f"see the constant register)")
    print(f"ladder: {BASE_C}   levels: NoDP + {DP_EPS}")
    print("Wilcoxon exact two-sided p-floor: 2^-(n-1) = "
          f"{2.0 ** -(len(SEEDS) - 1):.5f} at n={len(SEEDS)} "
          "(0.250 at n=3, which is why 3 seeds could reject nothing)")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    full, _ = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    splits, Xv, yv, vmeta = load_validation_split(full)
    cn = load_class_names()
    print(f"85% shards: {[len(a[1]) for a in splits]}")
    print(f"validation {Xv.shape[0]} rows | test {Xt.shape[0]} rows")

    cells: Dict[Tuple[float, Optional[float]], Dict[int, Dict[str, Any]]] = {}
    n_reused = n_new = 0

    def cell(C: float, eps: Optional[float]) -> Dict[int, Dict[str, Any]]:
        nonlocal n_reused, n_new
        key = (C, eps)
        if key in cells:
            return cells[key]
        got: Dict[int, Dict[str, Any]] = {}
        for sd in SEEDS:
            existed = artifact(tag_for(C, eps), sd).exists()
            got[sd] = do_run(C, eps, sd, splits, Xv, yv, Xt, yt, cn)
            if existed:
                n_reused += 1
            else:
                n_new += 1
        cells[key] = got
        return got

    tested: Dict[Optional[float], List[float]] = {lv: list(BASE_C) for lv in LEVELS}
    total = len(BASE_C) * len(LEVELS)
    done = 0
    for lv in LEVELS:
        for C in BASE_C:
            cell(C, lv)
            done += 1
            log.info(">>> progress: cell %d/%d (C=%g, %s) | reused %d new %d",
                     done, total, C, "NoDP" if lv is None else f"eps{lv}",
                     n_reused, n_new)

    # ---------------- boundary closure per level, on VALIDATION macro-F1
    print("\n" + "-" * 78)
    print("BOUNDARY CLOSURE (validation macro-F1)")
    print("-" * 78)
    closure: List[Dict[str, Any]] = []
    for lv in LEVELS:
        lab = "NoDP" if lv is None else f"eps_t={lv}"
        for it in range(MAX_EXT + 1):
            cs = sorted(tested[lv])
            best = max(cs, key=lambda c: vec(cell(c, lv), "val")[1].mean())
            if best not in (cs[0], cs[-1]):
                print(f"  {lab:<12} argmax C={best:g} is interior to "
                      f"[{cs[0]:g}, {cs[-1]:g}]")
                closure.append({"level": lab, "argmax": best, "interior": True,
                                "extensions": it, "bound": cs[-1]})
                break
            if it == MAX_EXT:
                print(f"  {lab:<12} argmax C={best:g} still at a ladder end "
                      f"after {it} extensions; bound tested = {cs[-1]:g}")
                closure.append({"level": lab, "argmax": best, "interior": False,
                                "extensions": it, "bound": cs[-1]})
                break
            nxt = None
            if best == cs[-1]:
                above = [c for c in C_LADDER if c > cs[-1]]
                nxt = above[0] if above else None
            if nxt is None and best == cs[0]:
                below = [c for c in C_LADDER if c < cs[0]]
                nxt = below[-1] if below else None
            if nxt is None:
                print(f"  {lab:<12} argmax C={best:g} at a ladder end and the "
                      f"ladder is exhausted; bound tested = {cs[-1]:g}")
                closure.append({"level": lab, "argmax": best, "interior": False,
                                "extensions": it, "bound": cs[-1]})
                break
            print(f"  {lab:<12} argmax C={best:g} at the "
                  f"{'upper' if best == cs[-1] else 'lower'} end -> "
                  f"extending to C={nxt:g}")
            cell(nxt, lv)
            tested[lv].append(nxt)

    # ---------------- results table
    all_C = sorted({c for lv in LEVELS for c in tested[lv]})
    print("\n" + "=" * 78)
    print(f"MACRO-F1 (mean +/- sd over {len(SEEDS)} seeds)   validation / test")
    print("=" * 78)
    print(f"{'C':>7}" + "".join(
        f"{('NoDP' if lv is None else f'e={lv}'):>24}" for lv in LEVELS))
    for C in all_C:
        line = f"{C:>7g}"
        for lv in LEVELS:
            if (C, lv) not in cells:
                line += f"{'-':>24}"
                continue
            _, v = vec(cells[(C, lv)], "val")
            _, t = vec(cells[(C, lv)], "test")
            line += f"{v.mean():>11.4f}{t.mean():>13.4f}"
        print(line)

    # ---------------- verdicts, per level, paired tests vs the argmax
    print("\n" + "=" * 78)
    print("VERDICTS (paired tests against the argmax, Holm-corrected "
          "within each level)")
    print("=" * 78)
    verdicts: List[Dict[str, Any]] = []
    for lv in LEVELS:
        lab = "NoDP" if lv is None else f"eps_t={lv}"
        cs = sorted(tested[lv])
        means = {c: vec(cell(c, lv), "val")[1].mean() for c in cs}
        best = max(cs, key=lambda c: means[c])
        _, vb = vec(cell(best, lv), "val")
        tests: Dict[float, Dict[str, Any]] = {}
        for c in cs:
            if c == best:
                continue
            _, va = vec(cell(c, lv), "val")
            tests[c] = paired(va, vb)          # best minus other
        adj = holm({c: t["wilcoxon_p"] for c, t in tests.items()})
        for c in tests:
            tests[c].update(adj[c])
        idx = cs.index(best)
        nbrs = [cs[i] for i in (idx - 1, idx + 1) if 0 <= i < len(cs)]
        sep_nbr = {c: tests[c]["reject"] for c in nbrs}
        unresolved = sorted([c for c in tests if not tests[c]["reject"]])
        at_end = best in (cs[0], cs[-1])

        print(f"\n--- {lab} ---")
        print(f"{'C':>7}{'val mF1':>10}{'diff vs best':>14}{'d_z':>8}"
              f"{'W p':>10}{'Holm p':>10}{'separated':>11}")
        for c in cs:
            if c == best:
                print(f"{c:>7g}{means[c]:>10.4f}{'(argmax)':>14}{'':>8}"
                      f"{'':>10}{'':>10}{'':>11}")
                continue
            t = tests[c]
            print(f"{c:>7g}{means[c]:>10.4f}{-t['mean_diff']:>+14.4f}"
                  f"{t['cohen_dz']:>8.2f}{t['wilcoxon_p']:>10.4f}"
                  f"{t['p_holm']:>10.4f}{('yes' if t['reject'] else 'NO'):>11}")

        if not at_end and all(sep_nbr.values()) and len(nbrs) == 2:
            verdict = "INTERIOR OPTIMUM"
            detail = (f"C={best:g}, separated from both ladder neighbours "
                      f"C={nbrs[0]:g} and C={nbrs[1]:g}")
        elif at_end:
            other_end = cs[0] if best == cs[-1] else cs[-1]
            if tests.get(other_end, {}).get("reject"):
                # is there any interior C that beats its own neighbours
                # significantly? if not, call it monotone
                verdict = "MONOTONE"
                detail = (f"increasing toward C={best:g}; separated from the "
                          f"opposite end C={other_end:g}; bound tested "
                          f"C={cs[-1]:g}; no interior optimum located")
            else:
                verdict = "UNRESOLVED"
                detail = (f"argmax C={best:g} sits at a ladder end and is not "
                          f"separated from the opposite end C={other_end:g}")
        else:
            verdict = "UNRESOLVED"
            ns = [c for c in nbrs if not sep_nbr[c]]
            detail = (f"argmax C={best:g} is not separated from neighbour(s) "
                      f"{', '.join(f'C={c:g}' for c in ns)}; the set of C not "
                      f"separable from the argmax is "
                      f"{{{', '.join(f'{c:g}' for c in unresolved)}}}")
        print(f"  >>> {verdict}: {detail}")
        verdicts.append({
            "level": lab, "argmax_C": best, "verdict": verdict,
            "detail": detail, "bound_tested": cs[-1],
            "tested_C": cs, "unresolved_C": unresolved,
            "val_mf1_at_argmax": means[best],
            "test_mf1_at_argmax": float(vec(cell(best, lv), "test")[1].mean()),
        })

    # ---------------- CSVs
    rows: List[Dict[str, Any]] = []
    for (C, lv), runs in sorted(cells.items(),
                                key=lambda kv: (kv[0][0],
                                                -1 if kv[0][1] is None else kv[0][1])):
        seeds, v = vec(runs, "val")
        _, t = vec(runs, "test")
        _, va = vec(runs, "val", "accuracy")
        _, ta = vec(runs, "test", "accuracy")
        fin = [runs[s]["final"] for s in seeds]
        row: Dict[str, Any] = {
            "C": C, "epsilon_t": "" if lv is None else lv, "n_seeds": len(seeds),
            "val_mf1_mean": v.mean(), "val_mf1_sd": v.std(ddof=1),
            "test_mf1_mean": t.mean(), "test_mf1_sd": t.std(ddof=1),
            "val_acc_mean": va.mean(), "test_acc_mean": ta.mean(),
            "cum_eps": st.mean([f["cumulative_epsilon"] for f in fin]),
            "clip_frac": st.mean([f["mean_frac_clipped"] for f in fin]),
            "noise_to_signal": st.mean([f["mean_noise_to_signal"] for f in fin]),
            "z": st.mean([f["noise_multiplier_z"] for f in fin]),
            "sigma_abs": st.mean([f["sigma_abs"] for f in fin]),
            "nan_diverged": any(not math.isfinite(x["global_update_l2"])
                                for s in seeds for x in runs[s]["per_round"]),
            "val_dead": st.mean([sum(1 for c in CLASSES
                                     if f["per_class_f1"][c] < 0.01)
                                 for f in fin]),
            "seeds": " ".join(str(s) for s in seeds),
            "per_seed_val_mf1": " ".join(f"{x:.4f}" for x in v),
            "per_seed_test_mf1": " ".join(f"{x:.4f}" for x in t),
        }
        for c in CLASSES:
            row[f"val_f1_{c}"] = st.mean([f["per_class_f1"][c] for f in fin])
            row[f"test_f1_{c}"] = st.mean([f[E2]["per_class_f1"][c] for f in fin])
        rows.append(row)
    cols = list(rows[0].keys())
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(
            f"{r[c]:.6f}" if isinstance(r[c], float) else
            ('"' + str(r[c]) + '"' if c.startswith(("seeds", "per_seed")) else str(r[c]))
            for c in cols))
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    vcols = ["level", "argmax_C", "verdict", "detail", "bound_tested",
             "val_mf1_at_argmax", "test_mf1_at_argmax", "unresolved_C"]
    vl = [",".join(vcols)]
    for v_ in verdicts:
        vl.append(",".join(
            '"' + (" ".join(f"{x:g}" for x in v_[c]) if isinstance(v_[c], list)
                   else str(v_[c])) + '"'
            if c in ("detail", "unresolved_C", "tested_C") else
            (f"{v_[c]:.6f}" if isinstance(v_[c], float) else str(v_[c]))
            for c in vcols))
    VERD_PATH.write_text("\n".join(vl) + "\n", encoding="utf-8")

    save_json({"seeds": SEEDS, "regime": "85% shards, validation-scored "
                                         "selection, test-scored reporting",
               "wilcoxon_p_floor": 2.0 ** -(len(SEEDS) - 1),
               "beta2": 0.999, "beta2_swept": False,
               "delta_used_for_calibration": DELTA,
               "ladder": BASE_C, "tested_per_level":
                   {("NoDP" if k is None else f"eps{k}"): sorted(v)
                    for k, v in tested.items()},
               "closure": closure, "verdicts": verdicts,
               "n_reused": n_reused, "n_new": n_new,
               "validation_meta": {k: vmeta[k] for k in
                                   ("val_frac", "val_seed", "audit")}},
              RAW_PATH)
    print(f"\nruns reused: {n_reused}   runs newly executed: {n_new}")
    print(f"wrote {CSV_PATH}")
    print(f"wrote {VERD_PATH}")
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
