"""
P3 B2, companion run: the optimizer comparison at C=1, at 10 seeds.

Why this is needed
------------------
At the declared C=8 there is NO optimizer inversion: Adam (beta2=0.999) beats
both SGD arms at all four privacy levels, Holm-separated, with paired effect
sizes from d_z=1.19 to d_z=133. That contradicts P2, which reported SGD beating
Adam at eps_t in {0.5, 1.0} -- but P2 measured at C=1 and at three seeds.

So there are two candidate accounts and they need separating:

  (a) the optimizer ranking depends on the CLIPPING NORM: an inversion exists at
      C=1 and disappears at C=8; or
  (b) the P2 inversion was a three-seed artifact and there is no inversion at
      either C.

Distinguishing them requires the C=1 comparison at ten seeds. Adam at C=1 already
has ten seeds from B1; the two SGD arms have three from the P3-A re-ranking, so
this run adds the missing seven each (56 runs). Tags and paths are identical to
the earlier scripts so the existing seeds resume.

Everything else matches B2: 85% regime, validation-scored for the test and
test-scored alongside, momentum 0.9 for SGD, beta2=0.999 for Adam (not swept).

Outputs: results/tables/v3/p3b_optimizer_C1.csv
         results/tables/v3/p3b_optimizer_C1.log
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
C1 = 1.0
LEVELS: List[Optional[float]] = [None, 0.1, 0.5, 1.0]
ARMS = [("adam", 0.01, 0.0), ("sgd", 0.5, 0.9), ("sgd", 2.0, 0.9)]
ALPHA_SIG = 0.05

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p3_runs"
LOG_PATH = V3 / "p3b_optimizer_C1.log"
CSV_PATH = V3 / "p3b_optimizer_C1.csv"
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
log = logging.getLogger("p3bC1")


def tag_for(opt: str, lr: float, mom: float, e: Optional[float]) -> str:
    lvl = "nodp" if e is None else f"eps{e}"
    return f"V_{opt}_lr{lr:g}_m{mom:g}_C{C1:g}_{lvl}"


def do_run(opt, lr, mom, e, seed, splits, Xv, yv, Xt, yt, cn):
    tag = tag_for(opt, lr, mom, e)
    p = RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    cfg = RunConfig(name=tag, use_dp=e is not None, epsilon_t=e, q=Q,
                    local_epochs=STEPS * Q, clip_norm=C1, delta=DELTA,
                    optimizer=opt, lr=lr, momentum=mom, weight_decay=1e-4,
                    n_rounds=ROUNDS, clip_enabled=True)
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits, X_test=Xv,
                      y_test=yv, X_eval2=Xt, y_eval2=yt, eval2_label=E2,
                      class_names=cn, log=log, progress_every=10**9)
    r["tag"] = tag
    save_json(r, p)
    log.info("[done] %s seed=%d VAL mF1=%.4f | TEST mF1=%.4f %.0fs", tag, seed,
             r["final"]["macro_f1"], r["final"][E2]["macro_f1"],
             r["wallclock_seconds"])
    return r


def vec(runs, which="val"):
    s = sorted(runs)
    if which == "val":
        return np.asarray([runs[k]["final"]["macro_f1"] for k in s], dtype=float)
    return np.asarray([runs[k]["final"][E2]["macro_f1"] for k in s], dtype=float)


def paired(a, b) -> Dict[str, Any]:
    d = b - a
    o = {"n": int(d.size), "mean_diff": float(d.mean()),
         "n_pos": int((d > 0).sum()),
         "cohen_dz": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0
         else float("nan")}
    try:
        o["wilcoxon_p"] = float(stats.wilcoxon(
            b, a, alternative="two-sided", zero_method="wilcox",
            method="exact").pvalue)
    except Exception:
        o["wilcoxon_p"] = float("nan")
    return o


def holm(ps):
    valid = [(k, p) for k, p in ps.items() if p == p]
    m = len(valid)
    out = {}
    prev = 0.0
    for i, (k, p) in enumerate(sorted(valid, key=lambda kv: kv[1])):
        a = min(1.0, max(prev, (m - i) * p)); prev = a
        out[k] = {"p_holm": a, "reject": a < ALPHA_SIG}
    for k, p in ps.items():
        out.setdefault(k, {"p_holm": float("nan"), "reject": False})
    return out


def main() -> None:
    print("\n" + "=" * 78)
    print(f"P3 B2 companion: OPTIMIZER COMPARISON AT C={C1:g}, "
          f"{len(SEEDS)} SEEDS")
    print("=" * 78)
    print("Separates two accounts of the P2 'optimizer inversion': a genuine")
    print("dependence on the clipping norm, versus a three-seed artifact.")
    print("At the declared C=8 there is no inversion (Adam wins all 4 levels).")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    full, _ = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    splits, Xv, yv, _ = load_validation_split(full)
    cn = load_class_names()

    cells: Dict[Tuple[str, float, Optional[float]], Dict[int, Any]] = {}
    n_new = n_reuse = 0
    for e in LEVELS:
        for opt, lr, mom in ARMS:
            got = {}
            for sd in SEEDS:
                tg = tag_for(opt, lr, mom, e)
                ex = (RUNS / f"{tg.replace('.', 'p')}_seed{sd}.json").exists()
                got[sd] = do_run(opt, lr, mom, e, sd, splits, Xv, yv, Xt, yt, cn)
                n_reuse += 1 if ex else 0
                n_new += 0 if ex else 1
            cells[(opt, lr, e)] = got
            log.info(">>> %s lr=%g C=%g %s  reuse %d new %d", opt, lr, C1,
                     "NoDP" if e is None else f"eps{e}", n_reuse, n_new)

    print("\n" + "=" * 78)
    print(f"MACRO-F1 at C={C1:g} ({len(SEEDS)} seeds)   validation / test")
    print("=" * 78)
    print(f"{'arm':<24}" + "".join(
        f"{('NoDP' if e is None else f'eps={e}'):>24}" for e in LEVELS))
    for opt, lr, mom in ARMS:
        nm = f"{opt} lr={lr:g}" + (f" m={mom:g}" if opt == "sgd" else "")
        line = f"{nm:<24}"
        for e in LEVELS:
            r = cells[(opt, lr, e)]
            line += f"{vec(r,'val').mean():>11.4f}{vec(r,'test').mean():>13.4f}"
        print(line)

    print("\n" + "=" * 78)
    print(f"PAIRED TESTS AT C={C1:g}: Adam(beta2=0.999) minus SGD arm, "
          "validation-scored")
    print("Holm within level")
    print("=" * 78)
    rows: List[Dict[str, Any]] = []
    inversion: Dict[str, str] = {}
    for e in LEVELS:
        lab = "NoDP" if e is None else f"eps_t={e}"
        a = vec(cells[("adam", 0.01, e)])
        tests = {f"sgd_lr{lr:g}": paired(vec(cells[(opt, lr, e)]), a)
                 for opt, lr, mom in ARMS[1:]}
        adj = holm({k: v["wilcoxon_p"] for k, v in tests.items()})
        print(f"\n--- {lab} ---")
        print(f"{'comparison':<26}{'mean diff':>11}{'d_z':>9}{'signs':>8}"
              f"{'W p':>9}{'Holm p':>9}{'separated':>11}")
        for k, t in tests.items():
            t.update(adj[k])
            print(f"{'adam - ' + k:<26}{t['mean_diff']:>+11.4f}"
                  f"{t['cohen_dz']:>9.2f}{str(t['n_pos'])+'/'+str(t['n']):>8}"
                  f"{t['wilcoxon_p']:>9.4f}{t['p_holm']:>9.4f}"
                  f"{('yes' if t['reject'] else 'NO'):>11}")
            rows.append({"level": lab, "C": C1, "comparison": f"adam - {k}", **t})
        t05 = tests["sgd_lr0.5"]
        if t05["reject"] and t05["mean_diff"] < 0:
            inversion[lab] = "SGD wins (separated)"
        elif t05["reject"] and t05["mean_diff"] > 0:
            inversion[lab] = "Adam wins (separated)"
        else:
            inversion[lab] = "tie"
        print(f"  >>> {lab}: vs SGD lr=0.5 -> {inversion[lab]}")

    print("\n" + "=" * 78)
    print("VERDICT ON THE 'OPTIMIZER INVERSION'")
    print("=" * 78)
    for lab, v in inversion.items():
        print(f"  C={C1:g}  {lab:<12} {v}")
    sgd_wins = [k for k, v in inversion.items() if v.startswith("SGD")]
    if sgd_wins:
        print(f"\n  >>> An inversion DOES exist at C={C1:g}: SGD lr=0.5 "
              f"separably beats Adam at {sgd_wins}.")
        print("      Combined with Adam winning at all four levels at C=8, the "
              "supported claim is that the")
        print("      OPTIMIZER RANKING DEPENDS ON THE CLIPPING NORM -- not that "
              "it inverts with privacy alone.")
    else:
        print(f"\n  >>> NO inversion at C={C1:g} either: SGD lr=0.5 never "
              f"separably beats Adam.")
        print("      The P2 inversion was a three-seed artifact and the claim "
              "is withdrawn entirely.")

    cols = ["level", "C", "comparison", "n", "mean_diff", "cohen_dz", "n_pos",
            "wilcoxon_p", "p_holm", "reject"]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(f"{r[c]:.6g}" if isinstance(r[c], float)
                              else str(r[c]) for c in cols))
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nruns reused {n_reuse}  newly executed {n_new}")
    print(f"wrote {CSV_PATH}")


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
