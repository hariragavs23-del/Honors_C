"""
P3 item C: test the self-reinforcing clipping mechanism directly.

The claim under test
--------------------
Section 5.2 of the draft asserts a self-reinforcing failure mode: examples the
model has not yet fitted have large gradients; clipping at a small C divides
those gradients by up to 4000x; so they are never fitted, stay large, and stay
clipped. Section 5.5 then attributes the rare-class result to this mechanism.

The evidence offered was aggregate: under C=1 the median per-example norm falls
from 1.56 to 0.077 while the mean rises from 5.0 to 7.2, and unclipped no such
split occurs. That is consistent with the mechanism but does not establish it.
The identical marginal pattern could arise with clipping membership churning
freely, i.e. with no individual example persistently clipped.

Measurement
-----------
A fixed, identified probe set of training examples (stratified by class, so the
rare classes are represented) has its EXACT unclipped per-example gradient norms
measured at the global model at the end of rounds {5, 10, 25, 50}. Measuring at
the global model at round boundaries makes the values comparable across rounds
and across configurations; it is a well-defined operational definition of "this
example's gradient is large at this point in training", which is the quantity the
mechanism claim is about.

  C1  Persistence. Of the probe examples above C at round 5, what fraction are
      above C at rounds 10, 25 and 50 -- compared against the BASE RATE of being
      above C at those rounds. If persistence is at the base rate, membership is
      churning and the mechanism claim fails. Reported as a lift (persistence /
      base rate) with an exact Fisher test.
  C2  Class composition of the persistently-above-C set versus the probe set,
      with an enrichment factor per class and MITM called out.
  C3  Control on the unclipped trajectory, using top-decile norm RANK rather
      than an absolute threshold, to separate "clipping causes persistence" from
      "some examples are intrinsically hard". If persistence is just as high
      unclipped, the persistence is a property of the data, not of clipping.

Two trajectories are run, 3 seeds each: C=1 (the setting the mechanism claim is
about) and unclipped. Configuration is otherwise the canonical one.

Outputs: results/tables/v3/p3_clipping_persistence.csv
         results/tables/v3/p3_persistence_raw.json
"""

from __future__ import annotations

import json
import logging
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
    run_federated, save_json,
)

SEEDS = [42, 123, 456]
PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
Q, DELTA = 0.05, 1e-5
STEPS, ROUNDS = 20, 50
OPT, LR = "adam", 0.01
PROBE_ROUNDS = [5, 10, 25, 50]
PROBE_PER_CLASS = 800          # stratified; MITM has 970 in the pool
PROBE_SEED = 20260902
BIG_C = 1e9

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p3_runs"
V3.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p3_persistence.log"
CSV_PATH = V3 / "p3_clipping_persistence.csv"
RAW_PATH = V3 / "p3_persistence_raw.json"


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
log = logging.getLogger("p3c")


def build_probe(X: np.ndarray, y: np.ndarray, cn: List[str]
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified probe set; returns (Xp, yp, pool_indices)."""
    rng = np.random.default_rng(PROBE_SEED)
    idx: List[int] = []
    for c in range(len(cn)):
        ci = np.where(y == c)[0]
        rng.shuffle(ci)
        idx.extend(ci[:min(PROBE_PER_CLASS, len(ci))].tolist())
    idx = np.array(sorted(idx), dtype=np.int64)
    return X[idx], y[idx], idx


def do_run(tag: str, seed: int, *, C: float, Xp, yp, splits, Xt, yt, cn
           ) -> Dict[str, Any]:
    p = RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"
    if p.exists():
        log.info("[resume] %s", p.name)
        return json.loads(p.read_text(encoding="utf-8"))
    cfg = RunConfig(name=tag, use_dp=False, epsilon_t=None, q=Q,
                    local_epochs=STEPS * Q, clip_norm=C, delta=DELTA,
                    optimizer=OPT, lr=LR, momentum=0.0, weight_decay=1e-4,
                    n_rounds=ROUNDS, clip_enabled=True)
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits, X_test=Xt,
                      y_test=yt, class_names=cn, log=log, progress_every=50,
                      probe_X=Xp, probe_y=yp, probe_rounds=PROBE_ROUNDS)
    r["tag"] = tag
    save_json(r, p)
    log.info("[done] %s seed=%d acc=%.4f mF1=%.4f %.0fs", tag, seed,
             r["final"]["accuracy"], r["final"]["macro_f1"],
             r["wallclock_seconds"])
    return r


def main() -> None:
    print("\n" + "=" * 78)
    print("P3 C: PER-EXAMPLE CLIPPING PERSISTENCE")
    print("=" * 78)
    cn = load_class_names()
    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, _ = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    Xp, yp, pidx = build_probe(X, y, cn)
    pc = {cn[int(k)]: int(v) for k, v in zip(*np.unique(yp, return_counts=True))}
    print(f"probe set: {Xp.shape[0]} examples, stratified: {pc}")
    print(f"probe rounds: {PROBE_ROUNDS}  config: {OPT} lr={LR}, "
          f"{STEPS}x{ROUNDS}, seeds={SEEDS}")

    arms = [("P_C1", 1.0, "clipped at C=1"),
            ("P_unclip", BIG_C, "unclipped")]
    data: Dict[str, Dict[int, Dict[int, np.ndarray]]] = {}
    for tag, C, _d in arms:
        data[tag] = {}
        for sd in SEEDS:
            r = do_run(tag, sd, C=C, Xp=Xp, yp=yp, splits=splits, Xt=Xt, yt=yt,
                       cn=cn)
            pn = r["probe_norms"]
            data[tag][sd] = {int(k): np.asarray(v, dtype=np.float64)
                             for k, v in pn.items()}

    rows: List[Dict[str, Any]] = []

    # ---------------- C1: persistence of "above C" membership, clipped arm
    print("\n" + "=" * 78)
    print("C1: PERSISTENCE OF THE CLIPPED SET (arm: C=1)")
    print("=" * 78)
    print("Of probe examples above C at round 5, the fraction still above C")
    print("later, against the base rate at that round. lift = P(late|early)/base.")
    print(f"\n{'round':>7}{'base rate':>11}{'P(above|above@5)':>18}{'lift':>8}"
          f"{'Fisher p':>11}{'n@5':>7}")
    c1: Dict[int, Dict[str, float]] = {}
    for r_late in [r for r in PROBE_ROUNDS if r > 5]:
        persist, base, fis = [], [], []
        for sd in SEEDS:
            n5 = data["P_C1"][sd][5]
            nl = data["P_C1"][sd][r_late]
            e5 = n5 > 1.0
            el = nl > 1.0
            if e5.sum() == 0:
                continue
            persist.append(float(el[e5].mean()))
            base.append(float(el.mean()))
            tbl = [[int((e5 & el).sum()), int((e5 & ~el).sum())],
                   [int((~e5 & el).sum()), int((~e5 & ~el).sum())]]
            fis.append(float(stats.fisher_exact(tbl, alternative="greater")[1]))
        pm, bm = st.mean(persist), st.mean(base)
        lift = pm / bm if bm > 0 else float("nan")
        pmed = st.median(fis)
        n5m = st.mean([int((data["P_C1"][sd][5] > 1.0).sum()) for sd in SEEDS])
        print(f"{r_late:>7}{bm:>11.4f}{pm:>18.4f}{lift:>8.2f}{pmed:>11.3g}"
              f"{n5m:>7.0f}")
        c1[r_late] = {"base": bm, "persist": pm, "lift": lift,
                      "fisher_p_median": pmed}
        rows.append({"arm": "P_C1", "analysis": "persistence",
                     "round_early": 5, "round_late": r_late,
                     "base_rate": bm, "conditional": pm, "lift": lift,
                     "fisher_p_median": pmed, "n_early": n5m,
                     "class": "", "enrichment": ""})

    # ---------------- C3: control on the unclipped arm, top-decile rank
    print("\n" + "=" * 78)
    print("C3: CONTROL -- top-decile norm RANK persistence, unclipped arm")
    print("=" * 78)
    print("Same question with 'above C' replaced by 'in the top norm decile',")
    print("so a base rate of 0.10 by construction. If persistence is as high")
    print("here, it is a property of the examples, not an effect of clipping.")
    print(f"\n{'arm':<10}{'round':>7}{'base':>8}{'P(top|top@5)':>15}{'lift':>8}"
          f"{'Fisher p':>11}")
    c3: Dict[str, Dict[int, Dict[str, float]]] = {}
    for tag, _C, desc in arms:
        c3[tag] = {}
        for r_late in [r for r in PROBE_ROUNDS if r > 5]:
            persist, fis = [], []
            for sd in SEEDS:
                n5 = data[tag][sd][5]
                nl = data[tag][sd][r_late]
                t5 = n5 >= np.quantile(n5, 0.9)
                tl = nl >= np.quantile(nl, 0.9)
                persist.append(float(tl[t5].mean()))
                tbl = [[int((t5 & tl).sum()), int((t5 & ~tl).sum())],
                       [int((~t5 & tl).sum()), int((~t5 & ~tl).sum())]]
                fis.append(float(stats.fisher_exact(tbl, alternative="greater")[1]))
            pm = st.mean(persist)
            print(f"{tag:<10}{r_late:>7}{0.10:>8.2f}{pm:>15.4f}{pm/0.10:>8.2f}"
                  f"{st.median(fis):>11.3g}")
            c3[tag][r_late] = {"conditional": pm, "lift": pm / 0.10,
                               "fisher_p_median": st.median(fis)}
            rows.append({"arm": tag, "analysis": "top_decile_persistence",
                         "round_early": 5, "round_late": r_late,
                         "base_rate": 0.10, "conditional": pm,
                         "lift": pm / 0.10,
                         "fisher_p_median": st.median(fis), "n_early": "",
                         "class": "", "enrichment": ""})

    # ---------------- C2: class composition of the persistently-clipped set
    print("\n" + "=" * 78)
    print("C2: CLASS COMPOSITION OF THE PERSISTENTLY-ABOVE-C SET (arm: C=1)")
    print("=" * 78)
    print("persistent = above C=1 at EVERY probe round (5, 10, 25, 50).")
    probe_share = {c: float((yp == i).mean()) for i, c in enumerate(cn)}
    comp: Dict[str, Dict[str, float]] = {}
    shares: Dict[str, List[float]] = {c: [] for c in cn}
    sizes = []
    for sd in SEEDS:
        mask = np.ones(len(yp), dtype=bool)
        for r in PROBE_ROUNDS:
            mask &= data["P_C1"][sd][r] > 1.0
        sizes.append(int(mask.sum()))
        for i, c in enumerate(cn):
            shares[c].append(float((yp[mask] == i).mean()) if mask.sum() else 0.0)
    print(f"\npersistent set size: {st.mean(sizes):.0f} of {len(yp)} probe "
          f"examples ({100*st.mean(sizes)/len(yp):.1f}%)")
    print(f"\n{'class':<16}{'probe share':>13}{'persistent share':>18}"
          f"{'enrichment':>12}")
    for c in cn:
        ps = st.mean(shares[c])
        en = ps / probe_share[c] if probe_share[c] > 0 else float("nan")
        print(f"{c:<16}{probe_share[c]:>13.4f}{ps:>18.4f}{en:>12.2f}")
        comp[c] = {"probe_share": probe_share[c], "persistent_share": ps,
                   "enrichment": en}
        rows.append({"arm": "P_C1", "analysis": "class_composition",
                     "round_early": "", "round_late": "",
                     "base_rate": probe_share[c], "conditional": ps,
                     "lift": en, "fisher_p_median": "",
                     "n_early": st.mean(sizes), "class": c, "enrichment": en})

    # ---------------- C4 verdict
    print("\n" + "=" * 78)
    print("C4 VERDICT")
    print("=" * 78)
    lifts = [c1[r]["lift"] for r in c1]
    min_lift = min(lifts) if lifts else float("nan")
    ctrl_lifts = [c3["P_unclip"][r]["lift"] for r in c3["P_unclip"]]
    clip_lifts = [c3["P_C1"][r]["lift"] for r in c3["P_C1"]]
    mitm_en = comp.get("MITM", {}).get("enrichment", float("nan"))
    print(f"minimum persistence lift over base rate (clipped arm): {min_lift:.2f}")
    print(f"top-decile lift, clipped arm  : {st.mean(clip_lifts):.2f}")
    print(f"top-decile lift, unclipped arm: {st.mean(ctrl_lifts):.2f}")
    print(f"MITM enrichment in the persistent set: {mitm_en:.2f}x")

    persistence_elevated = min_lift > 1.5
    rare_enriched = mitm_en > 1.5
    clipping_specific = st.mean(clip_lifts) > st.mean(ctrl_lifts) * 1.2

    print("")
    if persistence_elevated and rare_enriched:
        print(">>> MECHANISM SUPPORTED: membership in the clipped set is "
              "persistent well above base rate AND enriched in the rare class.")
        print("    Section 5.2 may state the mechanism as measured.")
    elif persistence_elevated and not rare_enriched:
        print(">>> PARTIALLY SUPPORTED: the clipped set is persistent, but it "
              "is NOT enriched in the rare classes.")
        print("    Section 5.2 keeps the persistence claim; Section 5.5's "
              "attribution of the rare-class effect to this mechanism must be "
              "withdrawn.")
    elif rare_enriched and not persistence_elevated:
        print(">>> PARTIALLY SUPPORTED: rare classes are over-represented among "
              "clipped examples, but membership churns, so the "
              "'never fitted, stays clipped' story is not established.")
        print("    Restate Section 5.2 as an observed distributional effect.")
    else:
        print(">>> MECHANISM NOT SUPPORTED. Withdraw the causal claim in "
              "Section 5.2 and restate it as an observed distributional effect "
              "with the mechanism offered as a hypothesis; rewrite Section "
              "5.5's attribution.")
    if not clipping_specific:
        print("")
        print("    NOTE: top-decile persistence is comparable on the unclipped "
              "trajectory, so persistence is substantially a property of the "
              "examples rather than an effect created by clipping. Any causal "
              "wording ('clipping causes them to stay large') must be softened "
              "to 'clipping prevents the already-hard examples from being "
              "fitted'.")

    cols = ["arm", "analysis", "round_early", "round_late", "base_rate",
            "conditional", "lift", "fisher_p_median", "n_early", "class",
            "enrichment"]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(
            f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c])
            for c in cols))
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"seeds": SEEDS, "probe_rounds": PROBE_ROUNDS,
               "probe_per_class": PROBE_PER_CLASS, "probe_seed": PROBE_SEED,
               "probe_class_counts": pc, "probe_pool_indices": pidx.tolist(),
               "persistence": {str(k): v for k, v in c1.items()},
               "top_decile_control": {k: {str(a): b for a, b in v.items()}
                                      for k, v in c3.items()},
               "class_composition": comp,
               "verdict": {"persistence_elevated": bool(persistence_elevated),
                           "rare_enriched": bool(rare_enriched),
                           "clipping_specific": bool(clipping_specific),
                           "min_lift": min_lift, "mitm_enrichment": mitm_en}},
              RAW_PATH)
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
