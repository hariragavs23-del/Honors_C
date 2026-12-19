"""
Print every number the paper's PROSE quotes, read from the result artifacts.

Figures and tables are generated (see docs/decisions/d8-generated-assets.md), but
sentences are not: "raising C from 1 to 64 gains 0.057 macro-F1" is typed. Those
sentences were written against a ten-seed analysis and every one of them moves
when the seed set changes. Reading them off the screen and hoping is how a paper
ends up asserting a number its own table contradicts.

So this script dumps, in the order the sentences appear in the paper, exactly the
quantities those sentences quote. Each block names the section it belongs to. Run
it after the analysis chain and reconcile the paper against its output.

It computes nothing that the analysis scripts did not already compute; it only
locates and formats.

Usage: python experiments/p4_prose_numbers.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
V3 = _ROOT / "results" / "tables" / "v3"


def load(name: str) -> List[Dict[str, str]]:
    p = V3 / name
    if not p.exists():
        print(f"  !! missing {name}")
        return []
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def fl(r: Dict[str, str], k: str) -> float:
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def epsk(r: Dict[str, str]) -> Optional[float]:
    v = (r.get("epsilon_t") or "").strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def head(t: str) -> None:
    print("\n" + "=" * 74)
    print(t)
    print("=" * 74)


def main() -> None:
    SWEEP = load("p3b_clipping_seeds10.csv")
    SIGN = load("p3b_signflip.csv")
    AUDIT = load("p3b_claims_audit.csv")
    OPTC1 = load("p3b_optimizer_C1.csv")

    ns = sorted({int(fl(r, "n_seeds")) for r in SWEEP if r.get("n_seeds")})
    head(f"SEED COUNT  (paper macro \\nsd / \\nsdw)")
    print(f"  n_seeds in the sweep CSV: {ns}")
    print(f"  Wilcoxon exact two-sided floor at n={ns[0] if ns else 0}: "
          f"{2.0 ** (-((ns[0] if ns else 1) - 1)):.6f}")

    # ---------------------------------------------------------------- 5.1
    head("Section 5.1  sweep: arg max and the non-separable sets")
    for eps in (None, 0.1, 0.5, 1.0):
        rows = sorted([r for r in SWEEP if epsk(r) == eps],
                      key=lambda r: fl(r, "C"))
        if not rows:
            continue
        best = max(rows, key=lambda r: fl(r, "test_mf1_mean"))
        lab = "NoDP" if eps is None else f"eps_t={eps}"
        print(f"  {lab:<12} argmax C={fl(best,'C'):g}  "
              f"test mF1={fl(best,'test_mf1_mean'):.4f}")
        print("               ladder: " + "  ".join(
            f"{fl(r,'C'):g}:{fl(r,'test_mf1_mean'):.4f}" for r in rows))

    head("Section 5.1  C=1 versus the best C  (paper quotes Holm p and mean diff)")
    for r in AUDIT:
        if r.get("claim", "").startswith("C1to_best"):
            print(f"  {r['claim']:<22} diff={fl(r,'mean_diff'):+.4f}  "
                  f"d_z={fl(r,'cohen_dz'):+.2f}  "
                  f"signs={r.get('n_pos')}/{r.get('n_seeds')}  "
                  f"W p={fl(r,'wilcoxon_p'):.4f}  "
                  f"Holm={r.get('p_holm') or '(not in family)'}  "
                  f"verdict={r.get('verdict')}")

    # ---------------------------------------------------------------- 5.2
    head("Section 5.2 + abstract  the sign reversal (paper quotes every row)")
    for r in SIGN:
        if r.get("family") != "sign_reversal":
            continue
        print(f"  {r['level']:<10} {r['comparison']:<18} "
              f"diff={fl(r,'mean_diff'):+.4f}  d_z={fl(r,'cohen_dz'):+.2f}  "
              f"signs={r['n_pos']}/{r['n']}  Holm={fl(r,'p_holm'):.4f}  "
              f"sep={r['separable']}")
    priv = [r for r in SIGN if r.get("family") == "sign_reversal"
            and r["level"] != "NoDP"]
    if priv:
        d64 = [fl(r, "mean_diff") for r in priv
               if r["comparison"] == "C=64 vs C=8"]
        d128 = [fl(r, "mean_diff") for r in priv
                if r["comparison"] == "C=128 vs C=8"]
        dz = [abs(fl(r, "cohen_dz")) for r in priv]
        print(f"\n  PROSE: 8->64 under privacy loses "
              f"{-max(d64):.3f} to {-min(d64):.3f}")
        print(f"  PROSE: 8->128 under privacy loses "
              f"{-max(d128):.3f} to {-min(d128):.3f}")
        print(f"  PROSE: |d_z| from {min(dz):.2f} to {max(dz):.2f}")
        print(f"  PROSE: abstract range 0.048--0.094 -> "
              f"{-max(d64 + d128):.3f}--{-min(d64 + d128):.3f}")
        nsep = sum(1 for r in priv if r["separable"] == "True")
        print(f"  PROSE: {nsep} of {len(priv)} private comparisons separable")

    # ---------------------------------------------------------------- 5.3
    head("Section 5.3  optimizer at C=8 and at C=1")
    for r in AUDIT:
        d = r.get("description", "")
        if "Adam beats SGD" in d or "Adam-minus-SGD" in d:
            print(f"  {d[:74]:<74}")
            print(f"      diff={fl(r,'mean_diff'):+.4f} d_z={fl(r,'cohen_dz'):+.2f}"
                  f" signs={r.get('n_pos')}/{r.get('n_seeds')}"
                  f" Holm={r.get('p_holm') or '-'} verdict={r.get('verdict')}")
    print("\n  C=1 paired tests (p3b_optimizer_C1.csv):")
    for r in OPTC1:
        print(f"    {r['level']:<10} {r['comparison']:<20} "
              f"diff={fl(r,'mean_diff'):+.4f} d_z={fl(r,'cohen_dz'):+.2f} "
              f"signs={r['n_pos']}/{r['n']} Holm={fl(r,'p_holm'):.4f} "
              f"reject={r['reject']}")

    # ---------------------------------------------------------------- 5.4
    head("Section 5.4  SGD lr=2.0: the two distinct failures")
    for r in AUDIT:
        if "SGD" in r.get("description", "") and "collapse" in \
                r.get("description", "").lower():
            print(f"  {r['description'][:78]}")
            print(f"      mean_a={fl(r,'mean_a'):.4f} -> mean_b={fl(r,'mean_b'):.4f}"
                  f"  signs={r.get('n_pos')}/{r.get('n_seeds')}"
                  f"  Holm={r.get('p_holm') or '-'}")

    # ---------------------------------------------------------------- 5.6
    head("Section 5.6  MITM per-class F1 versus C at eps_t=0.1")
    rows = sorted([r for r in SWEEP if epsk(r) == 0.1], key=lambda r: fl(r, "C"))
    for r in rows:
        print(f"  C={fl(r,'C'):>6g}  MITM test F1={fl(r,'test_f1_MITM'):.4f}")
    for eps in (None, 0.5, 1.0):
        rs = [r for r in SWEEP if epsk(r) == eps]
        if rs:
            v = [fl(r, "test_f1_MITM") for r in rs]
            lab = "NoDP" if eps is None else f"eps_t={eps}"
            print(f"  {lab:<10} MITM across the whole ladder: "
                  f"{min(v):.4f}--{max(v):.4f}")

    # ---------------------------------------------------------------- counts
    head("Counts (paper macros \\nruns \\ndpruns \\epssearch \\epsonerun)")
    for nm in ("p4_run_census.json", "p3_search_privacy_cost.json"):
        p = V3 / nm
        if not p.exists():
            print(f"  !! missing {nm} -- run its script")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if "n_runs_touching_training_data" in d:
            print(f"  runs touching training data : "
                  f"{d['n_runs_touching_training_data']}")
            print(f"  differentially private runs : {d['n_dp_runs']}")
            print(f"  distinct configurations     : {d['n_configurations']}")
            print(f"  wallclock hours             : {d['wallclock_hours']}")
        if "search_eps_at_K_actual" in d:
            print(f"  K used for composition      : {d['K_actual']}")
            for k, v in sorted(d["one_run_eps"].items()):
                print(f"  eps_t={k}: one run {v:.2f}   "
                      f"search {d['search_eps_at_K_actual'][k]:.2f}")

    head("Asserted-claim family (paper macro \\nfam, Table 5)")
    surv = [r for r in AUDIT if r.get("verdict") == "SURVIVES"]
    print(f"  SURVIVES rows: {len(surv)}")
    for r in surv:
        print(f"    Holm={fl(r,'p_holm'):.4f}  {r['description'][:64]}")


if __name__ == "__main__":
    main()
