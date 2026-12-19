"""
P3: the sign-reversal table -- the comparison that survives at 10 seeds.

This is the paper's central quantitative claim after B1, so it gets its own
artifact rather than being read off a larger sweep table. For each privacy level
it reports the paired effect of moving from the declared C=8 to a large norm
(64 and 128), plus the non-private effect of moving from C=1 and from C=8 to
C=64. Holm correction is applied across the whole family of comparisons in the
table, which is the family a reader sees.

Scoring is the test set, because these are reported magnitudes rather than
selection decisions (the 85% regime's validation scoring is used for selection;
see the two-regime discussion).

Outputs: results/tables/v3/p3b_signflip.csv
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
from scipy import stats

V3 = _ROOT / "results" / "tables" / "v3"
CSV = V3 / "p3b_signflip.csv"
ALPHA = 0.05


def load() -> Dict[Tuple[float, Optional[float]], Dict[int, Dict[str, Any]]]:
    R: Dict[Tuple[float, Optional[float]], Dict[int, Dict[str, Any]]] = {}
    for p in glob.glob(str(V3 / "p3_runs" / "V_adam_lr0p01_m0_C*.json")):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        c = d["config"]
        R.setdefault((float(c["clip_norm"]), c["epsilon_t"]), {})[d["seed"]] = d
    return R


def mf1(R, C: float, e: Optional[float], cls: Optional[str] = None
        ) -> np.ndarray:
    runs = R[(float(C), e)]
    s = sorted(runs)
    out = []
    for k in s:
        f = runs[k]["final"]["test_eval"]
        out.append(f["per_class_f1"][cls] if cls else f["macro_f1"])
    return np.asarray(out, dtype=float)


def paired(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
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


def holm(ps: Dict[int, float]) -> Dict[int, float]:
    valid = [(k, p) for k, p in ps.items() if p == p]
    m = len(valid)
    out: Dict[int, float] = {}
    prev = 0.0
    for i, (k, p) in enumerate(sorted(valid, key=lambda kv: kv[1])):
        a = min(1.0, max(prev, (m - i) * p))
        prev = a
        out[k] = a
    return out


def main() -> None:
    R = load()
    LV = [(None, "NoDP"), (0.1, "eps_t=0.1"), (0.5, "eps_t=0.5"),
          (1.0, "eps_t=1.0")]
    rows: List[Dict[str, Any]] = []

    # The correction family is the set of comparisons that together test ONE
    # question: "what does raising C do?". Keeping the family coherent matters:
    # an earlier version of this script pooled these with the C=1 and MITM
    # comparisons, which changed their adjusted p-values purely by changing the
    # family size. The C=1 and MITM claims belong to the paper-wide family in
    # p3b_claims_audit.py and are reported there, not corrected here.
    #
    # Non-private: raising C helps.
    for frm, to in ((1.0, 64.0), (8.0, 64.0), (8.0, 128.0)):
        r = paired(mf1(R, frm, None), mf1(R, to, None))
        rows.append({"level": "NoDP", "comparison": f"C={to:g} vs C={frm:g}",
                     "direction_expected": "larger C helps", **r})
    # Private: the same raise harms.
    for e, lab in LV[1:]:
        for to in (64.0, 128.0):
            r = paired(mf1(R, 8.0, e), mf1(R, to, e))
            rows.append({"level": lab, "comparison": f"C={to:g} vs C=8",
                         "direction_expected": "larger C harms", **r})

    adj = holm({i: r["wilcoxon_p"] for i, r in enumerate(rows)})
    for i, r in enumerate(rows):
        r["p_holm"] = adj.get(i, float("nan"))
        r["separable"] = bool(r["p_holm"] < ALPHA)
        r["family"] = "sign_reversal"

    print("=" * 92)
    print("SIGN REVERSAL OF THE CLIPPING-NORM EFFECT ACROSS THE PRIVACY "
          "BOUNDARY")
    print("test-scored macro-F1, 10 seeds, paired, Holm over the "
          f"{len(rows)} comparisons in this table")
    print("=" * 92)
    print(f"{'level':<11}{'comparison':<22}{'mean diff':>11}{'d_z':>8}"
          f"{'signs':>8}{'W p':>9}{'Holm p':>9}{'separable':>11}")
    for r in rows:
        print(f"{r['level']:<11}{r['comparison']:<22}{r['mean_diff']:>+11.4f}"
              f"{r['cohen_dz']:>8.2f}{str(r['n_pos'])+'/'+str(r['n']):>8}"
              f"{r['wilcoxon_p']:>9.4f}{r['p_holm']:>9.4f}"
              f"{('yes' if r['separable'] else 'NO'):>11}")

    n_sep = sum(1 for r in rows if r["separable"])
    print(f"\n{n_sep} of {len(rows)} comparisons separable after Holm "
          f"correction within the sign-reversal family.")
    big = [r for r in rows if r["level"] != "NoDP"]
    print(f"large-C-under-privacy comparisons separable: "
          f"{sum(1 for r in big if r['separable'])} of {len(big)}; "
          f"seeds favouring the larger norm: "
          f"{sum(r['n_pos'] for r in big)} of {sum(r['n'] for r in big)}")

    # Reported WITHOUT correction here, because they belong to the paper-wide
    # family; shown so the sign-reversal table can be read against them.
    print("\n--- context, uncorrected here (corrected in the paper-wide "
          "family, p3b_claims_audit.csv) ---")
    print(f"{'level':<11}{'comparison':<22}{'mean diff':>11}{'d_z':>8}"
          f"{'signs':>8}{'raw W p':>9}")
    ctx: List[Dict[str, Any]] = []
    for e, lab in LV:
        tgt = 64.0 if e is None else 8.0
        r = paired(mf1(R, 1.0, e), mf1(R, tgt, e))
        ctx.append({"level": lab, "comparison": f"C={tgt:g} vs C=1",
                    "direction_expected": "tuning helps", "family": "paper_wide",
                    "p_holm": float("nan"), "separable": "", **r})
    for e, lab in LV:
        tgt = 64.0 if e is None else 16.0
        r = paired(mf1(R, 1.0, e, "MITM"), mf1(R, tgt, e, "MITM"))
        ctx.append({"level": lab, "comparison": f"MITM: C={tgt:g} vs C=1",
                    "direction_expected": "tuning helps MITM",
                    "family": "paper_wide", "p_holm": float("nan"),
                    "separable": "", **r})
    for r in ctx:
        print(f"{r['level']:<11}{r['comparison']:<22}{r['mean_diff']:>+11.4f}"
              f"{r['cohen_dz']:>8.2f}{str(r['n_pos'])+'/'+str(r['n']):>8}"
              f"{r['wilcoxon_p']:>9.4f}")
    rows = rows + ctx

    cols = ["family", "level", "comparison", "direction_expected", "n",
            "mean_diff", "cohen_dz", "n_pos", "wilcoxon_p", "p_holm",
            "separable"]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(
            f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c])
            for c in cols))
    CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {CSV}")


if __name__ == "__main__":
    main()
