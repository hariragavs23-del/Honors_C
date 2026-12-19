"""
P3 item B2: paired statistical tests, with effect sizes, for every difference the
paper claims.

Why
---
Until now the paper compared means against standard deviations informally ("the
difference exceeds both sds"). At the precision these claims are stated that is
not sufficient. Seeds are matched across configurations by construction -- the
same seed produces the same initialisation and the same Poisson sampling stream
for every configuration -- so paired tests are both valid and strictly more
powerful than an unpaired eyeball comparison.

Tests reported for every comparison
-----------------------------------
* Wilcoxon signed-rank (exact, two-sided) as the primary test: it makes no
  normality assumption. With n=3 seeds its smallest attainable two-sided p-value
  is 0.25, so at 3 seeds it CANNOT reject at any conventional level. That is
  reported honestly rather than hidden -- it is the reason item B raises the seed
  count, and it means any 3-seed comparison here is descriptive only.
* Paired t-test as a secondary, parametric reading.
* Effect size: Cohen's d_z on the paired differences (mean difference divided by
  the sd of the differences), plus the raw mean difference, plus the sign count.
  d_z is the appropriate effect size for a paired design.
* Multiple-comparison correction: Holm-Bonferroni across the family of claims
  audited here, applied to the paired t-test p-values. Holm is used rather than
  Bonferroni because it is uniformly more powerful at the same familywise error
  rate, and rather than Benjamini-Hochberg because we want familywise control
  over a small set of headline claims, not false-discovery control over a large
  screen.

Sources are the per-run artifacts, so every comparison is genuinely paired at the
seed level.

Outputs: results/tables/v3/p3_paired_tests.csv
"""

from __future__ import annotations

import glob
import json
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

V3 = _ROOT / "results" / "tables" / "v3"
CSV = V3 / "p3_paired_tests.csv"

CLASSES = ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]


# ---------------------------------------------------------------------------
# load every per-run artifact keyed by (config tag, seed)
# ---------------------------------------------------------------------------
def load_runs() -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for pat in ("p2_runs", "p2_5_runs", "p3_runs"):
        for p in glob.glob(str(V3 / pat / "*.json")):
            d = json.loads(Path(p).read_text(encoding="utf-8"))
            cfg = d.get("config", {})
            tag = cfg.get("name") or d.get("tag")
            if tag is None or "final" not in d or d["final"] is None:
                continue
            out.setdefault(tag, {})[int(d["seed"])] = d
    return out


def metric(d: Dict[str, Any], what: str) -> float:
    f = d["final"]
    if what == "mf1":
        return float(f["macro_f1"])
    if what == "acc":
        return float(f["accuracy"])
    if what.startswith("f1_"):
        return float(f["per_class_f1"][what[3:]])
    raise KeyError(what)


def paired(runs: Dict[str, Dict[int, Dict[str, Any]]], a: str, b: str,
           what: str) -> Optional[Dict[str, Any]]:
    """b minus a, over the seeds present in both."""
    if a not in runs or b not in runs:
        return None
    seeds = sorted(set(runs[a]) & set(runs[b]))
    if len(seeds) < 2:
        return None
    va = np.array([metric(runs[a][s], what) for s in seeds])
    vb = np.array([metric(runs[b][s], what) for s in seeds])
    d = vb - va
    res: Dict[str, Any] = {
        "n_seeds": len(seeds), "seeds": seeds,
        "mean_a": float(va.mean()), "mean_b": float(vb.mean()),
        "mean_diff": float(d.mean()),
        "sd_diff": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
        "per_seed_diff": [round(float(x), 5) for x in d],
        "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()),
        "all_same_sign": bool((d > 0).all() or (d < 0).all()),
    }
    res["cohen_dz"] = (float(d.mean() / d.std(ddof=1))
                       if len(d) > 1 and d.std(ddof=1) > 0 else float("nan"))
    try:
        w = stats.wilcoxon(vb, va, alternative="two-sided",
                           zero_method="wilcox", method="exact")
        res["wilcoxon_stat"], res["wilcoxon_p"] = float(w.statistic), float(w.pvalue)
    except Exception:
        res["wilcoxon_stat"], res["wilcoxon_p"] = float("nan"), float("nan")
    try:
        t = stats.ttest_rel(vb, va)
        res["t_stat"], res["t_p"] = float(t.statistic), float(t.pvalue)
    except Exception:
        res["t_stat"], res["t_p"] = float("nan"), float("nan")
    return res


def holm(pvals: List[Tuple[str, float]], alpha: float = 0.05) -> Dict[str, Any]:
    """Holm-Bonferroni. Returns per-claim adjusted p and reject flag."""
    valid = [(k, p) for k, p in pvals if p == p]      # drop NaN
    m = len(valid)
    order = sorted(valid, key=lambda kv: kv[1])
    out: Dict[str, Any] = {}
    prev = 0.0
    for i, (k, p) in enumerate(order):
        adj = min(1.0, max(prev, (m - i) * p))
        prev = adj
        out[k] = {"p_raw": p, "p_holm": adj, "reject_at_0.05": adj < alpha}
    for k, p in pvals:
        if k not in out:
            out[k] = {"p_raw": p, "p_holm": float("nan"),
                      "reject_at_0.05": False}
    return out


def main() -> None:
    runs = load_runs()
    print("=" * 78)
    print("P3 B2: PAIRED TESTS FOR EVERY CLAIMED DIFFERENCE")
    print("=" * 78)
    print(f"configurations with per-seed artifacts: {len(runs)}")

    # ---- the claims, each as (id, description, tag_a, tag_b, metric, direction)
    # direction: the sign the paper's claim requires of (b - a)
    claims: List[Tuple[str, str, str, str, str, str]] = [
        ("C1to8_mf1_eps1.0",
         "Tuning C from 1 to 8 raises macro-F1 at eps_t=1.0",
         "S_C1_eps1.0", "S_C8_eps1.0", "mf1", "+"),
        ("C1to8_mf1_eps0.5",
         "Tuning C from 1 to 8 raises macro-F1 at eps_t=0.5",
         "S_C1_eps0.5", "S_C8_eps0.5", "mf1", "+"),
        ("C1to4_mf1_eps0.1",
         "Tuning C from 1 to 4 raises macro-F1 at eps_t=0.1",
         "S_C1_eps0.1", "S_C4_eps0.1", "mf1", "+"),
        ("C1to16_mf1_nodp",
         "Tuning C from 1 to 16 raises macro-F1 at NoDP",
         "S_C1_nodp", "S_C16_nodp", "mf1", "+"),
        ("Cmono_8v4_eps1.0",
         "At eps_t=1.0 the optimum is C=8 rather than C=4 (monotone ordering)",
         "S_C4_eps1.0", "S_C8_eps1.0", "mf1", "+"),
        ("Cmono_8v4_eps0.5",
         "At eps_t=0.5 the optimum is C=8 rather than C=4",
         "S_C4_eps0.5", "S_C8_eps0.5", "mf1", "+"),
        ("Cmono_4v8_eps0.1",
         "At eps_t=0.1 the optimum is C=4 rather than C=8",
         "S_C8_eps0.1", "S_C4_eps0.1", "mf1", "+"),
        ("Cmono_16v8_nodp",
         "At NoDP the optimum is C=16 rather than C=8",
         "S_C8_nodp", "S_C16_nodp", "mf1", "+"),
        ("clip_bias_nonzero_C8",
         "Clipping at the tuned C=8 costs macro-F1 vs unclipped (NoDP)",
         "S_C8_nodp", "R_unclip_nodp", "mf1", "+"),
        ("noise_cost_C8_eps1.0",
         "Noise at eps_t=1.0 costs macro-F1 vs NoDP at the same C=8",
         "S_C8_eps1.0", "S_C8_nodp", "mf1", "+"),
        ("opt_adam_beats_sgd_nodp",
         "Adam lr=1e-2 beats the best SGD at NoDP (macro-F1)",
         "A3_sgd_lr2.0_m0.9", "A_adam_lr0.01", "mf1", "+"),
        ("opt_sgd_beats_adam_eps0.5",
         "SGD lr=0.5 beats Adam lr=1e-2 at eps_t=0.5",
         "C_adam_lr0.01_m0.0_eps0.5", "C_sgd_lr0.5_m0.9_eps0.5", "mf1", "+"),
        ("opt_sgd_beats_adam_eps1.0",
         "SGD lr=0.5 beats Adam lr=1e-2 at eps_t=1.0",
         "C_adam_lr0.01_m0.0_eps1.0", "C_sgd_lr0.5_m0.9_eps1.0", "mf1", "+"),
        ("opt_adam_beats_sgd_eps0.1",
         "Adam lr=1e-2 beats SGD lr=0.5 at eps_t=0.1",
         "C_sgd_lr0.5_m0.9_eps0.1", "C_adam_lr0.01_m0.0_eps0.1", "mf1", "+"),
        ("sgd2_collapse_eps0.1",
         "SGD lr=2.0 collapses at eps_t=0.1 relative to its NoDP macro-F1",
         "A3_sgd_lr2.0_m0.9", "C2_sgd_lr2.0_m0.9_eps0.1", "mf1", "-"),
        ("mitm_doubling_eps0.1",
         "MITM F1 roughly doubles from C=1 to C=4 at eps_t=0.1",
         "S_C1_eps0.1", "S_C4_eps0.1", "f1_MITM", "+"),
        ("mitm_nodp_C1to16",
         "MITM F1 rises from C=1 to C=16 at NoDP",
         "S_C1_nodp", "S_C16_nodp", "f1_MITM", "+"),
        ("budget_1k_to_10k_acc",
         "Raising the step budget from 1k to 10k raises accuracy (NoDP, C=1)",
         "A_adam_lr0.01", "B_adam_lr0.01_m0.0_s100_r100", "acc", "+"),
        ("sgd_prefers_local_work",
         "At 5k steps SGD prefers 100x50 over 20x250 (macro-F1)",
         "B_sgd_lr0.5_m0.9_s20_r250", "B_sgd_lr0.5_m0.9_s100_r50", "mf1", "+"),
        ("adam_indifferent_split",
         "At 5k steps Adam is indifferent between 100x50 and 20x250",
         "B_adam_lr0.01_m0.0_s100_r50", "B_adam_lr0.01_m0.0_s20_r250",
         "mf1", "0"),
        ("clip_cost_10k_acc",
         "Clipping at C=1 costs accuracy vs unclipped at 10k steps",
         "B_adam_lr0.01_m0.0_s100_r100",
         "D_noclip_adam_lr0.01_m0.0_s100_r100", "acc", "+"),
    ]

    results: List[Dict[str, Any]] = []
    for cid, desc, a, b, what, direction in claims:
        r = paired(runs, a, b, what)
        if r is None:
            print(f"\n[SKIP] {cid}: missing artifacts ({a} / {b})")
            results.append({"claim": cid, "description": desc, "tag_a": a,
                            "tag_b": b, "metric": what,
                            "required_direction": direction,
                            "status": "MISSING"})
            continue
        r.update({"claim": cid, "description": desc, "tag_a": a, "tag_b": b,
                  "metric": what, "required_direction": direction,
                  "status": "OK"})
        results.append(r)

    # Holm across the paired t-test p-values of the available comparisons
    pv = [(r["claim"], r.get("t_p", float("nan"))) for r in results
          if r.get("status") == "OK"]
    adj = holm(pv)
    for r in results:
        if r.get("status") != "OK":
            continue
        a = adj.get(r["claim"], {})
        r["t_p_holm"] = a.get("p_holm", float("nan"))
        r["reject_holm_0.05"] = a.get("reject_at_0.05", False)
        # verdict against the direction the paper needs
        d = r["mean_diff"]
        if r["required_direction"] == "+":
            dir_ok = d > 0
        elif r["required_direction"] == "-":
            dir_ok = d < 0
        else:
            dir_ok = True
        r["direction_ok"] = bool(dir_ok)
        r["survives"] = bool(dir_ok and r.get("reject_holm_0.05", False))

    print(f"\n{'claim':<28}{'metric':>8}{'mean diff':>11}{'d_z':>8}"
          f"{'signs':>7}{'W p':>8}{'t p':>9}{'Holm p':>9}{'survives':>10}")
    for r in results:
        if r.get("status") != "OK":
            print(f"{r['claim']:<28}{r['metric']:>8}{'--- artifacts missing ---':>45}")
            continue
        signs = f"{r['n_positive']}/{r['n_seeds']}"
        print(f"{r['claim']:<28}{r['metric']:>8}{r['mean_diff']:>+11.4f}"
              f"{r['cohen_dz']:>8.2f}{signs:>7}{r['wilcoxon_p']:>8.3f}"
              f"{r['t_p']:>9.4f}{r['t_p_holm']:>9.4f}"
              f"{('YES' if r['survives'] else 'no'):>10}")

    n_ok = sum(1 for r in results if r.get("status") == "OK")
    n_surv = sum(1 for r in results if r.get("survives"))
    print(f"\n{n_surv} of {n_ok} comparisons survive Holm-corrected paired "
          f"t-testing at alpha=0.05.")
    nseeds = {r["n_seeds"] for r in results if r.get("status") == "OK"}
    print(f"seed counts present: {sorted(nseeds)}")
    if nseeds and max(nseeds) <= 5:
        print("\nNOTE: with n<=5 paired seeds the exact two-sided Wilcoxon "
              "cannot reach p<0.05 (minimum attainable p is 0.25 at n=3, "
              "0.125 at n=4, 0.0625 at n=5). Wilcoxon p-values at these seed "
              "counts are reported for completeness but cannot reject; the "
              "t-test column and the effect sizes carry the information.")

    cols = ["claim", "description", "tag_a", "tag_b", "metric",
            "required_direction", "status", "n_seeds", "mean_a", "mean_b",
            "mean_diff", "sd_diff", "cohen_dz", "n_positive", "n_negative",
            "all_same_sign", "wilcoxon_stat", "wilcoxon_p", "t_stat", "t_p",
            "t_p_holm", "reject_holm_0.05", "direction_ok", "survives",
            "per_seed_diff"]
    lines = [",".join(cols)]
    for r in results:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if c == "per_seed_diff":
                vals.append('"' + " ".join(str(x) for x in v) + '"' if v else '""')
            elif c == "description":
                vals.append('"' + str(v).replace('"', "'") + '"')
            elif isinstance(v, float):
                vals.append("" if v != v else f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append(",".join(vals))
    CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {CSV}")


if __name__ == "__main__":
    main()
