"""Check every hand-written number in the prose against the stored artifacts.

The figures and tables are generated, so they cannot drift. The prose is typed,
so it can -- and did: an earlier draft carried the degenerate unclipped score as
0.0954 when the artifact says 0.0955. This script recomputes each checkable
literal from `results/tables/v3/` and prints PASS/FAIL per claim.

Paired tests use the project's convention throughout (experiments/
p3b_clipping_seeds10.py): exact two-sided Wilcoxon signed-rank,
zero_method='wilcox', and Holm step-down within a stated family.

Run:  python verify_numbers.py
Exit code is non-zero if any check fails.
"""

from __future__ import annotations

import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "results" / "tables" / "v3"
RUNS = V3 / "p3_runs"
TEX = HERE / "icsca2027_short.tex"
SEEDS = [42, 123, 456, 789, 2024, 1011, 1213, 1415, 1617, 1819, 2021, 2223]

FAILED: List[str] = []


def check(label: str, got, want, tol: float = 5e-5) -> None:
    ok = (got is not None and want is not None
          and abs(float(got) - float(want)) <= tol)
    if not ok:
        FAILED.append(label)
    print(f"  {'PASS' if ok else 'FAIL'}  {label:<58} "
          f"artifact={got}  paper={want}")


def load(name: str) -> List[Dict[str, str]]:
    with open(V3 / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(r, k, d=float("nan")):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return d


# --------------------------------------------------------------- paired tests
def paired(b: Sequence[float], a: Sequence[float]) -> Dict[str, float]:
    """b minus a, matching experiments/p3b_clipping_seeds10.py exactly."""
    d = np.asarray(b, float) - np.asarray(a, float)
    w = stats.wilcoxon(b, a, alternative="two-sided",
                       zero_method="wilcox", method="exact")
    return {"mean_diff": float(d.mean()),
            "cohen_dz": float(d.mean() / d.std(ddof=1)),
            "n_pos": int((d > 0).sum()), "p": float(w.pvalue)}


def holm(ps: Dict[str, float], alpha: float = 0.05) -> Dict[str, float]:
    """Step-down Holm with the usual monotonicity enforcement."""
    order = sorted(ps.items(), key=lambda kv: kv[1])
    m, prev, out = len(order), 0.0, {}
    for i, (k, p) in enumerate(order):
        adj = min(1.0, max(prev, (m - i) * p))
        out[k], prev = adj, adj
    return out


# ------------------------------------------------------------------ artifacts
SWEEP = load("p3b_clipping_seeds10.csv")
SIGN = load("p3b_signflip.csv")
AUDIT = load("p3b_claims_audit.csv")
GNORM = load("p2_5_gradient_norm_distribution.csv")


def eps_key(r) -> Optional[float]:
    v = (r.get("epsilon_t") or "").strip()
    return None if v == "" else float(v)


def eps_is(r, e) -> bool:
    k = eps_key(r)
    return (k is None and e is None) or (
        k is not None and e is not None and abs(k - e) < 1e-9)


def sweep_seeds(e: Optional[float], C: float, col: str) -> List[float]:
    for r in SWEEP:
        if eps_is(r, e) and abs(f(r, "C") - C) < 1e-9:
            return [float(x) for x in r[col].split()]
    raise KeyError((e, C))


def arm_tag(opt, lr, mom, C, eps) -> str:
    lvl = "nodp" if eps is None else f"eps{eps}"
    return f"V_{opt}_lr{lr:g}_m{mom:g}_C{C:g}_{lvl}".replace(".", "p")


def arm_seeds(opt, lr, mom, C, eps, which="test") -> Dict[int, float]:
    """Per-seed macro-F1, excluding seeds whose run diverged.

    'val' is the shard selection and every separability test uses; 'test' is
    what Table 1 prints.
    """
    out = {}
    for sd in SEEDS:
        p = RUNS / f"{arm_tag(opt, lr, mom, C, eps)}_seed{sd}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if any(not math.isfinite(r.get("global_update_l2", float("nan")))
               for r in d.get("per_round", [])):
            continue
        fin = d["final"]
        out[sd] = float(fin["macro_f1"] if which == "val"
                        else fin["test_eval"]["macro_f1"])
    return out


def head_to_head(spec_b, spec_a, which="test") -> Dict[str, float]:
    b = arm_seeds(*spec_b, which)
    a = arm_seeds(*spec_a, which)
    sd = sorted(set(b) & set(a))
    return paired([b[s] for s in sd], [a[s] for s in sd])


# ===========================================================================
print("\n[Sec 5.1] clipping sweep: the conventional C=1 against each argmax")
# Section 5.1 is validation-scored throughout: the arg max is chosen on the
# validation shard, and both the margin and the within-level Holm p are
# computed there. Scoring the margin on TEST instead is what made an earlier
# draft of this checker disagree with the paper.
LEVELS = [(None, "NoDP"), (0.1, "eps_t=0.1"), (0.5, "eps_t=0.5"),
          (1.0, "eps_t=1.0")]
LADDER = sorted({f(r, "C") for r in SWEEP})
PAPER_SWEEP = {  # (validation margin, within-level Holm p) printed in Sec 5.1
    "eps_t=0.5": (-0.0117, 0.0059),
    "eps_t=1.0": (-0.0173, 0.0137),
    "eps_t=0.1": (-0.0184, 0.2559),
    "NoDP": (-0.0561, 0.0039),
}
PAPER_UNRESOLVED = {  # the "not separable from the arg max" sets in Sec 5.1
    "NoDP": [32.0, 128.0],
    "eps_t=0.1": [0.5, 1.0, 2.0, 4.0, 8.0, 32.0],
    "eps_t=0.5": [2.0, 4.0, 16.0],
    "eps_t=1.0": [2.0, 4.0, 16.0],
}
for e, lab in LEVELS:
    vals = {C: sweep_seeds(e, C, "per_seed_val_mf1") for C in LADDER}
    amax = max(vals, key=lambda C: st.mean(vals[C]))
    raw = {C: paired(vals[C], vals[amax])["p"] for C in LADDER if C != amax}
    adj = holm(raw)
    margin = st.mean(vals[1.0]) - st.mean(vals[amax])
    want_m, want_p = PAPER_SWEEP[lab]
    check(f"{lab}: C=1 margin vs argmax C={amax:g} (validation)",
          round(margin, 4), want_m)
    check(f"{lab}: C=1 within-level Holm p", round(adj[1.0], 4), want_p)
    unres = sorted(C for C, p in adj.items() if p > 0.05)
    ok = unres == PAPER_UNRESOLVED[lab]
    if not ok:
        FAILED.append(f"{lab}: unresolved set")
    print(f"  {'PASS' if ok else 'FAIL'}  "
          f"{lab + ': unresolved set':<58} artifact={unres}  "
          f"paper={PAPER_UNRESOLVED[lab]}")

print("\n[Sec 5.2] sign reversal")
sr = [r for r in SIGN if r["family"] == "sign_reversal"]
g = {(r["level"], r["comparison"]): r for r in sr}
check("NoDP C=1->64 gain", round(f(g[("NoDP", "C=64 vs C=1")], "mean_diff"), 3),
      0.056)
check("NoDP C=8->64 gain", round(f(g[("NoDP", "C=64 vs C=8")], "mean_diff"), 3),
      0.029)
priv64 = [abs(f(g[(l, "C=64 vs C=8")], "mean_diff"))
          for l in ("eps_t=0.1", "eps_t=0.5", "eps_t=1.0")]
priv128 = [abs(f(g[(l, "C=128 vs C=8")], "mean_diff"))
           for l in ("eps_t=0.1", "eps_t=0.5", "eps_t=1.0")]
check("private C=8->64 loss, min", round(min(priv64), 3), 0.044)
check("private C=8->64 loss, max", round(max(priv64), 3), 0.069)
check("private C=8->128 loss, min", round(min(priv128), 3), 0.076)
check("private C=8->128 loss, max", round(max(priv128), 3), 0.091)
dz = [abs(f(g[(l, c)], "cohen_dz")) for l in ("eps_t=0.1", "eps_t=0.5",
                                              "eps_t=1.0")
      for c in ("C=64 vs C=8", "C=128 vs C=8")]
check("private |d_z| min", round(min(dz), 2), 1.56)
check("private |d_z| max", round(max(dz), 2), 8.67)
check("asserted-family Holm p (Table 2)",
      round(f([r for r in AUDIT if r.get("verdict") == "SURVIVES"][0],
              "p_holm"), 4), 0.0068)

print("\n[Sec 5.3] optimizer x clipping")
# The C=1 block's tests come from p3b_optimizer_C1.csv, which is
# VALIDATION-scored (experiments/p3b_optimizer_C1.py calls vec() with its
# default which='val'). Section 5.3 now says so and quotes its margins, so
# margin and p come from one artifact instead of two.
C1 = {(r["level"], r["comparison"]): r for r in load("p3b_optimizer_C1.csv")}
check("C=1 NoDP Adam-SGD0.5 gap (validation)",
      round(f(C1[("NoDP", "adam - sgd_lr0.5")], "mean_diff"), 3), 0.026)
check("C=1 NoDP Holm p",
      round(f(C1[("NoDP", "adam - sgd_lr0.5")], "p_holm"), 4), 0.0010)
check("C=1 eps=0.1 Holm p",
      round(f(C1[("eps_t=0.1", "adam - sgd_lr0.5")], "p_holm"), 2), 0.23)
check("C=1 eps=1.0 Holm p",
      round(f(C1[("eps_t=1.0", "adam - sgd_lr0.5")], "p_holm"), 2), 0.53)
check("C=1 eps=0.5 SGD margin (validation)",
      round(-f(C1[("eps_t=0.5", "adam - sgd_lr0.5")], "mean_diff"), 3), 0.017)
check("C=1 eps=0.5 Holm p",
      round(f(C1[("eps_t=0.5", "adam - sgd_lr0.5")], "p_holm"), 4), 0.0049)
aud = {r["description"]: r for r in AUDIT if r.get("verdict") == "SURVIVES"}
gap = aud["The Adam-minus-SGD gap at eps_t=0.5 is larger at C=8 than at C=1"]
check("gap moves between norms", round(abs(f(gap, "mean_diff")), 2), 0.40)
check("gap d_z", round(abs(f(gap, "cohen_dz")), 1), 11.7)
c8 = [aud[f"[C=8] Adam beats SGD lr=0.5 at eps_t={e}"] for e in
      (0.1, 0.5, 1.0)]
check("C=8 Adam margin min", round(min(f(r, "mean_diff") for r in c8), 2), 0.24)
check("C=8 Adam margin max", round(max(f(r, "mean_diff") for r in c8), 2), 0.46)
check("C=8 Adam max d_z", round(max(f(r, "cohen_dz") for r in c8), 1), 12.3)

print("\n[Sec 5.3] joint (optimizer, C) comparison -- new prose, not asserted")
JOINT = {None: "NoDP", 1.0: "eps_t=1.0", 0.5: "eps_t=0.5", 0.1: "eps_t=0.1"}
CELLS = [("adam", 0.01, 0.0, 8.0), ("sgd", 0.5, 0.9, 8.0),
         ("sgd", 2.0, 0.9, 8.0), ("adam", 0.01, 0.0, 1.0),
         ("sgd", 0.5, 0.9, 1.0), ("sgd", 2.0, 0.9, 1.0)]
for which in ("val", "test"):
    for e, lab in JOINT.items():
        best = max(CELLS,
                   key=lambda c: st.mean(arm_seeds(*c, e, which).values()))
        print(f"    [{which:>4}] {lab:>10}: joint best = {best[0]} "
              f"lr={best[1]:g} C={best[3]:g}"
              f"  ({st.mean(arm_seeds(*best, e, which).values()):.4f})")
# Reported in Section 5.3 from tables/constants.tex, so check the macros.
mac0 = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}",
                       (HERE / "tables" / "constants.tex")
                       .read_text(encoding="utf-8")))
hh_v = head_to_head(("sgd", 0.5, 0.9, 1.0, 0.5), ("adam", 0.01, 0.0, 8.0, 0.5),
                    "val")
hh_t = head_to_head(("sgd", 0.5, 0.9, 1.0, 0.5), ("adam", 0.01, 0.0, 8.0, 0.5),
                    "test")
check("joint gap on validation", round(hh_v["mean_diff"], 4),
      float(mac0["jointdiffval"]))
check("joint gap on test", round(hh_t["mean_diff"], 4),
      float(mac0["jointdifftest"]))
check("joint uncorrected p (validation)", round(hh_v["p"], 2),
      float(mac0["jointp"]))
check("joint seeds favouring SGD", hh_v["n_pos"], int(mac0["jointnpos"]))

print("\n[Sec 5.4] clipping does optimisation work")
# The paper reads this one out of tables/constants.tex (\degenmf) so the prose
# and Table 1's caption cannot disagree. An earlier draft typed 0.0954.
div = [json.loads(p.read_text(encoding="utf-8"))["final"]["test_eval"]
       for p in RUNS.glob("V_sgd_lr2_m0p9_C1e+09_nodp_seed*.json")]
check("degenerate unclipped macro-F1",
      round(st.mean(d["macro_f1"] for d in div), 4), float(mac0["degenmf"]))
check("SGD2.0 C=8 NoDP", round(st.mean(arm_seeds(
    "sgd", 2.0, 0.9, 8.0, None).values()), 4), 0.3900)
check("SGD2.0 C=8 eps=0.1", round(st.mean(arm_seeds(
    "sgd", 2.0, 0.9, 8.0, 0.1).values()), 4), 0.0917)
check("SGD2.0 C=1 NoDP", round(st.mean(arm_seeds(
    "sgd", 2.0, 0.9, 1.0, None).values()), 4), 0.6882)
check("SGD2.0 C=1 eps=0.1", round(st.mean(arm_seeds(
    "sgd", 2.0, 0.9, 1.0, 0.1).values()), 4), 0.1079)

print("\n[Sec 5.5] gradient-norm distribution")
gn = {(r["config"], int(float(r["round"]))): r for r in GNORM}
check("round-50 median, clipped", round(f(gn[("G_C1.0_nodp", 50)], "p50"), 4),
      0.0770)
check("round-50 mean, clipped", round(f(gn[("G_C1.0_nodp", 50)], "mean"), 4),
      7.2033)
check("round-50 max, clipped", round(f(gn[("G_C1.0_nodp", 50)], "max")), 4441)
check("round-50 frac above C=1",
      round(100 * f(gn[("G_C1.0_nodp", 50)], "frac_above_C1.0"), 1), 31.9)
check("round-1 median, clipped", round(f(gn[("G_C1.0_nodp", 1)], "p50"), 4),
      1.5550)
for tag_, lo, hi in (("G_C1.0_nodp", 5.7, 93.6), ("G_unclip_nodp", 1.4, 4.9)):
    check(f"{tag_} mean/median at round 1",
          round(f(gn[(tag_, 1)], "mean") / f(gn[(tag_, 1)], "p50"), 1), lo)
    check(f"{tag_} mean/median at round 50",
          round(f(gn[(tag_, 50)], "mean") / f(gn[(tag_, 50)], "p50"), 1), hi)

print("\n[Sec 5.6] rare classes")
mitm = {C: sweep_seeds(0.1, C, "per_seed_test_mf1") for C in LADDER}
row = {C: [r for r in SWEEP if eps_is(r, 0.1) and abs(f(r, "C") - C) < 1e-9][0]
       for C in LADDER}
check("MITM at C=1, eps=0.1", round(f(row[1.0], "test_f1_MITM"), 4), 0.1223)
check("MITM at C=8, eps=0.1", round(f(row[8.0], "test_f1_MITM"), 4), 0.2244)
check("MITM at C=16, eps=0.1", round(f(row[16.0], "test_f1_MITM"), 4), 0.2596)
check("MITM at C=4, eps=0.1", round(f(row[4.0], "test_f1_MITM"), 4), 0.1854)
check("MITM at C=128, eps=0.1", round(f(row[128.0], "test_f1_MITM"), 4), 0.0448)
check("MITM at C=0.5, eps=0.1", round(f(row[0.5], "test_f1_MITM"), 3), 0.102)
mrow = [r for r in AUDIT
        if r["description"] == "MITM F1 rises from C=1 to C=8 at eps_t=0.1"][0]
check("MITM C=1->8 gain at eps=0.1", round(f(mrow, "mean_diff"), 3), 0.102)
check("MITM C=1->8 uncorrected p", round(f(mrow, "wilcoxon_p"), 3), 0.014)
check("MITM C=1->8 seeds agreeing", int(f(mrow, "n_pos")), 10)

print("\n[front matter] macros in tables/constants.tex")
const = (HERE / "tables" / "constants.tex").read_text(encoding="utf-8")
mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", const))
check("seed count", int(mac["nsd"]), 12)
check("asserted family size", int(mac["nfam"]),
      len([r for r in AUDIT if r.get("verdict") == "SURVIVES"]))
check("Wilcoxon floor at 12 seeds", float(mac["pfloor"]),
      round(2.0 ** -11, 5))
check("family ceiling at 12 seeds", int(mac["nfammax"]),
      int(0.05 / (2.0 ** -11)))

print("\n[hygiene] source and rendered text")
tex = TEX.read_text(encoding="utf-8")
pdftxt = ""
try:
    import subprocess
    pdftxt = subprocess.run(["pdftotext", str(HERE / "icsca2027_short.pdf"),
                             "-"], capture_output=True, text=True,
                            timeout=120).stdout
except Exception as exc:                                # noqa: BLE001
    print(f"  WARN  could not read the rendered PDF text ({exc})")

BANNED = [("TODO", "placeholder"), ("ICSCA", "venue name"),
          ("Putrajaya", "venue location"), ("Conference'17", "class default"),
          ("Washington, DC", "class default venue"),
          ("Direction, Not Location", "old title")]
# Strip LaTeX comments before scanning the source: a comment explaining why the
# placeholder venue has to be suppressed is not itself a venue claim.
tex_body = re.sub(r"(?m)(?<!\\)%.*$", "", tex)
for bad, why in BANNED:
    ts, ps = tex_body.count(bad), pdftxt.count(bad)
    if ts or ps:
        FAILED.append(f"{why}: {bad!r} x{ts} in source, x{ps} in PDF")
    print(f"  {'PASS' if not (ts or ps) else 'FAIL'}  "
          f"{('no ' + repr(bad)):<58} source={ts}  pdf={ps}")

# The venue-neutral preamble has to stay in place, and \pagestyle must come
# AFTER \maketitle or acmart's own page style overwrites it.
for needle, why in (("\\settopmatter{printacmref=false}", "ACM ref block off"),
                    ("\\renewcommand\\footnotetextcopyrightpermission[1]{}",
                     "copyright strip off"),
                    ("\\maketitle\n%% After \\maketitle",
                     "pagestyle set after maketitle")):
    ok = needle in tex
    if not ok:
        FAILED.append(f"missing: {why}")
    print(f"  {'PASS' if ok else 'FAIL'}  {why}")
for gone in ("\\acmConference", "\\acmISBN", "\\acmDOI", "\\setcopyright",
             "\\acmPrice", "\\begin{acks}"):
    ok = gone not in tex
    if not ok:
        FAILED.append(f"still present: {gone}")
    print(f"  {'PASS' if ok else 'FAIL'}  {gone} removed")

print()
if FAILED:
    print(f"{len(FAILED)} CHECK(S) FAILED:")
    for x in FAILED:
        print("  -", x)
    sys.exit(1)
print("all checks passed")
