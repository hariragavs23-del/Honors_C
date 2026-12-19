"""
Generate every figure and table for the ICSCA 2027 paper from result CSVs.

Nothing here computes a result. It reads completed artifacts and renders them.
If a number appears in the paper it appears here and traces to a run with a
recorded seed and configuration.

ACM sigconf geometry, which is what the earlier overlaps came from getting wrong:
  single column  = 3.33 in   -> figure/table environment
  full width     = 7.00 in   -> figure*/table* environment
A 7 in figure placed in a `figure` environment is scaled to 47% and becomes
illegible; a 5-column "mean +/- sd" table placed in `table` overflows silently
into the neighbouring column. Every asset below declares which environment it is
for, in its filename suffix (_1col / _2col), and the paper must match.

Outputs: paper/figures/*.pdf   paper/tables/*.tex
"""

from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p3_runs"
FIG = _ROOT / "paper" / "figures"
TAB = _ROOT / "paper" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL1, COL2 = 3.33, 7.00

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.8,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.3,
    "lines.markersize": 3.4,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})

C_NODP = "#1b4965"
C_E10 = "#1b6ca8"
C_E05 = "#00798c"
C_E01 = "#d1495b"
C_ACC = "#c98a2e"
C_GREY = "#6c757d"
CLASSES = ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]


def load(name: str) -> List[Dict[str, str]]:
    p = V3 / name
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(r: Dict[str, str], k: str, d: float = float("nan")) -> float:
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return d


def save(fig, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)
    print(f"  figure  {stem}.pdf")


def w(name: str, body: str) -> None:
    (TAB / name).write_text(body, encoding="utf-8")
    print(f"  table   {name}")


# ===========================================================================
# data
# ===========================================================================
SWEEP = load("p3b_clipping_seeds10.csv")
SIGN = load("p3b_signflip.csv")
OPT8 = load("p3b_optimizer_seeds10.csv")
OPTC1 = load("p3b_optimizer_C1.csv")
AUDIT = load("p3b_claims_audit.csv")
GNORM = load("p2_5_gradient_norm_distribution.csv")
CEN = load("p2_5_centralized_retuned.csv")
CENC = load("p2_5_centralized_closure.csv")
DELTA = load("p3_delta_conversion.csv")
REG = load("p3_constant_register.csv")
OPTRAW = json.loads((V3 / "p3b_optimizer_raw.json").read_text(encoding="utf-8")) \
    if (V3 / "p3b_optimizer_raw.json").exists() else {}

LEVELS: List[Tuple[Optional[float], str, str, str, str]] = [
    (None, "NoDP", C_NODP, "o", "-"),
    (1.0, r"$\epsilon_t{=}1.0$", C_E10, "s", "-"),
    (0.5, r"$\epsilon_t{=}0.5$", C_E05, "^", "-"),
    (0.1, r"$\epsilon_t{=}0.1$", C_E01, "v", "-")]


# ===========================================================================
# Per-arm cell means read straight from the stored run artifacts.
#
# This exists because the optimizer figure and table previously carried the
# C=1 arm means as literals typed into the source. That violates the rule that
# no number in the paper is typed by hand, and it silently freezes the seed
# count: when the seed set grows the literals stay at their 10-seed values.
# Reading the artifacts also guarantees the C=1 and C=8 arms are averaged over
# exactly the same seeds, which a per-script CSV cannot guarantee.
#
# Tag convention and the divergence rule are copied from the scripts that
# produced the runs (p3b_optimizer_seeds10.py, p3b_optimizer_C1.py): a seed is
# DIVERGED if any round has a non-finite global update norm, and a diverged
# seed contributes no utility value.
# ===========================================================================
SEEDS_ALL = [42, 123, 456, 789, 2024, 1011, 1213, 1415, 1617, 1819, 2021, 2223]


def arm_tag(opt: str, lr: float, mom: float, C: float,
            eps: Optional[float]) -> str:
    lvl = "nodp" if eps is None else f"eps{eps}"
    return f"V_{opt}_lr{lr:g}_m{mom:g}_C{C:g}_{lvl}".replace(".", "p")


def arm_cell(opt: str, lr: float, mom: float, C: float, eps: Optional[float],
             seeds: Optional[List[int]] = None,
             scoring: str = "test") -> Dict[str, Any]:
    """Mean/sd macro-F1 over the seeds whose artifacts exist and did not diverge.

    Returns mean=None when every present seed diverged, so callers must render
    "div." rather than a number -- a diverged cell has no utility value.
    """
    seeds = SEEDS_ALL if seeds is None else seeds
    tag = arm_tag(opt, lr, mom, C, eps)
    vals: List[float] = []
    n_div = n_missing = 0
    for sd in seeds:
        p = RUNS / f"{tag}_seed{sd}.json"
        if not p.exists():
            n_missing += 1
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if any(not math.isfinite(r.get("global_update_l2", float("nan")))
               for r in d.get("per_round", [])):
            n_div += 1
            continue
        fin = d["final"]
        v = (fin["macro_f1"] if scoring == "val"
             else fin["test_eval"]["macro_f1"])
        vals.append(float(v))
    return {"tag": tag, "n": len(vals), "n_diverged": n_div,
            "n_missing": n_missing,
            "mean": (st.mean(vals) if vals else None),
            "sd": (st.stdev(vals) if len(vals) > 1 else 0.0)}


def arm_row(opt: str, lr: float, mom: float, C: float,
            levels: List[Optional[float]],
            seeds: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    return [arm_cell(opt, lr, mom, C, e, seeds) for e in levels]


def common_seeds(specs: List[Tuple[str, float, float, float, Optional[float]]],
                 pool: Optional[List[int]] = None) -> List[int]:
    """Seeds for which EVERY listed cell has a stored run.

    Required because seed-extension runs land artifacts one cell at a time, so
    reading the directory mid-run yields a table whose cells are averaged over
    different seed sets. That breaks the pairing the whole analysis rests on and
    silently changes numbers between two builds of the same paper. Taking the
    intersection means a table is either fully at the larger seed count or fully
    at the smaller one, never a mixture.
    """
    pool = SEEDS_ALL if pool is None else pool
    out = []
    for sd in pool:
        if all((RUNS / f"{arm_tag(*s)}_seed{sd}.json").exists() for s in specs):
            out.append(sd)
    return out


def eps_key(r: Dict[str, str]) -> Optional[float]:
    """Privacy level of a CSV row as a NUMBER, or None for the non-private row.

    Never compare the raw string. The sweep writer formats this column with
    '%f', so the value is '0.100000', and filtering on the literal '0.1' matched
    nothing: Table 1's three private columns rendered as a full column of em
    dashes and Figure 2's private curves were simply absent, with no error
    anywhere. Numbers are compared as numbers.
    """
    v = (r.get("epsilon_t") or "").strip()
    if v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def eps_is(r: Dict[str, str], eps: Optional[float]) -> bool:
    k = eps_key(r)
    if eps is None or k is None:
        return k is eps is None or (k is None and eps is None)
    return abs(k - eps) < 1e-9


def sweep_series(eps: Optional[float], col: str = "test_mf1_mean"):
    out = []
    for r in SWEEP:
        if not eps_is(r, eps):
            continue
        out.append((f(r, "C"), f(r, col), f(r, col.replace("mean", "sd"))))
    out.sort()
    return [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]


# ===========================================================================
# FIG 1 (2col): the sign reversal -- the paper's central figure
# ===========================================================================
def fig_reversal() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.5), constrained_layout=True)

    a = ax[0]
    for eps, lab, col, mk, ls in LEVELS:
        Cs, m, sd = sweep_series(eps)
        if not Cs:
            continue
        a.errorbar(Cs, m, yerr=sd, label=lab, color=col, marker=mk,
                   linestyle=ls, capsize=1.5, elinewidth=0.55)
    a.axvline(1.0, ls=":", lw=0.9, color="black", alpha=0.55)
    a.annotate("conventional $C{=}1$", xy=(1.0, 0.792), xytext=(1.15, 0.792),
               fontsize=6.2, color="black", va="top", ha="left")
    a.set_xscale("log", base=2)
    a.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64, 128])
    a.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32", "64", "128"])
    a.set_xlabel(r"clipping norm $C$")
    a.set_ylabel("macro-F1")
    a.set_title("(a) utility versus clipping norm")
    # lower-centre: the NoDP curve occupies the top and the eps_t=0.1 curve the
    # bottom-right, so a lower-left legend sat on the 0.1 curve's left end.
    a.legend(loc="lower center", ncol=2, columnspacing=0.9, handlelength=1.5)
    a.set_ylim(0.42, 0.80)

    # (b) the effect of RAISING C, per level: helps at NoDP, harms under DP
    b = ax[1]
    rows = [r for r in SIGN if r.get("family") == "sign_reversal"]
    order = ["NoDP", "eps_t=0.1", "eps_t=0.5", "eps_t=1.0"]
    labs = ["NoDP", r"$\epsilon_t{=}0.1$", r"$\epsilon_t{=}0.5$",
            r"$\epsilon_t{=}1.0$"]
    cols = [C_NODP, C_E01, C_E05, C_E10]
    xs = np.arange(len(order))
    width = 0.36
    allvals: List[float] = []
    for k, (tgt, hatch) in enumerate((("64", ""), ("128", "///"))):
        vals = []
        for lvl in order:
            # Exact match on the full comparison string. `startswith("C=64 ")`
            # also matched the row "C=64 vs C=1", and since that row comes first
            # for NoDP the bar labelled "C=64 vs C=8" was drawing +0.0565, the
            # C=1 baseline effect, instead of +0.0287.
            hit = [r for r in rows if r["level"] == lvl
                   and r["comparison"] == f"C={tgt} vs C=8"]
            vals.append(f(hit[0], "mean_diff") if hit else np.nan)
        allvals += [v for v in vals if v == v]
        b.bar(xs + (k - 0.5) * width, vals, width,
              color=[c for c in cols], alpha=1.0 if k == 0 else 0.55,
              hatch=hatch, edgecolor="white", linewidth=0.4,
              label=f"$C{{=}}{tgt}$ vs $C{{=}}8$")
    b.axhline(0, color="black", lw=0.8)
    b.set_xticks(xs)
    b.set_xticklabels(labs, fontsize=7)
    b.set_ylabel("change in macro-F1")
    b.set_title("(b) effect of raising $C$ (all bars $p<0.05$, Holm)")
    b.legend(loc="lower left", handlelength=1.4)
    # Annotation band placed from the data, above the tallest positive bar, so
    # it cannot land on a bar when the values change.
    lo, hi = min(allvals), max(allvals)
    band = hi + 0.30 * (hi - lo)
    b.annotate("helps", xy=(0, hi + 0.06 * (hi - lo)), fontsize=6.8,
               ha="center", va="bottom", color=C_NODP)
    b.annotate("harms at every private budget",
               xy=(2.0, hi + 0.06 * (hi - lo)), fontsize=6.8, ha="center",
               va="bottom", color=C_E05)
    b.set_ylim(lo - 0.12 * (hi - lo), band)
    save(fig, "fig_reversal_2col")


# ===========================================================================
# FIG 2 (1col): optimizer x clipping interaction
# ===========================================================================
def fig_optimizer() -> None:
    lv: List[Optional[float]] = [None, 0.1, 0.5, 1.0]
    labs = ["NoDP", "0.1", "0.5", "1.0"]
    xs = np.arange(len(lv))
    fig, a = plt.subplots(figsize=(COL1, 2.25), constrained_layout=True)

    arms = [("adam", 0.01, 0.0, 8.0), ("sgd", 0.5, 0.9, 8.0),
            ("adam", 0.01, 0.0, 1.0), ("sgd", 0.5, 0.9, 1.0)]
    sds = common_seeds([(o, l, m, c, e) for o, l, m, c in arms for e in lv])

    def draw(opt, lr, mom, C, colour, mark, ls, alpha, label):
        ys = [c["mean"] for c in arm_row(opt, lr, mom, C, lv, sds)]
        a.plot(xs, ys, color=colour, marker=mark, ls=ls, alpha=alpha,
               label=label)

    draw("adam", 0.01, 0.0, 8.0, C_E10, "o", "-", 1.0, r"Adam, $C{=}8$")
    draw("sgd", 0.5, 0.9, 8.0, C_E01, "s", "-", 1.0,
         r"SGD $lr{=}0.5$, $C{=}8$")
    draw("adam", 0.01, 0.0, 1.0, C_E10, "o", "--", 0.55, r"Adam, $C{=}1$")
    draw("sgd", 0.5, 0.9, 1.0, C_E01, "s", "--", 0.55,
         r"SGD $lr{=}0.5$, $C{=}1$")

    a.set_xticks(xs)
    a.set_xticklabels(labs)
    a.set_xlabel(r"privacy level ($\epsilon_t$)")
    a.set_ylabel("macro-F1")
    a.set_title("Optimizer ranking depends on $C$")
    # Legend below the axes: all four series sweep through the interior, and an
    # in-axes legend at lower right sat on the SGD C=8 curve's recovery.
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2,
             handlelength=1.6, columnspacing=1.0, fontsize=6.4)
    a.set_ylim(0.0, 0.82)
    save(fig, "fig_optimizer_1col")


# ===========================================================================
# FIG 3 (2col): per-example gradient norms
# ===========================================================================
def gnorm_ratio(tag: str) -> Tuple[float, float]:
    """mean/median at the first and last recorded round, for one config.

    This ratio is the quantity the paper's distributional claim rests on, so it
    is computed here from the same rows the figure plots rather than quoted.
    """
    rows = sorted([r for r in GNORM if r["config"] == tag],
                  key=lambda r: int(float(r["round"])))
    return (f(rows[0], "mean") / f(rows[0], "p50"),
            f(rows[-1], "mean") / f(rows[-1], "p50"))


def fig_gradnorms() -> None:
    if not GNORM:
        return
    fig, ax = plt.subplots(1, 2, figsize=(COL2, 2.6), constrained_layout=True,
                           sharey=True)
    for k, (tag, title) in enumerate((("G_C1.0_nodp", "clipped at $C{=}1$"),
                                      ("G_unclip_nodp", "unclipped"))):
        a = ax[k]
        rows = sorted([r for r in GNORM if r["config"] == tag],
                      key=lambda r: int(float(r["round"])))
        rd = [int(float(r["round"])) for r in rows]
        a.fill_between(rd, [f(r, "p25") for r in rows],
                       [f(r, "p75") for r in rows], color=C_E10, alpha=0.18,
                       label="inter-quartile range")
        a.plot(rd, [f(r, "p50") for r in rows], color=C_E10, marker="o",
               label="median")
        a.plot(rd, [f(r, "mean") for r in rows], color=C_E01, marker="s",
               label="mean")
        a.plot(rd, [f(r, "p99") for r in rows], color=C_GREY, marker="^",
               ls="--", label="99th percentile")
        for cv, st, cc in ((1.0, ":", "black"), (8.0, "-.", C_E05)):
            a.axhline(cv, ls=st, lw=0.9, color=cc)
            a.text(49.4, cv * 1.25, f"$C{{=}}{cv:g}$", fontsize=6.3,
                   ha="right", va="bottom", color=cc)
        a.set_yscale("log")
        # floor below the smallest p25 (5.5e-4 clipped) so the lower edge of the
        # inter-quartile band is visible instead of being clipped by the axis,
        # which made the band look like a solid block filling the panel.
        a.set_ylim(2e-4, 600)
        a.set_xlim(-1, 52)
        a.set_xlabel("federated round")
        if k == 0:
            a.set_ylabel(r"per-example gradient $\ell_2$ norm")
        a.set_title(f"({'ab'[k]}) {title}")
        r0, r1 = gnorm_ratio(tag)
        a.text(0.03, 0.045, f"mean/median: {r0:.1f} $\\to$ {r1:.1f}",
               transform=a.transAxes, fontsize=6.8, color="black")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, handlelength=1.4,
               columnspacing=1.5, fontsize=7)
    save(fig, "fig_gradnorms_2col")


# ===========================================================================
# FIG 4 (1col): per-class F1 versus C at the tightest budget
# ===========================================================================
def fig_perclass() -> None:
    fig, a = plt.subplots(figsize=(COL1, 2.2), constrained_layout=True)
    cols = [C_E10, C_E01, C_E05, C_ACC, C_GREY]
    marks = ["o", "v", "s", "^", "D"]
    rows = sorted([r for r in SWEEP if eps_is(r, 0.1)],
                  key=lambda r: f(r, "C"))
    Cs = [f(r, "C") for r in rows]
    for i, c in enumerate(CLASSES):
        a.plot(Cs, [f(r, f"test_f1_{c}") for r in rows], color=cols[i],
               marker=marks[i], label=c)
    a.axvline(1.0, ls=":", lw=0.9, color="black", alpha=0.5)
    a.set_xscale("log", base=2)
    a.set_xticks([0.5, 1, 2, 4, 8, 16, 32, 64, 128])
    a.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32", "64", "128"])
    a.set_xlabel(r"clipping norm $C$")
    a.set_ylabel("per-class F1")
    a.set_title(r"Per-class F1 at $\epsilon_t{=}0.1$")
    # Five entries below the axes. In-axes at upper right, the second column sat
    # on the DDoS curve, which runs at 0.74-0.79 across the whole ladder.
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3,
             columnspacing=0.9, handlelength=1.3, fontsize=6.2)
    a.set_ylim(0, 1.0)
    save(fig, "fig_perclass_1col")


# ===========================================================================
# TABLES
# ===========================================================================
def tab_sweep() -> None:
    lines = []
    for C in (0.5, 1, 2, 4, 8, 16, 32, 64, 128):
        cells = []
        for eps in (None, 0.1, 0.5, 1.0):
            hit = [r for r in SWEEP if abs(f(r, "C") - C) < 1e-9
                   and eps_is(r, eps)]
            if not hit:
                cells.append("---")
                continue
            r = hit[0]
            cells.append(f"{f(r,'test_mf1_mean'):.4f}\\,$\\pm$\\,"
                         f"{f(r,'test_mf1_sd'):.4f}")
        mark = r" $\dagger$" if C == 1 else (r" $\ddagger$" if C == 8 else "")
        lines.append(f"{C:g}{mark} & " + " & ".join(cells) + r" \\")
    # Seed count is read from the data, never typed: the sweep is re-run at
    # larger seed sets and a hand-typed count silently goes stale.
    nss = sorted({int(f(r, "n_seeds")) for r in SWEEP if r.get("n_seeds")})
    ns = f"{nss[0]}" if len(nss) == 1 else f"{nss[0]}--{nss[-1]}"
    w("tab_sweep.tex", r"""\begin{table*}
  \caption{Macro-F1 against the clipping norm $C$ at four privacy levels.
  Edge-IIoTset, Adam $lr{=}10^{-2}$ ($\beta_2{=}0.999$), 1{,}000 gradient steps,
  """ + ns + r""" seeds, mean\,$\pm$\,sample standard deviation, 85\%-data
  regime scored on the held-out test set. $\dagger$ marks the conventional value; $\ddagger$
  marks the value declared for the private runs, chosen inside a statistically
  unresolved range rather than as an optimum. No level yields an optimum
  separable from its neighbours (Section~\ref{sec:sweep}).}
  \label{tab:sweep}
  \begin{tabular}{lcccc}
    \toprule
    $C$ & NoDP & $\epsilon_t{=}0.1$ & $\epsilon_t{=}0.5$ & $\epsilon_t{=}1.0$ \\
    \midrule
""" + "\n".join(lines) + r"""
    \bottomrule
  \end{tabular}
\end{table*}
""")


def tab_sign() -> None:
    lines = []
    for r in SIGN:
        if r.get("family") != "sign_reversal":
            continue
        # Use tex(), not a bare .replace: replacing "C=" with "$C{=}$" leaves the
        # NUMBER outside math, so `C=64` set as an upright 64 next to an italic C.
        lvl = "NoDP" if r["level"] == "NoDP" else tex(r["level"])
        comp = tex(r["comparison"]).replace(" vs ", " vs.\\ ")
        sep = r"\checkmark" if r["separable"] == "True" else "---"
        lines.append(f"{lvl} & {comp} & {f(r,'mean_diff'):+.4f} & "
                     f"{f(r,'cohen_dz'):+.2f} & {int(f(r,'n_pos'))}/"
                     f"{int(f(r,'n'))} & {f(r,'p_holm'):.4f} & {sep} \\\\")
    nfam = len(lines)
    nsr = sorted({int(f(r, "n")) for r in SIGN
                  if r.get("family") == "sign_reversal"})
    nss = f"{nsr[0]}" if len(nsr) == 1 else f"{nsr[0]}--{nsr[-1]}"
    w("tab_sign.tex", r"""\begin{table}
  \caption{The sign reversal. Effect of raising the clipping norm, paired over
  """ + nss + r""" seeds, 85\%-data regime, test-scored, Holm-corrected within
  this family of """ + str(nfam) + r""" comparisons. Without privacy a larger norm
  helps; under privacy it harms, with no seed dissenting at any budget.}
  \label{tab:sign}
  \small
  \setlength{\tabcolsep}{3.2pt}
  \begin{tabular}{llccccc}
    \toprule
    Level & Comparison & $\Delta$F1 & $d_z$ & signs & Holm $p$ & sep. \\
    \midrule
""" + "\n".join(lines) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


def tab_optimizer() -> None:
    """Optimizer x clipping-norm table, every cell read from run artifacts.

    Also emits the unclipped non-private reference row, because the divergence
    of SGD lr=2.0 there against its stability at C=8 is one of the paper's
    measured results and belongs in the same table as the value it contrasts
    with.
    """
    lv: List[Optional[float]] = [None, 0.1, 0.5, 1.0]
    ARMS = (("adam", 0.01, 0.0, r"Adam $lr{=}10^{-2}$"),
            ("sgd", 0.5, 0.9, r"SGD $lr{=}0.5$"),
            ("sgd", 2.0, 0.9, r"SGD $lr{=}2.0$"))
    # One seed set for the whole table, so every cell is comparable and the
    # count in the caption describes all of them.
    sds = common_seeds([(o, l, m, C, e) for o, l, m, _ in ARMS
                        for C in (8.0, 1.0) for e in lv]
                       + [(o, l, m, 1e9, None) for o, l, m, _ in ARMS])
    seed_counts: List[int] = []

    def block(C: float, clab: str) -> List[str]:
        out = []
        for opt, lr, mom, nm in ARMS:
            row = []
            for c in arm_row(opt, lr, mom, C, lv, sds):
                if c["mean"] is None:
                    row.append("div.")
                else:
                    row.append(f"{c['mean']:.4f}")
                    seed_counts.append(c["n"])
            out.append(f"{nm} & {clab} & " + " & ".join(row) + r" \\")
        return out

    # Blocks are separated with \addlinespace rather than \midrule: the template
    # note in the paper preamble commits to \midrule only between header and
    # data, and the C column already identifies the group.
    lines = block(8.0, "$8$")
    lines.append(r"\addlinespace")
    lines += block(1.0, "$1$")
    lines.append(r"\addlinespace")
    for opt, lr, mom, nm in ARMS:
        c = arm_cell(opt, lr, mom, 1e9, None, sds)
        v = "div." if c["mean"] is None else f"{c['mean']:.4f}"
        if c["mean"] is not None:
            seed_counts.append(c["n"])
        lines.append(f"{nm} & none & {v} & --- & --- & --- \\\\")

    ns = (f"{min(seed_counts)}" if seed_counts and
          min(seed_counts) == max(seed_counts)
          else f"{min(seed_counts)}--{max(seed_counts)}") if seed_counts else "0"
    w("tab_optimizer.tex", r"""\begin{table}
  \caption{Optimizer comparison at two clipping norms and unclipped, macro-F1 on
  the held-out test set, """ + ns + r""" seeds, Edge-IIoTset, 85\%-data regime.
  Adam is at $\beta_2{=}0.999$ throughout. At $C{=}8$ Adam wins at every privacy
  level; at $C{=}1$ SGD $lr{=}0.5$ wins at $\epsilon_t{=}0.5$, so the ranking is
  a property of the pair rather than of privacy alone. ``div.'' marks a cell that
  diverged to a non-finite update norm in every seed and therefore has no
  utility value; note that SGD $2.0$ diverges unclipped but trains at $C{=}8$
  (Section~\ref{sec:clipopt}). The unclipped arm was run without privacy only,
  since it is the non-private reference.}
  \label{tab:optimizer}
  \small
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{llcccc}
    \toprule
    Optimizer & $C$ & NoDP & $\epsilon_t{=}0.1$ & $\epsilon_t{=}0.5$
      & $\epsilon_t{=}1.0$ \\
    \midrule
""" + "\n".join(lines) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


def tab_gradnorm() -> None:
    if not GNORM:
        return
    lines = []
    for tag, nm in (("G_C1.0_nodp", r"clipped at $C{=}1$"),
                    ("G_unclip_nodp", "unclipped")):
        rows = sorted([r for r in GNORM if r["config"] == tag],
                      key=lambda r: int(float(r["round"])))
        lines.append(r"\multicolumn{7}{l}{\itshape " + nm + r"} \\")
        for r in rows:
            lines.append(
                f"\\quad {int(float(r['round']))} & {f(r,'p50'):.4f} & "
                f"{f(r,'mean'):.3f} & {f(r,'p90'):.2f} & {f(r,'p99'):.2f} & "
                f"{f(r,'max'):.0f} & {100*f(r,'frac_above_C1.0'):.1f}\\% \\\\")
        if tag == "G_C1.0_nodp":
            lines.append(r"\addlinespace")
    w("tab_gradnorm.tex", r"""\begin{table}
  \caption{Per-example gradient-norm distribution, Edge-IIoTset, Adam
  $lr{=}10^{-2}$, non-private, 3 seeds, all ten clients, \textbf{100\%-data
  regime} (this measurement characterises the data and selects nothing, so it does
  not need the validation holdout; see Section~\ref{sec:regimes}). The
  distribution is heavy-tailed: at round 50 the median lies almost two orders of
  magnitude below the mean, so neither summary statistic locates the region the
  sweep favours.}
  \label{tab:gradnorm}
  \small
  \setlength{\tabcolsep}{3.4pt}
  \begin{tabular}{lrrrrrr}
    \toprule
    Round & median & mean & p90 & p99 & max & $>\!1$ \\
    \midrule
""" + "\n".join(lines) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


def tab_delta() -> None:
    if not DELTA:
        return
    lines = []
    for r in DELTA:
        lines.append(
            f"{int(f(r,'steps_per_round'))}$\\times${int(f(r,'rounds'))} & "
            f"{f(r,'epsilon_t_nominal_at_1e5'):g} & "
            f"{f(r,'noise_multiplier_z'):.3f} & "
            f"{f(r,'cum_eps_at_delta_1.000e-05'):.3f} & "
            f"{f(r,'cum_eps_at_delta_7.922e-06'):.3f} & "
            f"\\textbf{{{f(r,'cum_eps_at_delta_1.000e-06'):.3f}}} & "
            f"{f(r,'cum_eps_at_delta_1.000e-07'):.3f} \\\\")
    w("tab_delta.tex", r"""\begin{table}
  \caption{Cumulative $\epsilon$ at four values of $\delta$ for every training
  budget used here, recomputed exactly from each run's composed R\'enyi vector.
  Bold is the primary reported value. The noise multiplier $z$ was calibrated at
  $\delta{=}10^{-5}$ and is not recalibrated, so the $\epsilon_t$ column is
  nominal at that $\delta$.}
  \label{tab:delta}
  \small
  \setlength{\tabcolsep}{3.2pt}
  \begin{tabular}{lrrrrrr}
    \toprule
    Budget & $\epsilon_t$ & $z$ & $\delta{=}10^{-5}$ & $\delta{=}1/n$
      & $\delta{=}10^{-6}$ & $\delta{=}10^{-7}$ \\
    \midrule
""" + "\n".join(lines) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


import re

_NUM = r"[0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?"


def _sci(num: str) -> str:
    """Render a numeric literal as a MATH BODY (no dollars), fixing exponents.

    Result strings like `1e-2` were reaching the PDF as ``1e - 2`` inside math,
    with the exponent sign set as a binary minus. Anything with an exponent
    becomes proper scientific notation instead.
    """
    m = re.fullmatch(r"([0-9]*\.?[0-9]+)[eE]([+-]?)([0-9]+)", num)
    if not m:
        return num
    mant, sign, exp = m.groups()
    e = f"{'-' if sign == '-' else ''}{int(exp)}"
    return (f"10^{{{e}}}" if float(mant) == 1.0
            else f"{mant}{{\\times}}10^{{{e}}}")


def _eq(sym: str):
    """Build a substituter emitting `$sym{=}<number>$` with a tidy exponent."""
    return lambda m: f"${sym}{{=}}{_sci(m.group(1))}$"


# Order matters. These run BEFORE escaping and each must emit a self-contained,
# balanced math group -- an earlier version replaced only `eps_t=1.0` and left
# `eps_t=0.5` as `$\epsilon_t$=0.5`, printing the equals sign in text italics
# next to a maths epsilon.
_RE_SUB = [
    # NB: single backslash. These are used as f-string bodies now, not as
    # re.sub template strings, so `\\epsilon` would emit two backslashes.
    (re.compile(r"eps_t\s*=\s*(" + _NUM + ")"), _eq(r"\epsilon_t")),
    (re.compile(r"\beps\s*=\s*(" + _NUM + ")"), _eq(r"\epsilon")),
    (re.compile(r"\bdelta\s*=\s*(" + _NUM + ")"), _eq(r"\delta")),
    (re.compile(r"\bbeta2\s*=\s*(" + _NUM + ")"), _eq(r"\beta_2")),
    (re.compile(r"\bC\s*=\s*(" + _NUM + ")"), _eq("C")),
    (re.compile(r"\blr\s*=\s*(" + _NUM + ")"), _eq("lr")),
    (re.compile(r"\bd_z\b"), lambda m: "$d_z$"),
    # bare scientific-notation literals, e.g. a `1e-5` standing on its own.
    # `.` is excluded from the lookbehind so that the second half of a range
    # written `1e-3..1e-1` is not read as the mantissa `.1`, which produced
    # `$10^{-3}$.$.1{\times}10^{-1}$`.
    (re.compile(r"(?<![A-Za-z0-9${^_.])([0-9]*\.?[0-9]+[eE][+-]?[0-9]+)"
                r"(?![A-Za-z0-9}])"),
     lambda m: f"${_sci(m.group(1))}$"),
    # bare mathematical C, but not the C inside a word or an already-built $C{=}$
    (re.compile(r"(?<![A-Za-z${\\])C(?![A-Za-z}{=0-9])"), lambda m: "$C$"),
]
_SUB = [("RF -> MLP", r"RF $\to$ MLP"), ("->", r"$\to$"),
        ("<=", r"$\leq$"), (">=", r"$\geq$"), ("~", r"$\sim$")]
# Ranges are written `1e-3..1e-1` in the register. Normalise the `..` to an
# en dash BEFORE the numeric substitutions run, so the right-hand endpoint is
# not sitting behind a period -- which either made it parse as the mantissa
# `.1` or, once that was excluded, left it unformatted.
_PRE = [("..", "--")]
_ESC = {"_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#",
        "^": r"\textasciicircum{}", "<": r"$<$", ">": r"$>$",
        "\\": r"\textbackslash{}"}


def tex(s: str) -> str:
    for a, b in _PRE:
        s = s.replace(a, b)
    for rx, rep in _RE_SUB:
        s = rx.sub(rep, s)
    for a, b in _SUB:
        s = s.replace(a, b)
    # collapse `$..$$..$` produced by adjacent substitutions
    s = s.replace("$$", "")
    out, in_math = [], False
    for ch in s:
        if ch == "$":
            in_math = not in_math
            out.append(ch)
        elif not in_math and ch in _ESC:
            out.append(_ESC[ch])
        else:
            out.append(ch)
    if in_math:                      # never emit an unbalanced cell
        out.append("$")
    return "".join(out)


def cut(s: str, n: int, floor: int = 0) -> str:
    """Truncate already-escaped TeX at a word boundary WITHOUT splitting math.

    A naive slice produced `... at $C{\\dots` in an earlier build: the `$` opened
    math mode that the truncation then never closed, which raised "Missing $
    inserted", cascaded through the rest of the table, and silently dropped a
    whole float from the PDF. So: cut at a space, then if the result contains an
    odd number of `$` back off to just before the last one.
    """
    if len(s) <= n:
        return s
    k = s.rfind(" ", 0, n)
    t = s[:k if k > floor else n].rstrip(" ,;.")
    if t.count("$") % 2:
        t = t[:t.rfind("$")].rstrip(" ,;.")
    return t + r" [\dots]"


def cell(s: str) -> str:
    """Protect a table cell whose text begins with `[`.

    A row body starting with `[` directly after the preceding row's `\\\\` is
    read by LaTeX as the optional vertical-skip argument of `\\\\`, which fails
    with "Missing number, treated as zero" and "Illegal unit of measure".
    """
    return (r"{}" + s) if s.startswith("[") else s


def tab_register() -> None:
    """The constant register, emitted as TWO table* floats.

    As one float it was a full page tall, so no text could share its page: the
    tail of the appendix paragraph was pushed onto a page of its own and the
    table onto the page after that, producing a near-empty page and two overfull
    vboxes from the float pressure. Split at the DECIDED/INHERITED boundary,
    each float is about half a page, LaTeX can place them at the tops of pages
    that also carry text, and the queue drains.
    """
    if not REG:
        return
    order = {"DECIDED": 0, "INHERITED": 1, "EXTERNAL": 2}
    rows = sorted(REG, key=lambda r: (order.get(r["status"], 9), r["constant"]))

    def body(subset: List[Dict[str, str]], risk: bool) -> str:
        ncol = 4 if risk else 3
        lines, cur = [], None
        for r in subset:
            if r["status"] != cur:
                if cur is not None:
                    lines.append(r"\addlinespace")
                cur = r["status"]
                lines.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\itshape {cur}}} "
                             r"\\")
            basis = cut(tex(r["basis"]), 205, floor=140)
            rk = r.get("risk_score", "")
            mid = (f"{rk if rk not in ('', '0') else '---'} & " if risk else "")
            lines.append(f"\\texttt{{{tex(r['constant'])}}} & "
                         f"{tex(r['value'])} & {mid}{cell(basis)} \\\\")
        return "\n".join(lines)

    TAIL = r"""
    \bottomrule
  \end{tabular}
\end{table*}
"""
    dec = [r for r in rows if r["status"] == "DECIDED"]
    rest = [r for r in rows if r["status"] != "DECIDED"]

    # Part 1 has no Risk column: every DECIDED row scores blank, because risk was
    # only assigned to constants nobody had examined. A column of em dashes with
    # a caption explaining what it would have meant is worse than no column.
    w("tab_register.tex", r"""\begin{table*}
  \caption{Constant register, part 1 of 2: constants \textbf{decided} in this
  work, meaning swept or otherwise justified by evidence reported here, with the
  evidence named. Part 2 (Table~\ref{tab:register2}) lists the constants that
  were inherited unexamined or fixed externally, and carries the risk scores.}
  \label{tab:register}
  \scriptsize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{>{\raggedright\arraybackslash}p{0.150\textwidth}%
                  >{\raggedright\arraybackslash}p{0.175\textwidth}%
                  >{\raggedright\arraybackslash}p{0.545\textwidth}}
    \toprule
    Constant & Value & Basis: the evidence that decided it \\
    \midrule
""" + body(dec, risk=False) + TAIL)

    w("tab_register2.tex", r"""\begin{table*}
  \caption{Constant register, part 2 of 2: constants \textbf{inherited} from an
  earlier version of this pipeline and never questioned, and constants
  \textbf{external} to it, fixed by the dataset or by convention. These rows are
  not retroactively justified; they are recorded as unexamined. Risk is the
  plausibility that the value is materially wrong times the fraction of the paper
  that changes if it is, each on a one-to-five scale and assigned by judgement.
  Two of these constants have already proved consequential --- the clipping norm,
  carried at $1.0$ through four rebuilds, and the seed count.}
  \label{tab:register2}
  \scriptsize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{>{\raggedright\arraybackslash}p{0.150\textwidth}%
                  >{\raggedright\arraybackslash}p{0.170\textwidth}c%
                  >{\raggedright\arraybackslash}p{0.515\textwidth}}
    \toprule
    Constant & Value & Risk & Basis, or what changes if it is wrong \\
    \midrule
""" + body(rest, risk=True) + TAIL)


def tab_audit() -> None:
    if not AUDIT:
        return
    lines = []
    for r in AUDIT:
        if r.get("verdict") != "SURVIVES":
            continue
        # No truncation: the column is a wrapping p{} box, and an abbreviated
        # claim is not an auditable claim. `cell` guards the rows that start
        # with a bracketed [C=...] scope marker.
        d = cell(tex(r["description"]))
        lines.append(f"{d} & {f(r,'mean_diff'):+.4f} & {f(r,'cohen_dz'):+.2f} & "
                     f"{int(f(r,'n_pos'))}/{int(f(r,'n_seeds'))} & "
                     f"{f(r,'p_holm'):.4f} \\\\")
    w("tab_audit.tex", r"""\begin{table*}
  \caption{Every claim this paper asserts, with its paired test. Wilcoxon
  signed-rank, exact and two-sided, Holm-corrected across this family; $d_z$ is
  the paired effect size and ``signs'' counts seeds agreeing with the reported
  direction. A bracketed prefix states the clipping norm the comparison was run
  at, since Section~\ref{sec:optimizer} shows the optimizer comparison is not
  invariant to it. Comparisons the paper reports but does not assert carry
  uncorrected $p$-values and are excluded from this family.}
  \label{tab:audit}
  \small
  \setlength{\tabcolsep}{4pt}
  \begin{tabular}{>{\raggedright\arraybackslash}p{0.575\textwidth}rrcr}
    \toprule
    Asserted claim & $\Delta$ & $d_z$ & signs & Holm $p$ \\
    \midrule
""" + "\n".join(lines) + r"""
    \bottomrule
  \end{tabular}
\end{table*}
""")


_WORD = ["zero", "one", "two", "three", "four", "five", "six", "seven",
         "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen",
         "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]


def word(n: int) -> str:
    return _WORD[n] if 0 <= n < len(_WORD) else str(n)


def tab_constants() -> None:
    r"""Emit \newcommand definitions for every count the prose quotes.

    The body text said "twelve seeds", "573 runs" and "nine of nine
    comparisons". None of those came from the data: the seed set was ten at the
    time, the run census says a different number, and the family size is however
    many rows the audit table has. Numbers in prose drift silently because
    nothing recompiles them. So they are macros now, written here, and the paper
    inputs this file. Changing the seed set changes the prose.
    """
    nss = sorted({int(f(r, "n_seeds")) for r in SWEEP if r.get("n_seeds")})
    ns = nss[0] if nss else 0
    nfam = len([r for r in AUDIT if r.get("verdict") == "SURVIVES"])
    nsign = len([r for r in SIGN if r.get("family") == "sign_reversal"])
    floor = 2.0 ** (-(ns - 1)) if ns > 1 else 1.0
    nfammax = int(0.05 / floor) if floor > 0 else 0

    cen = (json.loads((V3 / "p4_run_census.json").read_text(encoding="utf-8"))
           if (V3 / "p4_run_census.json").exists() else {})
    nruns = cen.get("n_runs_touching_training_data", 0)
    ndp = cen.get("n_dp_runs", 0)

    sp = (json.loads((V3 / "p3_search_privacy_cost.json")
                     .read_text(encoding="utf-8"))
          if (V3 / "p3_search_privacy_cost.json").exists() else {})
    eps_search = (sp.get("search_eps_at_K_actual") or {}).get("1.0")
    eps_one = (sp.get("one_run_eps") or {}).get("1.0")

    body = [
        r"%% GENERATED by experiments/emit_paper_assets.py -- do not edit.",
        r"%% Every count the prose quotes is defined here so that it cannot",
        r"%% disagree with the tables, which are generated from the same data.",
        f"\\newcommand{{\\nsd}}{{{ns}}}",
        f"\\newcommand{{\\nsdw}}{{{word(ns)}}}",
        f"\\newcommand{{\\Nsdw}}{{{word(ns).capitalize()}}}",
        f"\\newcommand{{\\nfam}}{{{nfam}}}",
        f"\\newcommand{{\\nfamw}}{{{word(nfam)}}}",
        f"\\newcommand{{\\nsignfam}}{{{nsign}}}",
        f"\\newcommand{{\\nsignfamw}}{{{word(nsign)}}}",
        f"\\newcommand{{\\pfloor}}{{{floor:.5f}}}",
        f"\\newcommand{{\\nfammax}}{{{nfammax}}}",
        f"\\newcommand{{\\nruns}}{{{nruns:,}}}".replace(",", "{,}"),
        f"\\newcommand{{\\ndpruns}}{{{ndp}}}",
        (f"\\newcommand{{\\epssearch}}{{{eps_search:.2f}}}"
         if eps_search is not None else r"\newcommand{\epssearch}{??}"),
        (f"\\newcommand{{\\epsonerun}}{{{eps_one:.2f}}}"
         if eps_one is not None else r"\newcommand{\epsonerun}{??}"),
    ]
    w("generated_constants.tex", "\n".join(body) + "\n")
    print(f"          n_seeds={ns} family={nfam} signfam={nsign} "
          f"floor={floor:.5f} maxfam={nfammax} runs={nruns} dp={ndp}")


def preflight() -> None:
    """Fail loudly on empty input rather than emitting a table of em dashes.

    Motivated by a real defect: a '%f'-formatted epsilon column stopped matching
    a hard-coded '0.1' filter, so three of the four columns of the paper's main
    sweep table rendered as em dashes and two figures lost their private curves.
    Nothing raised. A missing series must be an error, not a blank.
    """
    bad: List[str] = []

    def need(cond: bool, what: str) -> None:
        if not cond:
            bad.append(what)

    need(len(SWEEP) > 0, "p3b_clipping_seeds10.csv is empty")
    for eps, lab, *_ in LEVELS:
        Cs, m, _ = sweep_series(eps)
        need(len(Cs) >= 5, f"sweep has {len(Cs)} points at {lab}, expected >=5")
        need(all(v == v for v in m), f"sweep has NaN macro-F1 at {lab}")
    need(len([r for r in SIGN if r.get("family") == "sign_reversal"]) >= 6,
         "p3b_signflip.csv has too few sign_reversal rows")
    need(len([r for r in AUDIT if r.get("verdict") == "SURVIVES"]) > 0,
         "p3b_claims_audit.csv has no SURVIVES rows")
    need(len(DELTA) > 0, "p3_delta_conversion.csv is empty")
    need(len(REG) > 0, "p3_constant_register.csv is empty")
    need(len(GNORM) > 0, "p2_5_gradient_norm_distribution.csv is empty")
    for tag in ("G_C1.0_nodp", "G_unclip_nodp"):
        need(any(r["config"] == tag for r in GNORM),
             f"gradient-norm CSV has no rows for {tag}")
    # every optimizer cell the tables render must resolve to real artifacts
    lv: List[Optional[float]] = [None, 0.1, 0.5, 1.0]
    specs = [(o, l, m, C, e)
             for o, l, m in (("adam", 0.01, 0.0), ("sgd", 0.5, 0.9),
                             ("sgd", 2.0, 0.9))
             for C in (8.0, 1.0) for e in lv]
    sds = common_seeds(specs + [(o, l, m, 1e9, None)
                                for o, l, m in (("adam", 0.01, 0.0),
                                                ("sgd", 0.5, 0.9),
                                                ("sgd", 2.0, 0.9))])
    need(len(sds) >= 10, f"only {len(sds)} seeds common to every optimizer cell")
    for s in specs:
        c = arm_cell(*s, seeds=sds)
        need(c["mean"] is not None or c["n_diverged"] == len(sds),
             f"optimizer cell {c['tag']} has no value and did not diverge")
    if bad:
        for b in bad:
            print(f"  PREFLIGHT FAIL: {b}")
        raise SystemExit("emit_paper_assets: input data incomplete; "
                         "refusing to write assets")
    print(f"preflight OK  ({len(sds)} seeds common to the optimizer cells)")


def main() -> None:
    preflight()
    print("figures:")
    fig_reversal(); fig_optimizer(); fig_gradnorms(); fig_perclass()
    print("tables:")
    tab_sweep(); tab_sign(); tab_optimizer(); tab_gradnorm()
    tab_delta(); tab_register(); tab_audit(); tab_constants()
    print(f"\nfigures -> {FIG}\ntables  -> {TAB}")


if __name__ == "__main__":
    main()
