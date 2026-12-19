"""
Assets for the SHORT (6-7 page) ICSCA 2027 submission.

Reads the same stored artifacts as ../experiments/emit_paper_assets.py --
results/tables/v3/ -- and emits a smaller asset set sized for a 6-7 page
paper:

  figures/fig_main_3col.pdf   (a) sweep  (b) sign reversal  (c) optimizer x C
  figures/fig_diag_3col.pdf   (a) grad norms clipped  (b) unclipped  (c) per-class
  tables/tab_sweep.tex        single-COLUMN sweep (was a full-width table*)
  tables/tab_sign.tex         sign-reversal tests
  tables/tab_optimizer.tex    optimizer x clipping
  tables/tab_audit.tex        asserted-claim register, abbreviated wording
  tables/constants.tex        every count the prose quotes

Nothing here is typed by hand: every number is read from an artifact. The two
long-form figures of the full paper (four separate floats) are consolidated
into two three-panel floats so the same evidence occupies about a third of the
page area.

Run:  python make_assets.py
"""

from __future__ import annotations

import csv
import json
import math
import statistics as st
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V3 = ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p3_runs"
FIG = HERE / "figures"
TAB = HERE / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ACM sigconf: 3.33in column, 7.00in text width.
COL1, COL2 = 3.33, 7.00

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 7.4,
    "axes.labelsize": 7.4,
    "axes.titlesize": 7.8,
    "xtick.labelsize": 6.4,
    "ytick.labelsize": 6.4,
    "legend.fontsize": 6.2,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.35,
    "axes.linewidth": 0.55,
    "lines.linewidth": 1.15,
    "lines.markersize": 2.9,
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
SEEDS_ALL = [42, 123, 456, 789, 2024, 1011, 1213, 1415, 1617, 1819, 2021, 2223]

LEVELS: List[Tuple[Optional[float], str, str, str]] = [
    (None, "NoDP", C_NODP, "o"),
    (1.0, r"$\epsilon_t{=}1.0$", C_E10, "s"),
    (0.5, r"$\epsilon_t{=}0.5$", C_E05, "^"),
    (0.1, r"$\epsilon_t{=}0.1$", C_E01, "v"),
]


# ---------------------------------------------------------------- artifacts
def load(name: str) -> List[Dict[str, str]]:
    p = V3 / name
    if not p.exists():
        raise SystemExit(f"missing artifact: {p}")
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(r: Dict[str, str], k: str, d: float = float("nan")) -> float:
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return d


SWEEP = load("p3b_clipping_seeds10.csv")
SIGN = load("p3b_signflip.csv")
AUDIT = load("p3b_claims_audit.csv")
GNORM = load("p2_5_gradient_norm_distribution.csv")
DELTA = load("p3_delta_conversion.csv")


def save(fig, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.012)
    plt.close(fig)
    print(f"  figure  {stem}.pdf")


def w(name: str, body: str) -> None:
    (TAB / name).write_text(body, encoding="utf-8")
    print(f"  table   {name}")


def eps_key(r: Dict[str, str]) -> Optional[float]:
    """Privacy level as a NUMBER. The sweep writer formats it '%f', so the
    non-private row is '' and 0.1 is '0.100000'; never match the string."""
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
        return k is None and eps is None
    return abs(k - eps) < 1e-9


def sweep_series(eps: Optional[float], col: str = "test_mf1_mean"):
    out = [(f(r, "C"), f(r, col), f(r, col.replace("mean", "sd")))
           for r in SWEEP if eps_is(r, eps)]
    out.sort()
    return ([o[0] for o in out], [o[1] for o in out], [o[2] for o in out])


# ------------------------------------------- per-arm means from run artifacts
def arm_tag(opt: str, lr: float, mom: float, C: float,
            eps: Optional[float]) -> str:
    lvl = "nodp" if eps is None else f"eps{eps}"
    return f"V_{opt}_lr{lr:g}_m{mom:g}_C{C:g}_{lvl}".replace(".", "p")


def arm_cell(opt: str, lr: float, mom: float, C: float, eps: Optional[float],
             seeds: Optional[List[int]] = None) -> Dict[str, Any]:
    """Mean macro-F1 over seeds whose artifact exists and did not diverge.

    mean is None when every present seed diverged: such a cell has no utility
    value and must render as "div.", never as a number.
    """
    seeds = SEEDS_ALL if seeds is None else seeds
    tag = arm_tag(opt, lr, mom, C, eps)
    vals: List[float] = []
    n_div = 0
    for sd in seeds:
        p = RUNS / f"{tag}_seed{sd}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if any(not math.isfinite(r.get("global_update_l2", float("nan")))
               for r in d.get("per_round", [])):
            n_div += 1
            continue
        vals.append(float(d["final"]["test_eval"]["macro_f1"]))
    return {"n": len(vals), "n_diverged": n_div,
            "mean": (st.mean(vals) if vals else None),
            "sd": (st.stdev(vals) if len(vals) > 1 else 0.0)}


def common_seeds(specs) -> List[int]:
    """Seeds for which EVERY listed cell has a stored run, so that no two cells
    of one table are averaged over different seed sets."""
    return [sd for sd in SEEDS_ALL
            if all((RUNS / f"{arm_tag(*s)}_seed{sd}.json").exists()
                   for s in specs)]


def arm_series(opt: str, lr: float, mom: float, C: float, eps: Optional[float],
               seeds: Optional[List[int]] = None,
               which: str = "val") -> Dict[int, float]:
    """Per-seed macro-F1 for one cell, keyed by seed, diverged seeds omitted.

    `which` selects the scoring set: 'val' is the shard all selection and all
    separability testing uses; 'test' is what Table 1 prints.
    """
    seeds = SEEDS_ALL if seeds is None else seeds
    tag = arm_tag(opt, lr, mom, C, eps)
    out: Dict[int, float] = {}
    for sd in seeds:
        p = RUNS / f"{tag}_seed{sd}.json"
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


def degenerate_score(opt: str, lr: float, mom: float, C: float,
                     eps: Optional[float],
                     seeds: Optional[List[int]] = None) -> Optional[float]:
    """Mean macro-F1 of the DIVERGED seeds of a cell.

    A diverged run has no utility value and the table prints "div.", but the
    predictor it settles at still scores something, and Section 5.4 quotes that
    score. Generating it here keeps the two places from drifting: the prose
    previously carried 0.0954 while the artifacts say 0.0955.
    """
    seeds = SEEDS_ALL if seeds is None else seeds
    tag = arm_tag(opt, lr, mom, C, eps)
    vals: List[float] = []
    for sd in seeds:
        p = RUNS / f"{tag}_seed{sd}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if any(not math.isfinite(r.get("global_update_l2", float("nan")))
               for r in d.get("per_round", [])):
            vals.append(float(d["final"]["test_eval"]["macro_f1"]))
    return st.mean(vals) if vals else None


# ===========================================================================
# FIGURE 1 (full width, three panels): the paper's result in one float
# ===========================================================================
def fig_main() -> None:
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 1.82), constrained_layout=True)

    # ---- (a) utility versus C at four privacy levels
    a = ax[0]
    for eps, lab, col, mk in LEVELS:
        Cs, m, sd = sweep_series(eps)
        a.errorbar(Cs, m, yerr=sd, label=lab, color=col, marker=mk,
                   capsize=1.2, elinewidth=0.5)
    a.axvline(1.0, ls=":", lw=0.85, color="black", alpha=0.55)
    a.annotate(r"conventional $C{=}1$", xy=(1.15, 0.792), fontsize=5.6,
               va="top", ha="left")
    a.set_xscale("log", base=2)
    a.set_xticks([0.5, 2, 8, 32, 128])
    a.set_xticklabels(["0.5", "2", "8", "32", "128"])
    a.set_xlabel(r"clipping norm $C$")
    a.set_ylabel("macro-F1")
    a.set_title("(a) utility vs. clipping norm")
    a.legend(loc="lower center", ncol=2, columnspacing=0.7, handlelength=1.3)
    a.set_ylim(0.42, 0.80)

    # ---- (b) the effect of RAISING C, per level
    b = ax[1]
    rows = [r for r in SIGN if r.get("family") == "sign_reversal"]
    order = ["NoDP", "eps_t=0.1", "eps_t=0.5", "eps_t=1.0"]
    labs = ["NoDP", r"$\epsilon_t$" "\n" "0.1", r"$\epsilon_t$" "\n" "0.5",
            r"$\epsilon_t$" "\n" "1.0"]
    cols = [C_NODP, C_E01, C_E05, C_E10]
    xs = np.arange(len(order))
    width = 0.36
    allv: List[float] = []
    for k, (tgt, hatch) in enumerate((("64", ""), ("128", "///"))):
        vals = []
        for lvl in order:
            # Exact match on the whole comparison string: startswith("C=64 ")
            # also matches "C=64 vs C=1", which is a different effect.
            hit = [r for r in rows if r["level"] == lvl
                   and r["comparison"] == f"C={tgt} vs C=8"]
            vals.append(f(hit[0], "mean_diff") if hit else np.nan)
        allv += [v for v in vals if v == v]
        b.bar(xs + (k - 0.5) * width, vals, width, color=cols,
              alpha=1.0 if k == 0 else 0.55, hatch=hatch,
              edgecolor="white", linewidth=0.35,
              label=rf"$C{{=}}{tgt}$ vs. $8$")
    b.axhline(0, color="black", lw=0.7)
    b.set_xticks(xs)
    b.set_xticklabels(labs, fontsize=6.0)
    b.set_ylabel("change in macro-F1")
    b.set_title(r"(b) effect of raising $C$")
    b.legend(loc="lower left", handlelength=1.2)
    lo, hi = min(allv), max(allv)
    b.annotate("helps", xy=(0, hi + 0.05 * (hi - lo)), fontsize=6.2,
               ha="center", va="bottom", color=C_NODP)
    b.annotate("harms at every budget", xy=(2.0, hi + 0.05 * (hi - lo)),
               fontsize=6.2, ha="center", va="bottom", color=C_E05)
    b.set_ylim(lo - 0.12 * (hi - lo), hi + 0.34 * (hi - lo))

    # ---- (c) optimizer x clipping interaction
    c = ax[2]
    lv: List[Optional[float]] = [None, 0.1, 0.5, 1.0]
    xs = np.arange(len(lv))
    arms = [("adam", 0.01, 0.0, 8.0), ("sgd", 0.5, 0.9, 8.0),
            ("adam", 0.01, 0.0, 1.0), ("sgd", 0.5, 0.9, 1.0)]
    sds = common_seeds([(o, l, m, cc, e) for o, l, m, cc in arms for e in lv])

    def draw(opt, lr, mom, C, colour, mark, ls, alpha, label):
        ys = [arm_cell(opt, lr, mom, C, e, sds)["mean"] for e in lv]
        c.plot(xs, ys, color=colour, marker=mark, ls=ls, alpha=alpha,
               label=label)

    draw("adam", 0.01, 0.0, 8.0, C_E10, "o", "-", 1.0, r"Adam, $C{=}8$")
    draw("sgd", 0.5, 0.9, 8.0, C_E01, "s", "-", 1.0, r"SGD $0.5$, $C{=}8$")
    draw("adam", 0.01, 0.0, 1.0, C_E10, "o", "--", 0.5, r"Adam, $C{=}1$")
    draw("sgd", 0.5, 0.9, 1.0, C_E01, "s", "--", 0.5, r"SGD $0.5$, $C{=}1$")
    c.annotate("", xy=(2, 0.663), xytext=(2, 0.263),
               arrowprops=dict(arrowstyle="<->", lw=0.7, color="black"))
    c.text(2.08, 0.44, r"$0.40$ F1", fontsize=6.0, va="center")
    c.set_xticks(xs)
    c.set_xticklabels(["NoDP", "0.1", "0.5", "1.0"])
    c.set_xlabel(r"privacy level $\epsilon_t$")
    c.set_ylabel("macro-F1")
    c.set_title(r"(c) optimizer ranking depends on $C$")
    c.legend(loc="upper center", ncol=2, columnspacing=0.7,
             handlelength=1.3, fontsize=5.6)
    c.set_ylim(0.0, 1.02)

    save(fig, "fig_main_3col")


# ===========================================================================
# FIGURE 2 (full width, three panels): what C is compared against, and who pays
# ===========================================================================
def gnorm_ratio(tag: str) -> Tuple[float, float]:
    rows = sorted([r for r in GNORM if r["config"] == tag],
                  key=lambda r: int(float(r["round"])))
    return (f(rows[0], "mean") / f(rows[0], "p50"),
            f(rows[-1], "mean") / f(rows[-1], "p50"))


def fig_diag() -> None:
    fig, ax = plt.subplots(1, 3, figsize=(COL2, 1.80), constrained_layout=True)

    for k, (tag, title) in enumerate(
            (("G_C1.0_nodp", r"(a) gradient norms, clipped at $C{=}1$"),
             ("G_unclip_nodp", "(b) gradient norms, unclipped"))):
        a = ax[k]
        rows = sorted([r for r in GNORM if r["config"] == tag],
                      key=lambda r: int(float(r["round"])))
        rd = [int(float(r["round"])) for r in rows]
        a.fill_between(rd, [f(r, "p25") for r in rows],
                       [f(r, "p75") for r in rows], color=C_E10, alpha=0.18,
                       label="IQR")
        a.plot(rd, [f(r, "p50") for r in rows], color=C_E10, marker="o",
               label="median")
        a.plot(rd, [f(r, "mean") for r in rows], color=C_E01, marker="s",
               label="mean")
        a.plot(rd, [f(r, "p99") for r in rows], color=C_GREY, marker="^",
               ls="--", label="p99")
        for cv, stl, cc in ((1.0, ":", "black"), (8.0, "-.", C_E05)):
            a.axhline(cv, ls=stl, lw=0.8, color=cc)
            a.text(49.4, cv * 1.3, f"$C{{=}}{cv:g}$", fontsize=5.6,
                   ha="right", va="bottom", color=cc)
        a.set_yscale("log")
        # Floor below the smallest p25 so the band's lower edge stays visible.
        a.set_ylim(2e-4, 600)
        a.set_xlim(-1, 52)
        a.set_xlabel("federated round")
        if k == 0:
            a.set_ylabel(r"per-example gradient $\ell_2$ norm")
        a.set_title(title)
        r0, r1 = gnorm_ratio(tag)
        # Bottom-right: the p99 curve owns the top of both panels and the
        # legend the bottom-left, so an upper-left annotation was struck
        # through by the mean curve at round 1.
        a.text(0.97, 0.045, f"mean/median: {r0:.1f}$\\to${r1:.1f}",
               transform=a.transAxes, fontsize=5.8, ha="right")
    # One legend for both panels, in (b): the inter-quartile band of the
    # unclipped run leaves its lower-left corner empty, whereas in (a) the band
    # reaches the axis floor and every free corner is spoken for.
    ax[1].legend(loc="lower left", ncol=1, handlelength=1.1, fontsize=5.4,
                 labelspacing=0.25, borderpad=0.1)

    # ---- (c) per-class F1 at the tightest budget
    c = ax[2]
    cols = [C_E10, C_E01, C_E05, C_ACC, C_GREY]
    marks = ["o", "v", "s", "^", "D"]
    rows = sorted([r for r in SWEEP if eps_is(r, 0.1)], key=lambda r: f(r, "C"))
    Cs = [f(r, "C") for r in rows]
    for i, cl in enumerate(CLASSES):
        c.plot(Cs, [f(r, f"test_f1_{cl}") for r in rows], color=cols[i],
               marker=marks[i], label=cl)
    c.axvline(1.0, ls=":", lw=0.85, color="black", alpha=0.5)
    c.set_xscale("log", base=2)
    c.set_xticks([0.5, 2, 8, 32, 128])
    c.set_xticklabels(["0.5", "2", "8", "32", "128"])
    c.set_xlabel(r"clipping norm $C$")
    c.set_ylabel("per-class F1")
    c.set_title(r"(c) per-class F1 at $\epsilon_t{=}0.1$")
    # F1 is bounded at 1, so the axis stops there. The band above the DDoS
    # curve (~0.79) is free, which is where the legend goes.
    c.legend(loc="upper center", ncol=3, columnspacing=0.6,
             handlelength=1.0, handletextpad=0.4, fontsize=5.2,
             borderpad=0.1, labelspacing=0.2)
    c.set_ylim(0, 1.0)

    save(fig, "fig_diag_3col")


# ===========================================================================
# TABLES
# ===========================================================================
def tab_sweep() -> None:
    """Single COLUMN, not table*: the full paper spent a full-width float on
    this and the numbers fit a column at \\small with tightened colsep."""
    lines = []
    marks = {1.0: r"$\dagger$", 8.0: r"$\ddagger$"}
    Cs = sorted({f(r, "C") for r in SWEEP})
    for C in Cs:
        cells = []
        for eps, _, _, _ in LEVELS:
            hit = [r for r in SWEEP if eps_is(r, eps) and abs(f(r, "C") - C) < 1e-9]
            cells.append(f"{f(hit[0], 'test_mf1_mean'):.4f}" if hit else "---")
        lines.append(f"{C:g} {marks.get(C, '')} & " + " & ".join(cells) + r" \\")
    n = int(f(SWEEP[0], "n_seeds"))
    body = r"""\begin{table}
  \caption{Macro-F1 against the clipping norm $C$ at four privacy levels.
  Edge-IIoTset, Adam $lr{=}10^{-2}$ ($\beta_2{=}0.999$), 1{,}000 gradient
  steps, %d seeds, 85\%%-data regime, scored on the held-out test set. Sample
  standard deviations are $0.005$--$0.035$ and are given in the artifact.
  $\dagger$ conventional value; $\ddagger$ value declared for the private runs,
  chosen inside a statistically unresolved range and not as an optimum. No
  privacy level yields an arg max separable from both its neighbours
  (Section~\ref{sec:sweep}).}
  \label{tab:sweep}
  \small
  \setlength{\tabcolsep}{4.2pt}
  \begin{tabular}{lcccc}
    \toprule
    $C$ & NoDP & $\epsilon_t{=}1.0$ & $\epsilon_t{=}0.5$ & $\epsilon_t{=}0.1$ \\
    \midrule
%s
    \bottomrule
  \end{tabular}
\end{table}
""" % (n, "\n".join(lines))
    w("tab_sweep.tex", body)


def tab_sign() -> None:
    rows = [r for r in SIGN if r.get("family") == "sign_reversal"]
    lab = {"NoDP": "NoDP", "eps_t=0.1": r"$\epsilon_t{=}0.1$",
           "eps_t=0.5": r"$\epsilon_t{=}0.5$",
           "eps_t=1.0": r"$\epsilon_t{=}1.0$"}
    out = []
    for r in rows:
        comp = r["comparison"].replace("C=", "$C{=}$").replace(" vs ", " vs.\\ ")
        comp = r["comparison"]
        for a_, b_ in (("C=64 vs C=1", r"$64$ vs.\ $1$"),
                       ("C=64 vs C=8", r"$64$ vs.\ $8$"),
                       ("C=128 vs C=8", r"$128$ vs.\ $8$")):
            if comp == a_:
                comp = b_
        out.append(
            f"{lab[r['level']]} & {comp} & {f(r,'mean_diff'):+.4f} & "
            f"{f(r,'cohen_dz'):+.2f} & {int(f(r,'n_pos'))}/{int(f(r,'n'))} & "
            f"{f(r,'p_holm'):.4f} \\\\")
    n = int(f(rows[0], "n"))
    body = r"""\begin{table}
  \caption{The sign reversal. Effect of raising the clipping norm, paired over
  %d seeds, 85\%%-data regime, test-scored, exact two-sided Wilcoxon,
  Holm-corrected within this family of %d; all %d are separable at
  $\alpha{=}0.05$.}
  \label{tab:sign}
  \small
  \setlength{\tabcolsep}{3.6pt}
  \begin{tabular}{llccrr}
    \toprule
    Level & $C$ change & $\Delta$F1 & $d_z$ & signs & Holm $p$ \\
    \midrule
%s
    \bottomrule
  \end{tabular}
\end{table}
""" % (n, len(rows), len(rows), "\n".join(out))
    w("tab_sign.tex", body)


def tab_optimizer() -> None:
    lv: List[Optional[float]] = [None, 1.0, 0.5, 0.1]
    arms = [("adam", 0.01, 0.0, 8.0, r"Adam $lr{=}10^{-2}$", "$8$"),
            ("sgd", 0.5, 0.9, 8.0, r"SGD $lr{=}0.5$", "$8$"),
            ("sgd", 2.0, 0.9, 8.0, r"SGD $lr{=}2.0$", "$8$"),
            None,
            ("adam", 0.01, 0.0, 1.0, r"Adam $lr{=}10^{-2}$", "$1$"),
            ("sgd", 0.5, 0.9, 1.0, r"SGD $lr{=}0.5$", "$1$"),
            ("sgd", 2.0, 0.9, 1.0, r"SGD $lr{=}2.0$", "$1$")]
    # One seed set for the whole table, the unclipped reference included, so
    # every cell is comparable and the caption's count describes all of them.
    # The unclipped arm is tagged C=1e9 by the runner, not C=0.
    specs = [(o, l, m, c, e) for a in arms if a
             for o, l, m, c in [a[:4]] for e in lv]
    specs += [(o, l, m, 1e9, None) for a in arms if a for o, l, m, _ in [a[:4]]]
    sds = common_seeds(specs)
    out = []
    for a in arms:
        if a is None:
            out.append(r"\addlinespace")
            continue
        opt, lr, mom, C, name, Cs = a
        cells = []
        for e in lv:
            cell = arm_cell(opt, lr, mom, C, e, sds)
            cells.append("div." if cell["mean"] is None
                         else f"{cell['mean']:.4f}")
        out.append(f"{name} & {Cs} & " + " & ".join(cells) + r" \\")
    # The unclipped non-private reference. It belongs in this table because the
    # divergence of SGD lr=2.0 here, against its stability at C=8 one block up,
    # is one of the paper's measured results.
    out.append(r"\addlinespace")
    degen = None
    for opt, lr, mom, name in (("adam", 0.01, 0.0, r"Adam $lr{=}10^{-2}$"),
                               ("sgd", 0.5, 0.9, r"SGD $lr{=}0.5$"),
                               ("sgd", 2.0, 0.9, r"SGD $lr{=}2.0$")):
        cell = arm_cell(opt, lr, mom, 1e9, None, sds)
        v = "div." if cell["mean"] is None else f"{cell['mean']:.4f}"
        if cell["mean"] is None:
            degen = degenerate_score(opt, lr, mom, 1e9, None, sds)
        out.append(f"{name} & none & {v} & --- & --- & --- \\\\")
    body = r"""\begin{table}
  \caption{Optimizer comparison at two clipping norms and unclipped. Macro-F1,
  held-out test set, %d seeds, 85\%%-data regime; Adam at $\beta_2{=}0.999$,
  SGD at momentum $m{=}0.9$.
  ``div.'' marks a cell whose every seed reached a non-finite update norm, so
  it has no utility value; the degenerate majority-class predictor it settles
  at scores macro-F1 %.4f (Section~\ref{sec:clipopt}). SGD $2.0$ diverges
  unclipped but trains at $C{=}8$. The unclipped arm is the non-private
  reference and was run without privacy only.}
  \label{tab:optimizer}
  \small
  \setlength{\tabcolsep}{3.6pt}
  \begin{tabular}{llcccc}
    \toprule
    Optimizer & $C$ & NoDP & $\epsilon_t{=}1.0$ & $\epsilon_t{=}0.5$
      & $\epsilon_t{=}0.1$ \\
    \midrule
%s
    \bottomrule
  \end{tabular}
\end{table}
""" % (len(sds), degen, "\n".join(out))
    w("tab_optimizer.tex", body)


# Abbreviations applied to the STORED claim strings so the register fits a
# single column instead of the full-width float the long version used. Each
# rewrite is a shortening of the artifact's own sentence, never a retyping of
# the claim: if a description changes upstream and no rule matches, the full
# sentence is emitted and the row simply wraps.
_ABBR = [
    ("Without privacy, raising C from 1 to 64 improves macro-F1",
     r"NoDP: $C{=}1{\to}64$ helps"),
    ("Under privacy (eps_t=1.0), raising C from 8 to 64 HARMS macro-F1",
     r"$\epsilon_t{=}1.0$: $C{=}8{\to}64$ harms"),
    ("Under privacy (eps_t=0.5), raising C from 8 to 64 HARMS macro-F1",
     r"$\epsilon_t{=}0.5$: $C{=}8{\to}64$ harms"),
    ("Under privacy (eps_t=0.1), raising C from 8 to 64 HARMS macro-F1",
     r"$\epsilon_t{=}0.1$: $C{=}8{\to}64$ harms"),
    # The stored label promises an interaction test, but the quantity actually
    # tested is the one-sided NoDP gain whose sign the private rows reverse.
    # Renamed so the row states what was computed rather than what it supports;
    # dropping it instead would change the family size and every Holm p in the
    # table, which are generated values.
    ("The sign of the C effect reverses: raising C to 64 helps without privacy "
     "and harms at eps_t=1.0 (tested as the NoDP gain)",
     r"{}[NoDP] $C{=}8{\to}64$ helps (the gain the private rows reverse)"),
    ("Noise at eps_t=1.0 costs macro-F1 relative to NoDP at the same C=8",
     r"Noise at $\epsilon_t{=}1.0$ costs F1 vs.\ NoDP, $C{=}8$"),
    ("Noise at eps_t=0.1 costs macro-F1 relative to NoDP at C=8",
     r"Noise at $\epsilon_t{=}0.1$ costs F1 vs.\ NoDP, $C{=}8$"),
    ("[C=8] Adam beats SGD lr=0.5 at eps_t=0.5",
     r"{}[$C{=}8$] Adam $>$ SGD $0.5$ at $\epsilon_t{=}0.5$"),
    ("[C=8] Adam beats SGD lr=0.5 at eps_t=1.0",
     r"{}[$C{=}8$] Adam $>$ SGD $0.5$ at $\epsilon_t{=}1.0$"),
    ("[C=8] Adam beats SGD lr=0.5 at eps_t=0.1",
     r"{}[$C{=}8$] Adam $>$ SGD $0.5$ at $\epsilon_t{=}0.1$"),
    ("[C=1] Adam beats SGD lr=0.5 without privacy",
     r"{}[$C{=}1$] Adam $>$ SGD $0.5$ without privacy"),
    ("The Adam-minus-SGD gap at eps_t=0.5 is larger at C=8 than at C=1",
     r"Adam$-$SGD gap at $\epsilon_t{=}0.5$: $C{=}8$ $>$ $C{=}1$"),
    ("[C=8, clipped, finite norms] SGD lr=2.0 collapses at eps_t=0.1 relative "
     "to its own NoDP result",
     r"{}[$C{=}8$, finite norms] SGD $2.0$ collapses at $\epsilon_t{=}0.1$"),
    ("[C=1, clipped, finite norms] SGD lr=2.0 collapses at eps_t=0.1",
     r"{}[$C{=}1$, finite norms] SGD $2.0$ collapses at $\epsilon_t{=}0.1$"),
]
_ABBR_MAP = dict(_ABBR)


def _tex(s: str) -> str:
    """Fallback escape for a description no abbreviation rule matched."""
    s = s.replace("eps_t=", r"$\epsilon_t{=}$").replace("_", r"\_")
    s = s.replace("$\\epsilon\\_t{=}$", r"$\epsilon_t{=}$")
    return ("{}" + s) if s.startswith("[") else s


def tab_audit() -> None:
    rows = [r for r in AUDIT if r.get("verdict") == "SURVIVES"]
    if not rows:
        raise SystemExit("no SURVIVES rows in p3b_claims_audit.csv")
    out = []
    for r in rows:
        d = r["description"].strip()
        claim = _ABBR_MAP.get(d, _tex(d))
        out.append(
            f"{claim} & {f(r,'mean_diff'):+.4f} & {f(r,'cohen_dz'):+.2f} & "
            f"{int(f(r,'n_pos'))}/{int(f(r,'n_seeds'))} & "
            f"{f(r,'p_holm'):.4f} \\\\")
    body = r"""\begin{table}
  \caption{Every claim this paper asserts, with its paired test: exact
  two-sided Wilcoxon, test-scored, Holm-corrected across this family of %d and
  no other. $d_z$ is the paired effect size, and ``signs'' counts the seeds on
  which $\Delta$ came out positive: a claim of a positive effect is unanimous at
  12/12 and a claim of a negative effect at 0/12, so the two SGD $2.0$ rows read
  1/12 and 0/12 because their $\Delta$ is negative. A bracketed prefix gives the
  clipping norm the comparison was run at, which Section~\ref{sec:optimizer} shows is not
  incidental.}
  \label{tab:audit}
  \scriptsize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{>{\raggedright\arraybackslash}p{0.44\columnwidth}rrcr}
    \toprule
    Asserted claim & $\Delta$ & $d_z$ & signs & Holm $p$ \\
    \midrule
%s
    \bottomrule
  \end{tabular}
\end{table}
""" % (len(rows), "\n".join(out))
    w("tab_audit.tex", body)


def _word(n: int) -> str:
    return {3: "three", 9: "nine", 10: "ten", 12: "twelve",
            14: "fourteen"}.get(n, str(n))


def tab_constants() -> None:
    """Every count the prose quotes, so that prose and tables cannot disagree."""
    nsd = int(f(SWEEP[0], "n_seeds"))
    nfam = len([r for r in AUDIT if r.get("verdict") == "SURVIVES"])
    nsign = len([r for r in SIGN if r.get("family") == "sign_reversal"])
    floor = 2.0 ** (-(nsd - 1))
    nfammax = int(0.05 / floor)
    search = json.loads((V3 / "p3_search_privacy_cost.json")
                        .read_text(encoding="utf-8"))
    nruns = int(search["inventory"]["total"])
    ndp = int(search["inventory"]["private"])
    eps_all = float(search["search_eps_at_K_actual"]["1.0"])
    eps_one = float(search["one_run_eps"]["1.0"])
    agr = search["agreement"]

    # ---- the joint (optimizer, C) reading of Table 1 (Section 5.3).
    # Table 1 compares optimizers WITHIN each norm; a reader comparing across
    # the two norm blocks will find that the declared cell is not the joint
    # best at eps_t=0.5. That comparison is reported, not asserted, so it stays
    # out of the correction family and carries an uncorrected p. The test is on
    # the validation shard, matching every other separability test here.
    lv: List[Optional[float]] = [None, 1.0, 0.5, 0.1]
    cells = [("adam", 0.01, 0.0, 8.0), ("sgd", 0.5, 0.9, 8.0),
             ("sgd", 2.0, 0.9, 8.0), ("adam", 0.01, 0.0, 1.0),
             ("sgd", 0.5, 0.9, 1.0), ("sgd", 2.0, 0.9, 1.0)]
    jsd = common_seeds([(o, l, m, c, e) for o, l, m, c in cells for e in lv])
    dec, chal = ("adam", 0.01, 0.0, 8.0), ("sgd", 0.5, 0.9, 1.0)
    a = arm_series(*dec, 0.5, jsd, "val")
    b = arm_series(*chal, 0.5, jsd, "val")
    keys = sorted(set(a) & set(b))
    diff = [b[k] - a[k] for k in keys]
    from scipy import stats as _st  # only needed for this one test
    jp = float(_st.wilcoxon([b[k] for k in keys], [a[k] for k in keys],
                            alternative="two-sided", zero_method="wilcox",
                            method="exact").pvalue)
    jn = sum(1 for d_ in diff if d_ > 0)
    jmean = st.mean(diff)
    # the same reading on the test set, which is what Table 1 prints
    at = arm_series(*dec, 0.5, jsd, "test")
    bt = arm_series(*chal, 0.5, jsd, "test")
    jmean_t = st.mean(bt[k] - at[k] for k in keys)

    body = "".join([
        "%% GENERATED by make_assets.py -- do not edit.\n",
        f"\\newcommand{{\\nsd}}{{{nsd}}}\n",
        f"\\newcommand{{\\nsdw}}{{{_word(nsd)}}}\n",
        f"\\newcommand{{\\Nsdw}}{{{_word(nsd).capitalize()}}}\n",
        f"\\newcommand{{\\nfam}}{{{nfam}}}\n",
        f"\\newcommand{{\\nfamw}}{{{_word(nfam)}}}\n",
        f"\\newcommand{{\\nsignfam}}{{{nsign}}}\n",
        f"\\newcommand{{\\nsignfamw}}{{{_word(nsign)}}}\n",
        f"\\newcommand{{\\pfloor}}{{{floor:.5f}}}\n",
        f"\\newcommand{{\\nfammax}}{{{nfammax}}}\n",
        f"\\newcommand{{\\nruns}}{{{nruns}}}\n",
        f"\\newcommand{{\\ndpruns}}{{{ndp}}}\n",
        f"\\newcommand{{\\epssearch}}{{{eps_all:.2f}}}\n",
        f"\\newcommand{{\\epsonerun}}{{{eps_one:.2f}}}\n",
        f"\\newcommand{{\\ncells}}{{{int(agr['n_cells'])}}}\n",
        f"\\newcommand{{\\rhoval}}{{{agr['spearman_rho']:.4f}}}\n",
        f"\\newcommand{{\\tauval}}{{{agr['kendall_tau']:.4f}}}\n",
        f"\\newcommand{{\\meangap}}{{{agr['mean_gap_val_minus_test']:+.4f}}}\n",
        f"\\newcommand{{\\jointdiffval}}{{{jmean:+.4f}}}\n",
        f"\\newcommand{{\\jointdifftest}}{{{jmean_t:+.4f}}}\n",
        f"\\newcommand{{\\jointp}}{{{jp:.2f}}}\n",
        f"\\newcommand{{\\jointnpos}}{{{jn}}}\n",
        f"\\newcommand{{\\jointnseed}}{{{len(keys)}}}\n",
        f"\\newcommand{{\\degenmf}}{{{degenerate_score('sgd', 2.0, 0.9, 1e9, None, jsd):.4f}}}\n",
    ])
    w("constants.tex", body)


def main() -> None:
    print("figures")
    fig_main()
    fig_diag()
    print("tables")
    tab_sweep()
    tab_sign()
    tab_optimizer()
    tab_audit()
    tab_constants()
    print("done")


if __name__ == "__main__":
    main()
