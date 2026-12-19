"""
Generate every figure and LaTeX table for the v3 paper from the v3 result CSVs.

Nothing here computes a result: it only reads completed artifacts under
results/tables/v3/ and renders them. If a number appears in the paper, it appears
here, and it traces back to a run with a recorded seed and configuration.

Figures  -> results/figures/v3/*.pdf (and .png for quick viewing)
Tables   -> results/tables/v3/latex/*.tex

Figure sizing targets the ACM sigconf two-column layout: single-column figures
are 3.33in wide, full-width figures 7.0in. constrained_layout is used everywhere
so nothing overlaps, and tick/label font sizes are set explicitly rather than
inherited, because inherited sizes are what produce collisions after scaling.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
V3 = _ROOT / "results" / "tables" / "v3"
FIG = _ROOT / "results" / "figures" / "v3"
TEX = V3 / "latex"
FIG.mkdir(parents=True, exist_ok=True)
TEX.mkdir(parents=True, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.3,
    "lines.markersize": 3.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})

CLASSES = ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]
C_OK = "#1b6ca8"
C_WARN = "#d1495b"
C_OK2 = "#00798c"
C_ACC = "#edae49"
C_GREY = "#6c757d"


def load(name: str) -> List[Dict[str, str]]:
    with open(V3 / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def f(r: Dict[str, str], k: str, default: float = float("nan")) -> float:
    v = r.get(k, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def dec_rows(eps: str) -> List[Dict[str, str]]:
    """Decomposition rows for one eps level, sorted by C.

    The decomposition CSV stores epsilon_t with %.6f formatting ("1.000000"),
    so it must be matched numerically rather than by string equality.
    """
    tgt = float(eps)
    out = [r for r in dec if abs(f(r, "epsilon_t") - tgt) < 1e-9]
    return sorted(out, key=lambda r: f(r, "C"))


def save(fig, stem: str) -> None:
    fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{stem}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  figure {stem}.pdf")


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
sweep = load("p2_5_clipping_sweep.csv")
dec = load("p2_5_clipping_decomposition.csv")
gnorm = load("p2_5_gradient_norm_distribution.csv")
ladder = load("p2_5_attribution_ladder.csv")
cons = load("p2_consolidated.csv")
cen = load("p2_5_centralized_retuned.csv")
cenc = load("p2_5_centralized_closure.csv")

SW = {r["tag"]: r for r in sweep}
CO = {r["tag"]: r for r in cons}

LEVELS = [("", "NoDP", C_GREY, "o", "-"),
          ("1.0", r"$\epsilon_t=1.0$", C_OK, "s", "-"),
          ("0.5", r"$\epsilon_t=0.5$", C_OK2, "^", "-"),
          ("0.1", r"$\epsilon_t=0.1$", C_WARN, "v", "-")]


def sweep_series(eps: str):
    """(C values, macro-F1, sd) for one privacy level, sorted by C."""
    out = []
    for r in sweep:
        if r["tag"].startswith("R_"):
            continue
        if (r["epsilon_t"] or "") != eps:
            continue
        C = f(r, "C")
        if C > 1e8:
            continue
        out.append((C, f(r, "mf1_mean"), f(r, "mf1_std"),
                    f(r, "acc_mean"), f(r, "acc_std")))
    out.sort()
    return ([o[0] for o in out], [o[1] for o in out], [o[2] for o in out],
            [o[3] for o in out], [o[4] for o in out])


U_MF1 = f(SW["R_unclip_nodp"], "mf1_mean")
U_ACC = f(SW["R_unclip_nodp"], "acc_mean")


# ---------------------------------------------------------------------------
# Fig 1: the clipping-norm sweep and the bias/noise decomposition
# ---------------------------------------------------------------------------
def fig1() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.55), constrained_layout=True)

    a = ax[0]
    for eps, lab, col, mk, ls in LEVELS:
        Cs, mf, sd, _, _ = sweep_series(eps)
        a.errorbar(Cs, mf, yerr=sd, label=lab, color=col, marker=mk,
                   linestyle=ls, capsize=1.6, elinewidth=0.6)
        if Cs:
            i = int(np.argmax(mf))
            a.plot([Cs[i]], [mf[i]], marker="*", ms=9, color=col,
                   markeredgecolor="black", markeredgewidth=0.4, zorder=5)
    a.axhline(U_MF1, ls=":", lw=1.0, color="black")
    a.text(0.42, U_MF1 + 0.004, "unclipped (no DP guarantee)", fontsize=6.2,
           color="black", va="bottom")
    a.axvline(1.0, ls="--", lw=0.8, color=C_WARN, alpha=0.7)
    a.text(1.06, 0.487, "$C{=}1$ used in\nall prior work", fontsize=6.2,
           color=C_WARN, va="bottom")
    a.set_xscale("log", base=2)
    a.set_xticks([0.5, 1, 2, 4, 8, 16, 32])
    a.set_xticklabels(["0.5", "1", "2", "4", "8", "16", "32"])
    a.set_xlabel(r"clipping norm $C$")
    a.set_ylabel("macro-F1")
    a.set_title("(a) utility vs. clipping norm ($\\star$ = optimum)")
    a.legend(loc="lower right", ncol=2, columnspacing=0.9, handlelength=1.5)
    a.set_ylim(0.47, 0.80)

    b = ax[1]
    for eps, lab, col, mk, ls in LEVELS[1:]:
        rows = dec_rows(eps)
        Cs = [f(r, "C") for r in rows]
        tot = [f(r, "total_cost_mf1") for r in rows]
        b.plot(Cs, tot, color=col, marker=mk, linestyle=ls, label=lab)
        i = int(np.argmin(tot))
        b.plot([Cs[i]], [tot[i]], marker="*", ms=9, color=col,
               markeredgecolor="black", markeredgewidth=0.4, zorder=5)
    rows = dec_rows("1.0")
    Cs = [f(r, "C") for r in rows]
    b.plot(Cs, [f(r, "clipping_bias_cost_mf1") for r in rows], color="black",
           ls="--", marker="o", ms=2.8, label="clipping bias (all levels)")
    b.plot(Cs, [f(r, "noise_cost_mf1") for r in rows], color=C_OK, ls=":",
           marker="s", ms=2.8, label=r"noise only, $\epsilon_t{=}1.0$")
    b.set_xscale("log", base=2)
    b.set_xticks([0.5, 1, 2, 4, 8, 16])
    b.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
    b.set_xlabel(r"clipping norm $C$")
    b.set_ylabel("macro-F1 lost vs. unclipped")
    b.set_title("(b) cost decomposition ($\\star$ = minimum total)")
    b.legend(loc="upper center", ncol=2, columnspacing=0.9, handlelength=1.6)
    b.set_ylim(0, 0.34)
    save(fig, "fig1_clipping_sweep")


# ---------------------------------------------------------------------------
# Fig 2: per-example gradient-norm distribution over training
# ---------------------------------------------------------------------------
def fig2() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.65), constrained_layout=True)
    cfgs = [("G_C1.0_nodp", "clipped at $C{=}1$", 0),
            ("G_unclip_nodp", "unclipped", 1)]
    for tag, title, k in cfgs:
        a = ax[k]
        rows = sorted([r for r in gnorm if r["config"] == tag],
                      key=lambda r: int(float(r["round"])))
        rd = [int(float(r["round"])) for r in rows]
        a.fill_between(rd, [f(r, "p25") for r in rows],
                       [f(r, "p75") for r in rows], color=C_OK, alpha=0.18,
                       label="inter-quartile range")
        a.plot(rd, [f(r, "p50") for r in rows], color=C_OK, marker="o",
               label="median")
        a.plot(rd, [f(r, "mean") for r in rows], color=C_WARN, marker="s",
               label="mean")
        a.plot(rd, [f(r, "p99") for r in rows], color=C_GREY, marker="^",
               ls="--", label="p99")
        a.axhline(1.0, color="black", ls=":", lw=0.9)
        a.text(51, 1.12, "$C{=}1$", fontsize=6.3, ha="right")
        a.axhline(8.0, color=C_OK2, ls="-.", lw=0.9)
        a.text(51, 8.9, "$C{=}8$ (tuned)", fontsize=6.3, ha="right",
               color=C_OK2)
        a.set_yscale("log")
        a.set_ylim(0.004, 400)
        a.set_xlabel("federated round")
        if k == 0:
            a.set_ylabel("per-example gradient $\\ell_2$ norm")
        a.set_title(f"({'ab'[k]}) {title}")
    # shared legend below both panels: an in-axes legend sits on top of the
    # p99 curve and the C annotations in panel (a)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=4, handlelength=1.4,
               columnspacing=1.5, fontsize=7)
    save(fig, "fig2_gradient_norms")


# ---------------------------------------------------------------------------
# Fig 3: attribution ladder (waterfall)
# ---------------------------------------------------------------------------
def fig3() -> None:
    short = ["Centralized RF\n(100 trees)",
             "Centralized MLP\n(tuned, converged)",
             "Federated, unclipped\n10k steps",
             "Federated, unclipped\n1k steps",
             "Federated, $C{=}8$\n1k steps",
             "Federated, DP\n$\\epsilon_t{=}1.0$"]
    acc = [f(r, "accuracy") for r in ladder]
    mf1 = [f(r, "macro_f1") for r in ladder]
    y = np.arange(len(short))[::-1]
    fig, a = plt.subplots(figsize=(3.33, 3.15), constrained_layout=True)
    a.barh(y + 0.19, acc, height=0.36, color=C_OK, label="accuracy")
    a.barh(y - 0.19, mf1, height=0.36, color=C_ACC, label="macro-F1")
    for i, (av, mv) in enumerate(zip(acc, mf1)):
        a.text(av + 0.006, y[i] + 0.19, f"{av:.3f}", va="center", fontsize=6.2)
        a.text(mv + 0.006, y[i] - 0.19, f"{mv:.3f}", va="center", fontsize=6.2)
    for i in range(1, len(short)):
        d = acc[i] - acc[i - 1]
        a.annotate(f"{d:+.3f}", xy=(0.035, y[i] + 0.52), fontsize=6.0,
                   color=C_WARN, ha="left")
    a.set_yticks(y)
    a.set_yticklabels(short, fontsize=6.4)
    a.set_xlim(0, 1.08)
    a.set_xlabel("score on the held-out test set")
    a.set_title("Where the utility goes (3 seeds)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
             handlelength=1.4, columnspacing=1.4)
    a.grid(axis="y", alpha=0)
    save(fig, "fig3_attribution_ladder")


# ---------------------------------------------------------------------------
# Fig 4: the optimizer ranking inverts with the privacy budget
# ---------------------------------------------------------------------------
def fig4() -> None:
    cfg = [("Adam\n$lr{=}10^{-2}$", "A_adam_lr0.01", "C_adam_lr0.01_m0.0_eps",
            C_OK),
           ("SGD\n$lr{=}0.5$", "A_sgd_lr0.5_m0.9", "C_sgd_lr0.5_m0.9_eps",
            C_ACC),
           ("SGD\n$lr{=}2.0$", "A3_sgd_lr2.0_m0.9", "C2_sgd_lr2.0_m0.9_eps",
            C_WARN)]
    levels = ["NoDP", "1.0", "0.5", "0.1"]
    labels = ["NoDP", r"$\epsilon_t{=}1.0$", r"$\epsilon_t{=}0.5$",
              r"$\epsilon_t{=}0.1$"]
    x = np.arange(len(levels))
    w = 0.26
    fig, a = plt.subplots(figsize=(3.33, 2.35), constrained_layout=True)
    for k, (nm, ntag, dprefix, col) in enumerate(cfg):
        vals, errs = [], []
        for lv in levels:
            tag = ntag if lv == "NoDP" else f"{dprefix}{lv}"
            r = CO.get(tag)
            vals.append(f(r, "mf1_mean") if r else np.nan)
            errs.append(f(r, "mf1_std") if r else 0.0)
        a.bar(x + (k - 1) * w, vals, w, yerr=errs, color=col, label=nm,
              capsize=1.6, error_kw={"elinewidth": 0.6})
    # Mark a winner ONLY where the margin over the runner-up exceeds the
    # larger of the two seed standard deviations. Where it does not, the
    # column is labelled a tie -- marking a "best" inside seed noise would
    # overstate what 3 seeds can resolve.
    for k, lv in enumerate(levels):
        scored = []
        for j, c in enumerate(cfg):
            tag = c[1] if lv == "NoDP" else f"{c[2]}{lv}"
            r = CO.get(tag)
            if r is not None:
                scored.append((f(r, "mf1_mean"), f(r, "mf1_std"), j))
        scored.sort(reverse=True)
        (v1, s1, j1), (v2, s2, _) = scored[0], scored[1]
        if (v1 - v2) > max(s1, s2):
            a.text(k + (j1 - 1) * w, v1 + s1 + 0.016, "best", ha="center",
                   fontsize=5.8, color="black")
        else:
            a.text(k, v1 + s1 + 0.016, "tie", ha="center", fontsize=5.8,
                   color=C_GREY, style="italic")
    a.set_xticks(x)
    a.set_xticklabels(labels, fontsize=6.6)
    a.set_ylabel("macro-F1")
    a.set_ylim(0, 0.85)
    a.set_title("Optimizer ranking inverts with the budget")
    a.legend(loc="upper right", ncol=3, columnspacing=0.7, handlelength=1.1,
             fontsize=6.0)
    save(fig, "fig4_optimizer_inversion")


# ---------------------------------------------------------------------------
# Fig 5: rare-class recovery from tuning C
# ---------------------------------------------------------------------------
def fig5() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), constrained_layout=True)
    panels = [("", "(a) NoDP", 0), ("0.1", r"(b) $\epsilon_t=0.1$", 1)]
    cols = [C_OK, C_WARN, C_OK2, C_ACC, C_GREY]
    marks = ["o", "v", "s", "^", "D"]
    for eps, title, k in panels:
        a = ax[k]
        rows = sorted([r for r in sweep
                       if not r["tag"].startswith("R_")
                       and (r["epsilon_t"] or "") == eps
                       and f(r, "C") < 1e8],
                      key=lambda r: f(r, "C"))
        Cs = [f(r, "C") for r in rows]
        for i, c in enumerate(CLASSES):
            a.plot(Cs, [f(r, f"f1_{c}") for r in rows], color=cols[i],
                   marker=marks[i], label=c)
        if eps == "":
            a.axhline(f(SW["R_unclip_nodp"], "f1_MITM"), ls=":", lw=0.9,
                      color=C_WARN)
        a.axvline(1.0, ls="--", lw=0.8, color="black", alpha=0.45)
        a.set_xscale("log", base=2)
        a.set_xticks([0.5, 1, 2, 4, 8, 16] + ([32] if eps == "" else []))
        a.set_xticklabels(["0.5", "1", "2", "4", "8", "16"] +
                          (["32"] if eps == "" else []))
        a.set_xlabel(r"clipping norm $C$")
        if k == 0:
            a.set_ylabel("per-class F1")
        a.set_title(title)
        a.set_ylim(0, 1.0)
    # one shared legend below both panels: per-axes legends collide with the
    # MITM curve in panel (b), which is the curve the figure exists to show
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=5, handlelength=1.3,
               columnspacing=1.4, fontsize=7)
    save(fig, "fig5_per_class_vs_C")


# ---------------------------------------------------------------------------
# LaTeX tables
# ---------------------------------------------------------------------------
def w(name: str, body: str) -> None:
    (TEX / name).write_text(body, encoding="utf-8")
    print(f"  table  {name}")


# Free-text strings coming out of the result CSVs (stage names, attribution
# labels) contain characters that are not legal in LaTeX text mode -- notably
# the underscore in "eps_t". Render them properly rather than escaping them,
# so the table reads as mathematics where it should.
_TEX_SUBS = [
    ("eps_t=1.0", r"$\epsilon_t{=}1.0$"),
    ("eps_t", r"$\epsilon_t$"),
    ("C=16", r"$C{=}16$"),
    ("C=8", r"$C{=}8$"),
    ("C=1", r"$C{=}1$"),
    ("RF -> MLP", r"RF $\to$ MLP"),
    ("10k -> 1k steps", r"10k $\to$ 1k steps"),
    ("lr=3e-4", r"$lr{=}3\times10^{-4}$"),
    ("at the TUNED C", r"at the tuned $C$"),
]


# Characters that must be escaped outside math mode; ^ and ~ are the ones that produce
# "Missing $ inserted" rather than a visible glitch, so they matter most
_TEX_ESCAPE = {
    "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#",
    "^": r"\textasciicircum{}", "~": r"\textasciitilde{}",
    "<": r"$<$", ">": r"$>$", "\\": r"\textbackslash{}",
}


def texify(s: str) -> str:
    for a, b in _TEX_SUBS:
        s = s.replace(a, b)
    # Anything still carrying a raw special character would break text mode.
    # Math already inserted by _TEX_SUBS is skipped by tracking $ pairs.
    out = []
    in_math = False
    for ch in s:
        if ch == "$":
            in_math = not in_math
            out.append(ch)
        elif not in_math and ch in _TEX_ESCAPE:
            out.append(_TEX_ESCAPE[ch])
        else:
            out.append(ch)
    return "".join(out)


def tab_ladder() -> None:
    rows = []
    for r in ladder:
        da = r["d_accuracy"]
        dm = r["d_macro_f1"]
        das = "---" if da == "" else f"{float(da):+.4f}"
        dms = "---" if dm == "" else f"{float(dm):+.4f}"
        rows.append(f"{texify(r['stage'])} & {float(r['accuracy']):.4f} & {das} & "
                    f"{float(r['macro_f1']):.4f} & {dms} & "
                    f"{texify(r['attributable_to'])} \\\\")
    w("tab_ladder.tex", r"""\begin{table*}[t]
\caption{Where the utility goes. Each row is a completed configuration (3 seeds);
each $\Delta$ is the change from the row above. Both columns telescope exactly to
the final row. The largest single loss is the model class; clipping bias and
Gaussian noise are equal partners; federation itself costs almost nothing.}
\label{tab:ladder}
\small
\begin{tabular}{lccccl}
\toprule
Configuration & Accuracy & $\Delta$acc & Macro-F1 & $\Delta$F1 & Attributable to \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def tab_clip() -> None:
    Cs = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    lines = []
    for C in Cs:
        cells = []
        for eps in ["", "0.1", "0.5", "1.0"]:
            tag = f"S_C{C:g}_" + ("nodp" if eps == "" else f"eps{eps}")
            r = SW.get(tag)
            if r is None:
                cells.append("---")
                continue
            v, s = f(r, "mf1_mean"), f(r, "mf1_std")
            best = {"": 16.0, "0.1": 4.0, "0.5": 8.0, "1.0": 8.0}[eps]
            txt = f"{v:.4f}\\,$\\pm$\\,{s:.4f}"
            cells.append(f"\\textbf{{{txt}}}" if C == best else txt)
        mark = " $\\leftarrow$ prior work" if C == 1.0 else ""
        lines.append(f"{C:g}{mark} & " + " & ".join(cells) + r" \\")
    ru = SW["R_unclip_nodp"]
    lines.append(r"\midrule")
    lines.append(f"unclipped & {f(ru,'mf1_mean'):.4f}\\,$\\pm$\\,"
                 f"{f(ru,'mf1_std'):.4f} & \\multicolumn{{3}}{{c}}"
                 f"{{\\emph{{no privacy guarantee}}}} \\\\")
    # full-width float: five columns of "mean +/- sd" do not fit a 3.33in
    # column and silently collide with the neighbouring table if forced
    w("tab_clipping.tex", r"""\begin{table*}[t]
\caption{Macro-F1 versus clipping norm $C$ at four privacy levels (Adam
$lr{=}10^{-2}$, 1{,}000 steps, 3 seeds, mean\,$\pm$\,sample sd). Bold marks the
optimum in each column; every optimum is interior after boundary closure. The
optimum \emph{shrinks} as the budget tightens, and $C{=}1$ is optimal nowhere.}
\label{tab:clipping}
\small
\centering
\begin{tabular}{lcccc}
\toprule
$C$ & NoDP & $\epsilon_t{=}0.1$ & $\epsilon_t{=}0.5$ & $\epsilon_t{=}1.0$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def tab_decomp() -> None:
    lines = []
    for C in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        rows = {f"{f(r, 'epsilon_t'):g}": r for r in dec
                if abs(f(r, "C") - C) < 1e-9}
        if not rows:
            continue
        bias = f(rows["1"], "clipping_bias_cost_mf1")
        cells = [f"{bias:.4f}"]
        for eps in ["0.1", "0.5", "1"]:
            r = rows[eps]
            n = f(r, "noise_cost_mf1")
            t = f(r, "total_cost_mf1")
            cells.append(f"{n:.4f}")
            cells.append(f"{t:.4f}")
        lines.append(f"{C:g} & " + " & ".join(cells) + r" \\")
    w("tab_decomposition.tex", r"""\begin{table*}[t]
\caption{Clipping-bias cost and noise cost, separated (macro-F1 lost relative to
the unclipped non-private run, $0.7731$). Bias $=U-\mathrm{NoDP}(C)$, noise
$=\mathrm{NoDP}(C)-\mathrm{DP}(C,\epsilon_t)$, and the two sum exactly to the
total. Total cost is U-shaped in $C$ at every budget.}
\label{tab:decomp}
\small
\centering
\begin{tabular}{lccccccc}
\toprule
 & bias & \multicolumn{2}{c}{$\epsilon_t{=}0.1$}
 & \multicolumn{2}{c}{$\epsilon_t{=}0.5$}
 & \multicolumn{2}{c}{$\epsilon_t{=}1.0$} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}
$C$ & (all) & noise & total & noise & total & noise & total \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def tab_optimizer() -> None:
    order = [("Adam", "$10^{-2}$", "A_adam_lr0.01", "C_adam_lr0.01_m0.0_eps"),
             ("Adam", "$3\\!\\times\\!10^{-3}$", "A2_adam_lr0.003",
              "C2_adam_lr0.003_m0.0_eps"),
             ("Adam", "$10^{-3}$", "A_adam_lr0.001",
              "C_adam_lr0.001_m0.0_eps"),
             ("SGD", "$2.0$", "A3_sgd_lr2.0_m0.9", "C2_sgd_lr2.0_m0.9_eps"),
             ("SGD", "$0.5$", "A_sgd_lr0.5_m0.9", "C_sgd_lr0.5_m0.9_eps"),
             ("SGD", "$0.1$", "A_sgd_lr0.1_m0.9", "C_sgd_lr0.1_m0.9_eps")]
    best = {"NoDP": "A2_adam_lr0.003", "1.0": "C2_sgd_lr2.0_m0.9_eps1.0",
            "0.5": "C_sgd_lr0.5_m0.9_eps0.5",
            "0.1": "C_adam_lr0.01_m0.0_eps0.1"}
    lines = []
    for opt, lr, ntag, dpre in order:
        cells = []
        for lv in ["NoDP", "0.1", "0.5", "1.0"]:
            tag = ntag if lv == "NoDP" else f"{dpre}{lv}"
            r = CO.get(tag)
            if r is None:
                cells.append("---")
                continue
            txt = f"{f(r,'mf1_mean'):.4f}"
            cells.append(f"\\textbf{{{txt}}}" if best.get(lv) == tag else txt)
        lines.append(f"{opt} & {lr} & " + " & ".join(cells) + r" \\")
    w("tab_optimizer.tex", r"""\begin{table}[t]
\caption{Macro-F1 for the optimizer sweep at $C{=}1$, 1{,}000 steps, 3 seeds
(learning-rate grids closed to interior optima in both families). Bold marks the
best configuration in each column. Adam wins without privacy and at the tightest
budget; SGD wins in between. No configuration is best everywhere.}
\label{tab:optimizer}
\small
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{llcccc}
\toprule
Opt. & $lr$ & NoDP & $\epsilon_t{=}0.1$ & $\epsilon_t{=}0.5$ & $\epsilon_t{=}1.0$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def tab_gradnorm() -> None:
    lines = []
    for tag, nm in (("G_C1.0_nodp", "clipped, $C{=}1$"),
                    ("G_unclip_nodp", "unclipped")):
        rows = sorted([r for r in gnorm if r["config"] == tag],
                      key=lambda r: int(float(r["round"])))
        lines.append(r"\multicolumn{7}{l}{\emph{" + nm + r"}} \\")
        for r in rows:
            lines.append(
                f"\\quad {int(float(r['round']))} & {f(r,'p50'):.4f} & "
                f"{f(r,'mean'):.3f} & {f(r,'p90'):.2f} & {f(r,'p99'):.2f} & "
                f"{f(r,'max'):.0f} & {100*f(r,'frac_above_C1.0'):.1f}\\% \\\\")
        if tag == "G_C1.0_nodp":
            lines.append(r"\midrule")
    w("tab_gradnorm.tex", r"""\begin{table}[t]
\caption{Per-example gradient-norm distribution (Adam $lr{=}10^{-2}$, NoDP, 3
seeds, all 10 clients). The distribution is heavy-tailed: the median is two
orders of magnitude below the mean. Clipping at $C{=}1$ splits the population---
the median falls while the mean rises---whereas the unclipped run does not split.}
\label{tab:gradnorm}
\small
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{lccccc c}
\toprule
Round & median & mean & p90 & p99 & max & $>\!1$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def tab_centralized() -> None:
    keep = [("CEN_adam_lr0.03_b256_e80", "Adam $3\\!\\times\\!10^{-2}$", "39{,}520"),
            ("CEN_adam_lr0.01_b256_e80", "Adam $10^{-2}$ (federated optimum)",
             "39{,}520"),
            ("CEN_adam_lr0.001_b256_e80", "Adam $10^{-3}$", "39{,}520"),
            ("CEN_adam_lr0.0003_b256_e80", "Adam $3\\!\\times\\!10^{-4}$",
             "39{,}520")]
    D = {r["tag"]: r for r in cen}
    DC = {r["tag"]: r for r in cenc}
    lines = []
    for tag, nm, steps in keep:
        r = D[tag]
        lines.append(f"{nm} & {steps} & {f(r,'acc_mean'):.4f} & "
                     f"{f(r,'mf1_mean'):.4f} \\\\")
    r = D["CEN_adam_lr0.0003_b256_e160"]
    lines.append(f"Adam $3\\!\\times\\!10^{{-4}}$ & 79{{,}}040 & "
                 f"{f(r,'acc_mean'):.4f} & {f(r,'mf1_mean'):.4f} \\\\")
    r = DC["CEN_adam_lr0.0001_b256_e320"]
    lines.append(f"Adam $10^{{-4}}$ & 158{{,}}080 & {f(r,'acc_mean'):.4f} & "
                 f"{f(r,'mf1_mean'):.4f} \\\\")
    r = DC["CEN_adam_lr0.0003_b256_e320"]
    lines.append(f"\\textbf{{Adam $3\\!\\times\\!10^{{-4}}$}} & \\textbf{{158{{,}}080}} & "
                 f"\\textbf{{{f(r,'acc_mean'):.4f}}} & "
                 f"\\textbf{{{f(r,'mf1_mean'):.4f}}} \\\\")
    lines.append(r"\midrule")
    r = D["CEN_rf100"]
    lines.append(f"RandomForest, 100 trees & --- & {f(r,'acc_mean'):.4f} & "
                 f"{f(r,'mf1_mean'):.4f} \\\\")
    w("tab_centralized.tex", r"""\begin{table}[t]
\caption{Centralized ceiling, learning-rate grid closed to an interior optimum
(3 seeds, batch 256, dropout disabled to match the federated setting). The
centralized optimum ($3\times10^{-4}$) is $33\times$ smaller than the federated
optimum ($10^{-2}$), and the federated optimum is markedly worse centrally.}
\label{tab:centralized}
\small
\setlength{\tabcolsep}{3.8pt}
\begin{tabular}{lccc}
\toprule
Configuration & Steps & Accuracy & Macro-F1 \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def tab_delta() -> None:
    """Appendix: delta conversion. Primary reporting delta is 1e-6."""
    rows = load("p3_delta_conversion.csv")
    lines = []
    for r in rows:
        lines.append(
            f"{int(float(r['steps_per_round']))}$\\times${int(float(r['rounds']))} & "
            f"{float(r['epsilon_t_nominal_at_1e5']):g} & "
            f"{float(r['noise_multiplier_z']):.3f} & "
            f"{float(r['cum_eps_at_delta_1.000e-05']):.3f} & "
            f"{float(r['cum_eps_at_delta_7.922e-06']):.3f} & "
            f"\\textbf{{{float(r['cum_eps_at_delta_1.000e-06']):.3f}}} & "
            f"{float(r['cum_eps_at_delta_1.000e-07']):.3f} & "
            f"{float(r['inflation_1e5_to_1e6']):.3f} \\\\")
    w("tab_delta.tex", r"""\begin{table}[htbp]
\caption{Cumulative $\epsilon$ at four values of $\delta$, for every training
budget used in this paper. Recomputed exactly from each run's composed R\'enyi
vector: composition is $\delta$-independent, so no retraining is involved. Bold
is the primary reported value, $\delta=10^{-6}$, chosen because
$\delta=10^{-5}$ exceeds $1/n=7.92\times10^{-6}$ for this dataset. The noise
multiplier $z$ was calibrated at $\delta=10^{-5}$ and is \emph{not}
recalibrated, so the $\epsilon_t$ column is nominal at that $\delta$
(\S\ref{sec:delta}).}
\label{app:delta}
\small
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{lccccccc}
\toprule
budget & $\epsilon_t$ & $z$ & $\delta{=}10^{-5}$ & $\delta{=}1/n$
 & $\delta{=}10^{-6}$ & $\delta{=}10^{-7}$ & infl. \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


def tab_register() -> None:
    """Appendix: the constant register, INHERITED rows marked as such."""
    rows = load("p3_constant_register.csv")
    order = {"DECIDED": 0, "INHERITED": 1, "EXTERNAL": 2}
    rows.sort(key=lambda r: (order.get(r["status"], 9), r["constant"]))
    lines = []
    cur = None
    for r in rows:
        if r["status"] != cur:
            cur = r["status"]
            lines.append(r"\midrule \multicolumn{4}{l}{\textbf{" + cur +
                         r"}} \\ \midrule")
        basis = texify(r["basis"])
        if len(basis) > 235:
            # break at a word boundary; mid-word truncation reads as a defect
            cut = basis.rfind(" ", 0, 232)
            basis = basis[:cut if cut > 150 else 232].rstrip(" ,;.") + " [\\dots]"
        rk = r.get("risk_score", "")
        rks = rk if rk not in ("", "0") else "---"
        lines.append(f"\\texttt{{{texify(r['constant'])}}} & "
                     f"{texify(r['value'])} & {rks} & {basis} \\\\")
    w("tab_register.tex", r"""\begin{table*}[t]
\caption{Constant register: every fixed constant in the pipeline, marked
\textbf{DECIDED} (swept or justified by evidence in this work, artifact named),
\textbf{INHERITED} (carried from an earlier version, never questioned), or
\textbf{EXTERNAL} (fixed by the dataset or convention). The INHERITED rows are
marked as inherited rather than retroactively justified. Risk = plausibility that
the value is materially wrong $\times$ how much of the paper changes if it is,
each on 1--5, assigned by judgement. Two inherited values have already proved
consequential: the clipping norm, carried at $1.0$ through four rebuilds, and the
seed count.}
\label{app:register}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{p{0.17\textwidth}p{0.20\textwidth}cp{0.50\textwidth}}
\toprule
constant & value & risk & basis, or what changes if it is wrong \\
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")


def main() -> None:
    print("figures:")
    fig1(); fig2(); fig3(); fig4(); fig5()
    print("tables:")
    tab_ladder(); tab_clip(); tab_decomp(); tab_optimizer()
    tab_gradnorm(); tab_centralized(); tab_delta(); tab_register()
    print(f"\nfigures -> {FIG}")
    print(f"tables  -> {TEX}")


if __name__ == "__main__":
    main()







