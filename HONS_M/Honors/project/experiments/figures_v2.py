"""
Publication figures for the corrected (v2) experiments.

Reads artifacts under results/tables/v2/ and writes PNG + PDF to
results/figures/v2/. Robust to partial results: a figure whose inputs are
missing is skipped with a note.
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 11,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
})

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "results" / "tables" / "v2"
FIG = ROOT / "results" / "figures" / "v2"
FIG.mkdir(parents=True, exist_ok=True)
EDGE_CLASSES = ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]
SEEDS = [42, 123, 456, 789, 2024]


def load(p): 
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def static_runs():
    out: Dict[str, List[dict]] = {}
    for p in sorted(V2.glob("v2_Static_*_seed*.json")):
        d = load(p)
        if d and d.get("final"):
            out.setdefault(d["config"]["name"], []).append(d)
    for tag in ("NoDP", "NoDP-E5"):
        for p in sorted(V2.glob(f"v2_{tag}_seed*.json")):
            d = load(p)
            if d and d.get("final"):
                out.setdefault(tag, []).append(d)
    return out


def eps_of(n):
    m = re.match(r"Static-([0-9.]+)$", n)
    return float(m.group(1)) if m else None


def fig_privacy_utility(edge):
    pts = []
    for n, runs in edge.items():
        e = eps_of(n)
        if e is None:
            continue
        fin = [r["final"] for r in runs]
        pts.append((
            float(np.mean([f["cumulative_epsilon"] for f in fin])),
            float(np.mean([f["accuracy"] for f in fin])),
            float(np.std([f["accuracy"] for f in fin])),
            float(np.mean([f["macro_f1"] for f in fin])),
            float(np.std([f["macro_f1"] for f in fin])),
        ))
    if not pts:
        return
    pts.sort()
    cum, acc, accs, mf, mfs = map(np.array, zip(*pts))
    nod = edge.get("NoDP")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.errorbar(cum, acc, yerr=accs, marker="o", capsize=3, label="Accuracy", color="#1f77b4")
    ax.errorbar(cum, mf, yerr=mfs, marker="s", capsize=3, label="Macro-F1", color="#d62728")
    if nod:
        na = float(np.mean([r["final"]["accuracy"] for r in nod]))
        nm = float(np.mean([r["final"]["macro_f1"] for r in nod]))
        ax.axhline(na, ls="--", color="#1f77b4", alpha=0.6, label=f"NoDP acc ({na:.3f})")
        ax.axhline(nm, ls="--", color="#d62728", alpha=0.6, label=f"NoDP macro-F1 ({nm:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative privacy cost  (epsilon, delta=1e-5, log scale)")
    ax.set_ylabel("Test performance")
    ax.set_title("Privacy-utility trade-off (Edge-IIoTset, DP-SGD FedAvg)")
    ax.legend(fontsize=9, loc="lower right")
    save(fig, "fig1_privacy_utility")


def fig_per_class(edge):
    rows = []
    for n, runs in edge.items():
        e = eps_of(n)
        if e is None:
            continue
        fin = [r["final"] for r in runs]
        rows.append((e, {c: float(np.mean([f["per_class_f1"][c] for f in fin]))
                         for c in EDGE_CLASSES},
                     float(np.mean([f["cumulative_epsilon"] for f in fin]))))
    if not rows:
        return
    rows.sort()
    cum = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = plt.cm.viridis(np.linspace(0, 0.9, len(EDGE_CLASSES)))
    for c, col in zip(EDGE_CLASSES, colors):
        ax.plot(cum, [r[1][c] for r in rows], marker="o", label=c, color=col)
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative privacy cost (epsilon, log scale)")
    ax.set_ylabel("Per-class F1")
    ax.set_title("Rare-class cost of privacy (MITM = 0.77% of test set)")
    ax.legend(fontsize=9)
    save(fig, "fig2_per_class_f1")


def fig_trajectories():
    # accuracy trajectories for schedules that isolate allocation timing
    names = {
        "const-0_1": "constant eps=0.1",
        "front-15x0_5": "front-loaded (spend early)",
        "back-15x0_5": "back-loaded (spend late)",
        "spread-15x0_5": "spread evenly",
    }
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    plotted = False
    for key, label in names.items():
        traces = []
        for sd in SEEDS:
            d = load(V2 / f"v2_sched_{key}_seed{sd}.json")
            if d:
                traces.append([x["accuracy"] for x in d["per_round"]])
        if not traces:
            continue
        arr = np.array(traces)
        m = arr.mean(0)
        ax.plot(range(1, len(m) + 1), m, marker=".", label=label)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Budget allocation timing at matched cost (eps~1.97, B=2.0)")
    ax.legend(fontsize=9, loc="lower right")
    save(fig, "fig3_allocation_timing")


def fig_matched_budget():
    d = load(V2 / "matched_budget_v2.csv")  # not json; read csv
    csv = V2 / "matched_budget_v2.csv"
    if not csv.exists():
        return
    import csv as _csv
    rows = list(_csv.DictReader(open(csv)))
    if not rows:
        return
    # keep a clean subset for readability
    order = []
    for r in rows:
        order.append((r["method"], float(r["accuracy_mean"]), float(r["accuracy_std"]),
                      r["type"]))
    order.sort(key=lambda z: z[1])
    labels = [o[0].replace("Oracle:", "sched:").replace(
        " (action masking)", "+mask") for o in order]
    vals = [o[1] for o in order]
    errs = [o[2] for o in order]
    typ = [o[3] for o in order]
    cmap = {"static": "#7f7f7f", "oracle": "#2ca02c", "rule": "#ff7f0e", "learned": "#1f77b4"}
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(range(len(vals)), vals, xerr=errs, capsize=2,
            color=[cmap.get(t, "#333") for t in typ])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Test accuracy")
    ax.set_title(f"Adaptive vs static at matched budget (B=2.0)")
    ax.set_xlim(0.4, 0.78)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cmap.values()]
    ax.legend(handles, cmap.keys(), fontsize=8, loc="lower right")
    save(fig, "fig4_matched_budget")


def fig_dqn_eq5_failure():
    files = sorted(V2.glob("v2_DQN_Adaptive_b2_seed*.json"))
    runs = [load(p) for p in files]
    runs = [r for r in runs if r and "action_histogram" in r]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    A = [0.1, 0.5, 1.0, 2.0, 5.0]
    width = 0.15
    x = np.arange(len(A))
    for i, r in enumerate(runs):
        h = r["action_histogram"]
        counts = [h.get(str(a), 0) for a in A]
        ax.bar(x + (i - len(runs) / 2) * width, counts, width,
               label=f"seed {r.get('seed','?')} (acc {r['final_accuracy']:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"eps={a}" for a in A])
    ax.set_xlabel("Action (per-round epsilon)")
    ax.set_ylabel("Rounds chosen (of 50)")
    ax.set_title("DQN under paper Eq.5 reward: degenerate per-seed policies")
    ax.legend(fontsize=8)
    save(fig, "fig5_dqn_eq5_failure")


def fig_cicids():
    cic: Dict[str, List[dict]] = {}
    for p in sorted(V2.glob("v2_cicids_*_seed*.json")):
        d = load(p)
        if d and d.get("final"):
            cic.setdefault(d["config"]["name"], []).append(d)
    pts = []
    nod = None
    for n, runs in cic.items():
        fin = [r["final"] for r in runs]
        am = float(np.mean([f["accuracy"] for f in fin]))
        mm = float(np.mean([f["macro_f1"] for f in fin]))
        cm = float(np.mean([f["cumulative_epsilon"] for f in fin]))
        if "NoDP" in n:
            nod = (am, mm)
        else:
            m = re.search(r"([0-9.]+)$", n)
            pts.append((cm, am, mm))
    if not pts:
        return
    pts.sort()
    cum, acc, mf = map(np.array, zip(*pts))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(cum, acc, marker="o", label="Accuracy", color="#1f77b4")
    ax.plot(cum, mf, marker="s", label="Macro-F1", color="#d62728")
    if nod:
        ax.axhline(nod[0], ls="--", color="#1f77b4", alpha=0.6, label=f"NoDP acc ({nod[0]:.3f})")
        ax.axhline(nod[1], ls="--", color="#d62728", alpha=0.6, label=f"NoDP macro-F1 ({nod[1]:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("Cumulative privacy cost (epsilon, log scale)")
    ax.set_ylabel("Test performance")
    ax.set_title("Privacy-utility trade-off (CICIDS-2017)")
    ax.legend(fontsize=9, loc="lower right")
    save(fig, "fig6_cicids_privacy_utility")


def main():
    edge = static_runs()
    if edge:
        fig_privacy_utility(edge)
        fig_per_class(edge)
    fig_trajectories()
    fig_matched_budget()
    fig_dqn_eq5_failure()
    fig_cicids()
    print("figures in", FIG)


if __name__ == "__main__":
    main()
