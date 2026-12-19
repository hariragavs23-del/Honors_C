"""
Emit LaTeX tables from the v2 CSVs so the paper never transcribes a number by
hand. Writes .tex fragments to results/tables/v2/latex/ that the paper
\\input's. Re-run after report_v2.py whenever results change.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
V2 = ROOT / "results" / "tables" / "v2"
OUT = V2 / "latex"
OUT.mkdir(parents=True, exist_ok=True)


def rows(name):
    p = V2 / name
    return list(csv.DictReader(open(p))) if p.exists() else []


def w(name, text):
    (OUT / name).write_text(text, encoding="utf-8")
    print("wrote", OUT / name)


def f(x, nd=4):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def table3():
    r = rows("table3_v2.csv")
    if not r:
        return
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Edge-IIoTset privacy--utility under corrected DP-SGD FedAvg "
        r"(mean$\pm$std over 5 seeds, 50 rounds, $\delta=10^{-5}$). "
        r"Cumulative $\epsilon$ is the exact example-level R\'enyi-DP composition.}",
        r"\label{tab:main}",
        r"\begin{tabular}{lrrccc}", r"\toprule",
        r"Method & $\epsilon_t$ & Cum.\ $\epsilon$ & Accuracy & Macro-F1 & Weighted-F1 \\",
        r"\midrule",
    ]
    for x in r:
        et = x["epsilon_t"]
        etx = "--" if et == "" else f"{float(et):g}"
        name = x["row"].replace("_", r"\_")
        lines.append(
            f"{name} & {etx} & {f(x['cum_epsilon'],2)} & "
            f"{f(x['accuracy_mean'],4)}$\\pm${f(x['accuracy_std'],4)} & "
            f"{f(x['macro_f1_mean'],4)}$\\pm${f(x['macro_f1_std'],4)} & "
            f"{f(x['weighted_f1_mean'],4)}$\\pm${f(x['weighted_f1_std'],4)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("table3_main.tex", "\n".join(lines) + "\n")


def per_class():
    r = rows("per_class_v2.csv")
    if not r:
        return
    classes = ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Per-class F1 on Edge-IIoTset (mean over 5 seeds). MITM is the "
        r"rare class (244 of 31{,}563 test samples); it is the first casualty of "
        r"tight privacy.}",
        r"\label{tab:perclass}",
        r"\begin{tabular}{l" + "c" * len(classes) + "}", r"\toprule",
        "Method & " + " & ".join(classes) + r" \\", r"\midrule",
    ]
    for x in r:
        name = x["row"].replace("_", r"\_")
        cells = " & ".join(f(x[f"{c}_mean"], 3) for c in classes)
        lines.append(f"{name} & {cells} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("table_perclass.tex", "\n".join(lines) + "\n")


def matched_budget():
    r = rows("matched_budget_v2.csv")
    if not r:
        return
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Adaptive vs.\ static at a matched privacy budget ($B=2.0$, "
        r"Edge-IIoTset). Oracle schedules are hand-designed allocations; rule "
        r"policies are non-learned heuristics; DQN policies are learned.}",
        r"\label{tab:matched}",
        r"\begin{tabular}{llccr}", r"\toprule",
        r"Method & Type & Accuracy & Macro-F1 & Cum.\ $\epsilon$ \\", r"\midrule",
    ]
    for x in r:
        name = x["method"].replace("_", r"\_")
        lines.append(
            f"{name} & {x['type']} & "
            f"{f(x['accuracy_mean'],4)}$\\pm${f(x['accuracy_std'],4)} & "
            f"{f(x['macro_f1_mean'],4)}$\\pm${f(x['macro_f1_std'],4)} & "
            f"{f(x['cum_epsilon'],3)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("table_matched_budget.tex", "\n".join(lines) + "\n")


def cicids():
    r = rows("cicids_table_v2.csv")
    if not r:
        return
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Cross-dataset validation on CICIDS-2017 (mean$\pm$std over 3 "
        r"seeds, corrected pipeline, 78 features, 5 classes).}",
        r"\label{tab:cicids}",
        r"\begin{tabular}{lrcc}", r"\toprule",
        r"Method & Cum.\ $\epsilon$ & Accuracy & Macro-F1 \\", r"\midrule",
    ]
    for x in r:
        name = x["row"].replace("_", r"\_")
        lines.append(
            f"{name} & {f(x['cum_epsilon'],3)} & "
            f"{f(x['accuracy_mean'],4)}$\\pm${f(x['accuracy_std'],4)} & "
            f"{f(x['macro_f1_mean'],4)}$\\pm${f(x['macro_f1_std'],4)} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    w("table_cicids.tex", "\n".join(lines) + "\n")


def main():
    table3()
    per_class()
    matched_budget()
    cicids()


if __name__ == "__main__":
    main()
