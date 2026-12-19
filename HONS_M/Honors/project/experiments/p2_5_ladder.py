"""
P2.5: assemble the revised attribution ladder from the completed artifacts.

Every rung is read from a results CSV written by a completed run; nothing is
typed in by hand. The ladder must telescope exactly in both metrics, which is
checked and asserted here so the report cannot contain an arithmetic slip.

Outputs: results/tables/v3/p2_5_attribution_ladder.csv
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
V3 = _ROOT / "results" / "tables" / "v3"


def load(name: str) -> List[Dict[str, str]]:
    return list(csv.DictReader(open(V3 / name, encoding="utf-8")))


def main() -> None:
    sweep = {r["tag"]: r for r in load("p2_5_clipping_sweep.csv")}
    cen = {r["tag"]: r for r in load("p2_5_centralized_retuned.csv")}
    cenc = {r["tag"]: r for r in load("p2_5_centralized_closure.csv")}
    cons = {r["tag"]: r for r in load("p2_consolidated.csv")}

    def sw(tag: str):
        r = sweep[tag]
        return float(r["acc_mean"]), float(r["mf1_mean"])

    def co(tag: str):
        r = cons[tag]
        return float(r["acc_mean"]), float(r["mf1_mean"])

    rungs = [
        ("Centralized RandomForest (100 trees, full pool)",
         float(cen["CEN_rf100"]["acc_mean"]), float(cen["CEN_rf100"]["mf1_mean"]),
         "ceiling"),
        ("Centralized MLP, tuned + converged (lr=3e-4, 158k steps)",
         float(cenc["CEN_adam_lr0.0003_b256_e320"]["acc_mean"]),
         float(cenc["CEN_adam_lr0.0003_b256_e320"]["mf1_mean"]),
         "model class (RF -> MLP)"),
        ("Federated NoDP, unclipped, 10,000 steps",
         *co("D_noclip_adam_lr0.01_m0.0_s100_r100"),
         "federation itself"),
        ("Federated NoDP, unclipped, 1,000 steps",
         *sw("R_unclip_nodp"),
         "training budget (10k -> 1k steps)"),
        ("Federated NoDP, clipped at tuned C=8, 1,000 steps",
         *sw("S_C8_nodp"),
         "clipping bias at the TUNED C"),
        ("Federated DP, C=8, eps_t=1.0, 1,000 steps",
         *sw("S_C8_eps1.0"),
         "Gaussian noise at eps_t=1.0"),
    ]

    print("=" * 96)
    print("REVISED ATTRIBUTION LADDER (P2.5)")
    print("=" * 96)
    print(f"{'stage':<56}{'acc':>9}{'d_acc':>9}{'mF1':>9}{'d_mF1':>9}")
    rows: List[Dict[str, Any]] = []
    prev = None
    sa = sm = 0.0
    for name, a, m, why in rungs:
        if prev is None:
            print(f"{name:<56}{a:>9.4f}{'':>9}{m:>9.4f}{'':>9}")
            rows.append({"stage": name, "accuracy": a, "d_accuracy": "",
                         "macro_f1": m, "d_macro_f1": "", "attributable_to": why})
        else:
            da, dm = a - prev[0], m - prev[1]
            sa += da; sm += dm
            print(f"{name:<56}{a:>9.4f}{da:>+9.4f}{m:>9.4f}{dm:>+9.4f}   {why}")
            rows.append({"stage": name, "accuracy": a, "d_accuracy": da,
                         "macro_f1": m, "d_macro_f1": dm, "attributable_to": why})
        prev = (a, m)

    exp_a = rungs[-1][1] - rungs[0][1]
    exp_m = rungs[-1][2] - rungs[0][2]
    print(f"\nsum of deltas : acc {sa:+.6f}  mF1 {sm:+.6f}")
    print(f"end - start   : acc {exp_a:+.6f}  mF1 {exp_m:+.6f}")
    assert abs(sa - exp_a) < 1e-9, "accuracy ladder does not telescope"
    assert abs(sm - exp_m) < 1e-9, "macro-F1 ladder does not telescope"
    print("ladder telescopes exactly in both metrics: OK")

    # side notes: the cost of leaving C at 1.0, and the corrected bias:noise ratio
    a1, m1 = sw("S_C1_nodp")
    a8, m8 = sw("S_C8_nodp")
    au, mu = sw("R_unclip_nodp")
    ad1, md1 = sw("S_C1_eps1.0")
    ad8, md8 = sw("S_C8_eps1.0")
    print("\n--- cost of leaving C at 1.0 (1,000 steps) ---")
    print(f"NoDP        C=1 {m1:.4f} vs C=8 {m8:.4f}  -> {m8-m1:+.4f} mF1, "
          f"{a8-a1:+.4f} acc")
    print(f"eps_t=1.0   C=1 {md1:.4f} vs C=8 {md8:.4f}  -> {md8-md1:+.4f} mF1, "
          f"{ad8-ad1:+.4f} acc")
    print("\n--- bias vs noise, measured CONSISTENTLY at 1,000 steps, Adam lr=0.01 ---")
    for C, (an, mn), (ad, md) in ((1.0, (a1, m1), (ad1, md1)),
                                  (8.0, (a8, m8), (ad8, md8))):
        bias_m, noise_m = mu - mn, mn - md
        bias_a, noise_a = au - an, an - ad
        print(f"C={C:<4g} mF1: bias {bias_m:.4f}  noise {noise_m:.4f}  "
              f"ratio noise/bias {noise_m/bias_m:.2f}   |   "
              f"acc: bias {bias_a:.4f}  noise {noise_a:.4f}  "
              f"ratio {noise_a/bias_a:.2f}")

    with open(V3 / "p2_5_attribution_ladder.csv", "w", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["stage", "accuracy", "d_accuracy",
                                           "macro_f1", "d_macro_f1",
                                           "attributable_to"])
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                        for k, v in r.items()})
    print(f"\nwrote {V3 / 'p2_5_attribution_ladder.csv'}")


if __name__ == "__main__":
    main()
