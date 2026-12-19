"""
Consolidate every P2 run (P2 stages A-D, P2b grid closure, P2c family-best DP)
into one table, computed directly from the per-run artifacts in
results/tables/v3/p2_runs/ so that nothing in the report is transcribed by hand.

Outputs: results/tables/v3/p2_consolidated.csv
         results/tables/v3/p2_consolidated.json
"""

from __future__ import annotations

import glob
import json
import math
import statistics as st
import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p2_runs"

CLASSES = ["DDoS", "MITM", "Malware", "Normal", "Reconnaissance"]


def main() -> None:
    by_tag: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for p in glob.glob(str(RUNS / "*.json")):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        by_tag.setdefault(d["config"]["name"], {})[d["seed"]] = d

    rows: List[Dict[str, Any]] = []
    for tag, seeds in sorted(by_tag.items()):
        rs = [seeds[s] for s in sorted(seeds)]
        fin = [r["final"] for r in rs]
        cfg = rs[0]["config"]
        m = rs[0].get("meta", {})
        nan_div = any(not math.isfinite(x["global_update_l2"])
                      for r in rs for x in r["per_round"])
        # a run can complete without NaN and still be destroyed: flag the
        # functional failure mode separately (>=2 classes at F1 ~ 0)
        dead = st.mean([sum(1 for c in CLASSES if f["per_class_f1"][c] < 0.01)
                        for f in fin])
        row = {
            "tag": tag,
            "stage": tag.split("_")[0],
            "optimizer": cfg["optimizer"],
            "lr": cfg["lr"],
            "momentum": cfg["momentum"],
            "steps_per_round": rs[0]["steps_per_round"],
            "rounds": cfg["n_rounds"],
            "total_steps": rs[0]["steps_per_round"] * cfg["n_rounds"],
            "use_dp": cfg["use_dp"],
            "epsilon_t": cfg["epsilon_t"],
            "clip_enabled": cfg.get("clip_enabled", True),
            "n_seeds": len(rs),
            "acc_mean": st.mean([f["accuracy"] for f in fin]),
            "acc_std": (st.stdev([f["accuracy"] for f in fin])
                        if len(rs) > 1 else 0.0),
            "mf1_mean": st.mean([f["macro_f1"] for f in fin]),
            "mf1_std": (st.stdev([f["macro_f1"] for f in fin])
                        if len(rs) > 1 else 0.0),
            "wf1_mean": st.mean([f["weighted_f1"] for f in fin]),
            "cum_eps": st.mean([f["cumulative_epsilon"] for f in fin]),
            "clip_frac": st.mean([f["mean_frac_clipped"] for f in fin]),
            "noise_to_signal": st.mean([f["mean_noise_to_signal"] for f in fin]),
            "grad_norm": st.mean([f["mean_per_example_grad_norm"] for f in fin]),
            "client_loss": st.mean([f["mean_client_loss"] for f in fin]),
            "nan_diverged": nan_div,
            "dead_classes": dead,
            "wall_s": st.mean([r["wallclock_seconds"] for r in rs]),
            "per_seed_mf1": [round(f["macro_f1"], 4) for f in fin],
        }
        for c in CLASSES:
            row[f"f1_{c}"] = st.mean([f["per_class_f1"][c] for f in fin])
        rows.append(row)

    cols = list(rows[0].keys())
    out = [",".join(cols)]
    for r in rows:
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                vals.append(f"{v:.6f}")
            elif isinstance(v, list):
                vals.append('"' + " ".join(str(x) for x in v) + '"')
            else:
                vals.append(str(v))
        out.append(",".join(vals))
    (V3 / "p2_consolidated.csv").write_text("\n".join(out) + "\n",
                                            encoding="utf-8")
    (V3 / "p2_consolidated.json").write_text(json.dumps(rows, indent=1),
                                             encoding="utf-8")
    print(f"wrote {V3 / 'p2_consolidated.csv'}  ({len(rows)} configs)")

    def show(title: str, pred) -> None:
        print(f"\n{title}")
        print(f"{'config':<36}{'steps':>7}{'eps_t':>7}{'cumEps':>8}"
              f"{'acc':>9}{'mF1':>9}{'+/-':>8}{'dead':>6}{'sec':>7}")
        for r in sorted([x for x in rows if pred(x)],
                        key=lambda z: -z["mf1_mean"]):
            e = "" if r["epsilon_t"] is None else f"{r['epsilon_t']}"
            print(f"{r['tag']:<36}{r['total_steps']:>7}{e:>7}"
                  f"{r['cum_eps']:>8.3f}{r['acc_mean']:>9.4f}"
                  f"{r['mf1_mean']:>9.4f}{r['mf1_std']:>8.4f}"
                  f"{r['dead_classes']:>6.1f}{r['wall_s']:>7.0f}")

    show("=== NoDP, 1000 steps (optimizer/lr sweep, grids closed) ===",
         lambda r: not r["use_dp"] and r["total_steps"] == 1000
         and r["clip_enabled"])
    show("=== NoDP, budget axis ===",
         lambda r: not r["use_dp"] and r["total_steps"] > 1000
         and r["clip_enabled"])
    show("=== NoDP, clipping disabled ===",
         lambda r: not r["clip_enabled"])
    show("=== DP, 1000 steps ===", lambda r: r["use_dp"])


if __name__ == "__main__":
    main()
