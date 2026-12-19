"""
Count the federated training runs this paper rests on, from the artifacts.

Why this exists
---------------
The paper carried the sentence "Across this study 573 runs touched the training
data". That number was not traceable to anything: no script computed it, no
artifact recorded it, and the run directories now hold a different number. A
count that appears in a privacy argument -- it is the K in a composition bound --
cannot be a remembered figure.

So: walk the result tree, open every per-seed run artifact, and classify it.
A file counts as a training run if it has a `config` and a `final` block, which
is what fed_runner_v2.save_json writes at the end of run_federated.

Scope
-----
  v3/p2_runs, v3/p2_5_runs, v3/p3_runs   the rebuilt pipeline the paper reports
  v2/                                    the superseded pipeline, counted
                                         separately and NOT reported as part of
                                         the study, but preserved

Outputs: results/tables/v3/p4_run_census.json
         results/tables/v3/p4_run_census.csv
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
V3 = _ROOT / "results" / "tables" / "v3"
V2 = _ROOT / "results" / "tables" / "v2"

REPORTED_DIRS = [V3 / "p2_runs", V3 / "p2_5_runs", V3 / "p3_runs"]
SUPERSEDED_DIRS = [V2]


def classify(p: Path) -> Optional[Dict[str, Any]]:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    cfg, fin = d.get("config"), d.get("final")
    if not isinstance(cfg, dict) or not isinstance(fin, dict):
        return None
    return {
        "file": p.name,
        "dir": p.parent.name,
        "tag": d.get("tag") or cfg.get("name") or "",
        "seed": d.get("seed"),
        "use_dp": bool(cfg.get("use_dp")),
        "epsilon_t": cfg.get("epsilon_t"),
        "clip_norm": cfg.get("clip_norm"),
        "clip_enabled": cfg.get("clip_enabled", True),
        "optimizer": cfg.get("optimizer"),
        "lr": cfg.get("lr"),
        "n_rounds": cfg.get("n_rounds"),
        "wallclock_seconds": d.get("wallclock_seconds"),
    }


def scan(dirs: List[Path]) -> List[Dict[str, Any]]:
    out = []
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.json")):
            r = classify(p)
            if r is not None:
                out.append(r)
    return out


def centralized_count() -> int:
    """P1 centralized runs. Not federated, but they did touch the training data,
    so they belong in the count of runs the search consumed."""
    p = V3 / "p1_raw.json"
    if not p.exists():
        return 0
    try:
        return len(json.loads(p.read_text(encoding="utf-8"))["runs"])
    except Exception:
        return 0


def main() -> None:
    rep = scan(REPORTED_DIRS)
    sup = scan(SUPERSEDED_DIRS)
    n_cen = centralized_count()

    dp = [r for r in rep if r["use_dp"]]
    nodp = [r for r in rep if not r["use_dp"]]
    by_dir = Counter(r["dir"] for r in rep)
    cells = {(r["tag"]) for r in rep}
    seeds = sorted({r["seed"] for r in rep if r["seed"] is not None})
    wall = sum(r["wallclock_seconds"] or 0.0 for r in rep)

    print("=" * 74)
    print("RUN CENSUS  (federated training runs, counted from artifacts)")
    print("=" * 74)
    for k in sorted(by_dir):
        print(f"  {k:<14} {by_dir[k]:>5}")
    print(f"  {'federated':<14} {len(rep):>5}")
    print(f"    of which DP (z>0)      {len(dp):>5}")
    print(f"    of which non-private   {len(nodp):>5}")
    print(f"  {'P1 centralized':<14} {n_cen:>5}")
    print(f"  {'TOTAL touching':<14} {len(rep) + n_cen:>5}"
          "   (runs that touched the training data)")
    print(f"  distinct configurations  {len(cells):>5}")
    print(f"  distinct seeds           {len(seeds):>5}   {seeds}")
    print(f"  cumulative wallclock     {wall/3600:.1f} h")
    print(f"\n  superseded v2 pipeline (preserved, NOT reported): {len(sup)}")

    out = {
        "n_federated_runs": len(rep),
        "n_centralized_runs": n_cen,
        "n_runs_touching_training_data": len(rep) + n_cen,
        "n_dp_runs": len(dp),
        "n_nondp_runs": len(nodp) + n_cen,
        "n_configurations": len(cells),
        "seeds": seeds,
        "n_seeds": len(seeds),
        "by_directory": dict(by_dir),
        "wallclock_hours": round(wall / 3600.0, 2),
        "n_superseded_v2_runs": len(sup),
        "reported_dirs": [str(d.relative_to(_ROOT)) for d in REPORTED_DIRS],
    }
    (V3 / "p4_run_census.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")

    cols = ["dir", "tag", "seed", "use_dp", "epsilon_t", "clip_norm",
            "clip_enabled", "optimizer", "lr", "n_rounds"]
    with open(V3 / "p4_run_census.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for r in sorted(rep, key=lambda x: (x["dir"], x["tag"], x["seed"] or 0)):
            wr.writerow(r)
    print(f"\nwrote {V3 / 'p4_run_census.json'}")
    print(f"wrote {V3 / 'p4_run_census.csv'}")


if __name__ == "__main__":
    main()
