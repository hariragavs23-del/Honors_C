"""
P3 pre-flight: are the stored 3-seed artifacts reusable under the CURRENT code?

Why this must be checked rather than reasoned about
--------------------------------------------------
Between P2.5's runs and now, three additive changes were made to the training
core and the runner:

  1. dpsgd_v2.ghost_grad_sum_clipped gained a `norm_sink` parameter and, when it
     is not None, appends the per-example norms it already computes.
  2. dpsgd_v2.train_client_round gained `norm_sink` and threads it through.
  3. fed_runner_v2.run_federated gained `capture_norm_rounds`, a secondary
     evaluation set (`X_eval2`/`y_eval2`), and a probe hook
     (`probe_X`/`probe_y`/`probe_rounds`) that constructs a model and calls
     ghost_grad_sum_clipped at selected rounds.

My expectation is that all three are inert when unused, because the Poisson
sampling and the Gaussian noise both draw from a LOCAL
`torch.Generator().manual_seed(...)` inside train_client_round, and because
train_client_round re-seeds the global RNG at its own start, so any global-RNG
drift caused by an extra `evaluate()` call (which constructs an IIoTClassifier
and therefore draws initialisation) is overwritten before it can matter.

That is a chain of four assumptions about RNG plumbing. It is exactly the kind of
reasoning that has been wrong twice in this project, and if it is wrong here then
every stored artifact is reference-only and all cells need fresh runs at all 10
seeds. So it is measured.

Method
------
For each cell named on the command line, reconstruct the RunConfig *from the
stored artifact* (so the configuration cannot drift), re-run it under the current
code, and compare every per-round scalar and the final metrics for EXACT float
equality. Two code paths are covered:

  S_* / R_*  (P2.5): full client shards, primary eval = test set, no eval2.
  V_*        (P3):   85% shards, primary eval = validation shard, eval2 = test.

Usage: python -m experiments.p3_repro_check [tag:seed ...]
Default cells cover both paths and both the DP and NoDP branches.

Output: results/tables/v3/p3_repro_check.md
"""

from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from data.class_utils import load_class_names
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, load_global_test, load_training_pool,
    load_validation_split, run_federated,
)

PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
V3 = _ROOT / "results" / "tables" / "v3"
# See the repository rule in p3_constant_register.py: reports live under docs/.
AUDITS = _ROOT / "docs" / "audits"
AUDITS.mkdir(parents=True, exist_ok=True)
OUT = AUDITS / "p3_repro_check.md"

DEFAULT_CELLS = [
    ("S_C8_eps1.0", 42),        # P2.5 path, DP, the cell explicitly requested
    ("S_C8_nodp", 42),          # P2.5 path, NoDP
    ("R_noclipflag_nodp", 42),  # P2.5 path, clip_enabled=False branch
    ("V_adam_lr0.01_m0_C8_eps1.0", 42),  # P3 path, DP, with eval2 active
]

SCALARS = ["global_update_l2", "accuracy", "macro_f1", "weighted_f1",
           "cumulative_epsilon", "mean_frac_clipped",
           "mean_per_example_grad_norm", "mean_noise_to_signal",
           "mean_client_loss", "noise_multiplier_z", "sigma_abs", "mean_batch"]

logging.basicConfig(level=logging.WARNING,
                    format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)], force=True)
log = logging.getLogger("repro")


def find_artifact(tag: str, seed: int) -> Optional[Path]:
    safe = tag.replace(".", "p")
    for sub in ("p2_5_runs", "p2_runs", "p3_runs"):
        p = V3 / sub / f"{safe}_seed{seed}.json"
        if p.exists():
            return p
    return None


def compare(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    res: Dict[str, Any] = {"n_rounds_old": len(old["per_round"]),
                           "n_rounds_new": len(new["per_round"]),
                           "fields": {}, "bit_identical": True,
                           "max_abs_dev": 0.0, "worst_field": ""}
    if res["n_rounds_old"] != res["n_rounds_new"]:
        res["bit_identical"] = False
        res["note"] = "round count differs"
        return res
    for f in SCALARS:
        worst = 0.0
        exact = True
        for a, b in zip(old["per_round"], new["per_round"]):
            if f not in a or f not in b:
                exact = False
                break
            x, y = a[f], b[f]
            if x is None or y is None:
                continue
            if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
                continue
            if math.isnan(x) and math.isnan(y):
                continue
            if x != y:
                exact = False
            worst = max(worst, abs(float(x) - float(y)))
        res["fields"][f] = {"exact": exact, "max_abs_dev": worst}
        if not exact:
            res["bit_identical"] = False
        if worst > res["max_abs_dev"]:
            res["max_abs_dev"] = worst
            res["worst_field"] = f
    # per-class F1 of the final round
    fo, fn = old["final"], new["final"]
    pc = {}
    for c, v in fo.get("per_class_f1", {}).items():
        w = fn.get("per_class_f1", {}).get(c)
        pc[c] = {"old": v, "new": w, "exact": (w is not None and v == w)}
        if w is None or v != w:
            res["bit_identical"] = False
    res["per_class_f1"] = pc
    res["final_old"] = {k: fo.get(k) for k in
                        ("accuracy", "macro_f1", "cumulative_epsilon")}
    res["final_new"] = {k: fn.get(k) for k in
                        ("accuracy", "macro_f1", "cumulative_epsilon")}
    return res


def main(argv: List[str]) -> None:
    cells: List[Tuple[str, int]] = []
    for a in argv:
        if ":" in a:
            t, s = a.rsplit(":", 1)
            cells.append((t, int(s)))
    if not cells:
        cells = DEFAULT_CELLS

    print("=" * 78)
    print("P3 PRE-FLIGHT: REPRODUCIBILITY OF STORED ARTIFACTS UNDER CURRENT CODE")
    print("=" * 78)

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    full, _ = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    reduced, Xv, yv, _ = load_validation_split(full)
    cn = load_class_names()

    results: List[Dict[str, Any]] = []
    for tag, seed in cells:
        p = find_artifact(tag, seed)
        if p is None:
            print(f"\n[{tag} seed={seed}] artifact NOT FOUND -- skipped")
            results.append({"tag": tag, "seed": seed, "status": "MISSING"})
            continue
        old = json.loads(p.read_text(encoding="utf-8"))
        cfg = RunConfig(**old["config"])
        is_v = tag.startswith("V_")
        splits = reduced if is_v else full
        prim = (Xv, yv) if is_v else (Xt, yt)
        kw: Dict[str, Any] = {}
        if is_v:
            kw = {"X_eval2": Xt, "y_eval2": yt, "eval2_label": "test_eval"}
        print(f"\n[{tag} seed={seed}] re-running "
              f"({'85% shards, primary=validation, eval2=test' if is_v else 'full shards, primary=test'})")
        print(f"  config: opt={cfg.optimizer} lr={cfg.lr} C={cfg.clip_norm} "
              f"eps_t={cfg.epsilon_t} dp={cfg.use_dp} "
              f"clip_enabled={cfg.clip_enabled} rounds={cfg.n_rounds}")
        new = run_federated(seed=seed, cfg=cfg, client_splits=splits,
                            X_test=prim[0], y_test=prim[1], class_names=cn,
                            log=log, progress_every=10**9, **kw)
        cmpres = compare(old, new)
        cmpres.update({"tag": tag, "seed": seed, "status": "COMPARED",
                       "artifact": str(p.relative_to(_ROOT))})
        results.append(cmpres)
        verdict = ("BIT-IDENTICAL" if cmpres["bit_identical"]
                   else f"DIFFERS (max abs dev {cmpres['max_abs_dev']:.3e} "
                        f"in {cmpres['worst_field']})")
        print(f"  stored : acc={cmpres['final_old']['accuracy']!r} "
              f"mF1={cmpres['final_old']['macro_f1']!r}")
        print(f"  re-run : acc={cmpres['final_new']['accuracy']!r} "
              f"mF1={cmpres['final_new']['macro_f1']!r}")
        print(f"  >>> {verdict}")
        if not cmpres["bit_identical"]:
            for f, d in cmpres["fields"].items():
                if not d["exact"]:
                    print(f"      {f}: max abs dev {d['max_abs_dev']:.3e}")

    ok = [r for r in results if r.get("status") == "COMPARED"]
    all_bit = all(r["bit_identical"] for r in ok) if ok else False
    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    if not ok:
        print(">>> no cells compared; cannot conclude")
    elif all_bit:
        print(f">>> ALL {len(ok)} cells reproduce BIT-IDENTICALLY under the "
              f"current code.")
        print("    The norm_sink / secondary-eval / probe additions are inert "
              "when unused.")
        print("    CASE 1 APPLIES: existing 3-seed artifacts are REUSABLE. "
              "Item B needs only the 7 additional seeds per cell.")
    else:
        bad = [r["tag"] for r in ok if not r["bit_identical"]]
        print(f">>> {len(bad)} of {len(ok)} cells DIFFER: {bad}")
        print("    CASE 2 APPLIES: the RNG stream changed. Every cell must be "
              "re-run at all 10 seeds and the stored artifacts become "
              "reference-only.")

    lines = [
        "# P3 pre-flight — reproducibility of stored artifacts",
        "",
        "Generated by `experiments/p3_repro_check.py`. Each cell's `RunConfig` "
        "is reconstructed **from the stored artifact** so the configuration "
        "cannot drift, re-run under the current code, and compared for exact "
        "float equality on every per-round scalar and on the final per-class F1.",
        "",
        "## Why this was checked",
        "",
        "Three additive changes were made to the core after P2.5's runs: a "
        "`norm_sink` read-out in `ghost_grad_sum_clipped`, a secondary "
        "evaluation set in `run_federated`, and a per-example norm probe hook. "
        "All three are *expected* to be inert when unused, because Poisson "
        "sampling and Gaussian noise draw from a local generator seeded inside "
        "`train_client_round`, and that function re-seeds the global RNG at its "
        "own start. That is a four-link chain of assumptions about RNG "
        "plumbing, so it was measured rather than asserted.",
        "",
        "## Cells checked",
        "",
        "| cell | seed | code path | verdict | max abs deviation |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        if r.get("status") != "COMPARED":
            lines.append(f"| `{r['tag']}` | {r['seed']} | — | ARTIFACT MISSING | — |")
            continue
        path = ("P3: 85% shards, primary=validation, eval2=test"
                if r["tag"].startswith("V_")
                else "P2.5: full shards, primary=test")
        v = "**BIT-IDENTICAL**" if r["bit_identical"] else "**DIFFERS**"
        lines.append(f"| `{r['tag']}` | {r['seed']} | {path} | {v} | "
                     f"{r['max_abs_dev']:.3e} |")
    lines += [
        "",
        f"Scalars compared per round: {', '.join('`'+s+'`' for s in SCALARS)} "
        f"(x50 rounds), plus the final per-class F1 for all five classes.",
        "",
        "## Verdict",
        "",
    ]
    if all_bit and ok:
        lines += [
            f"**CASE 1: all {len(ok)} cells reproduce bit-identically.** The "
            "stored 3-seed artifacts are reusable. Item B needs only the 7 "
            "additional seeds per cell, not 10 fresh ones.",
            "",
            "This covers all four relevant code paths: DP with clipping, NoDP "
            "with clipping, the `clip_enabled=False` branch, and the P3 path "
            "with a secondary evaluation set active.",
        ]
    else:
        lines += [
            "**CASE 2: the RNG stream changed.** Every cell must be re-run at "
            "all 10 seeds; the stored artifacts become reference-only and any "
            "number derived from them must be regenerated.",
        ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
