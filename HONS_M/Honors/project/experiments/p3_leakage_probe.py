"""
P3 item D2 support: does OUR feature set carry the Edge-IIoTset serialisation
artifact reported by Galal (arXiv:2608.15761)?

That paper shows the preprocessing recipe distributed with Edge-IIoTset one-hot
encodes seven categorical columns, four of which separate attack from normal
traffic with accuracy 1.0000 on their own, because the placeholder for an absent
protocol field is spelled "0" in the normal-traffic branch of the dataset build
and "0.0" in the attack branch. The label is then recoverable from file
provenance rather than from network behaviour. Under a corrected protocol their
strongest model reaches 0.9503 +/- 0.0011 accuracy.

We cite that paper as corroboration, so we had better know whether our own 42
features are contaminated by the same leak. The test is direct: for every
feature, find the best single-threshold split for attack-versus-normal and for
each class one-vs-rest, and report the best accuracy achievable by ONE feature.
If any feature reaches ~1.0 the leak is present and every result in this project
is void. Galal's corrected benchmark reports no column separating the classes
above 0.0288 (as an association measure); the operative signal here is a
single-feature accuracy far above the majority-class base rate.

Outputs: results/tables/v3/p3_leakage_probe.csv
         printed verdict
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from data.class_utils import load_class_names
from experiments.fed_runner_v2 import load_global_test, load_training_pool

V3 = _ROOT / "results" / "tables" / "v3"
CSV = V3 / "p3_leakage_probe.csv"


def best_single_split(x: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    """Best balanced/plain accuracy from one threshold on one feature.

    Thresholds are the midpoints between consecutive distinct values, capped at
    256 candidates by quantile subsampling so the sweep is O(n log n) overall.
    """
    v = np.unique(x)
    if v.size < 2:
        return {"acc": float(max(b.mean(), 1 - b.mean())), "bal": 0.5,
                "n_distinct": int(v.size), "thr": float("nan")}
    if v.size > 257:
        v = np.quantile(x, np.linspace(0, 1, 257))
        v = np.unique(v)
    thr = (v[:-1] + v[1:]) / 2.0
    order = np.argsort(x, kind="stable")
    xs, bs = x[order], b[order]
    n = xs.size
    npos = bs.sum()
    nneg = n - npos
    # cumulative positives to the left of each threshold
    idx = np.searchsorted(xs, thr, side="right")
    cpos = np.concatenate([[0.0], np.cumsum(bs)])
    pos_left = cpos[idx]
    neg_left = idx - pos_left
    # rule "x <= thr -> positive"
    acc_a = (pos_left + (nneg - neg_left)) / n
    # rule "x > thr -> positive"
    acc_b = ((npos - pos_left) + neg_left) / n
    tpr_a = pos_left / max(npos, 1)
    tnr_a = (nneg - neg_left) / max(nneg, 1)
    bal_a = 0.5 * (tpr_a + tnr_a)
    bal_b = 1.0 - bal_a
    ia, ib = int(np.argmax(acc_a)), int(np.argmax(acc_b))
    if acc_a[ia] >= acc_b[ib]:
        return {"acc": float(acc_a[ia]), "bal": float(max(bal_a[ia], bal_b[ia])),
                "n_distinct": int(np.unique(x).size), "thr": float(thr[ia])}
    return {"acc": float(acc_b[ib]), "bal": float(max(bal_a[ib], bal_b[ib])),
            "n_distinct": int(np.unique(x).size), "thr": float(thr[ib])}


def main() -> None:
    cn = load_class_names()
    X, y = load_training_pool(10)
    Xt, yt = load_global_test()
    Xa = np.vstack([X, Xt]).astype(np.float64)
    ya = np.concatenate([y, yt])
    normal = cn.index("Normal")

    print("=" * 78)
    print("P3 D2: SINGLE-FEATURE LEAKAGE PROBE")
    print("=" * 78)
    print(f"rows {Xa.shape[0]}, features {Xa.shape[1]}, classes {cn}")

    # target 1: attack (any non-Normal) vs Normal -- the split Galal's artifact
    # separates perfectly
    b_attack = (ya != normal).astype(np.float64)
    base_attack = float(max(b_attack.mean(), 1 - b_attack.mean()))
    print(f"\nattack-vs-Normal base rate (majority class): {base_attack:.4f}")

    rows: List[Dict[str, Any]] = []
    worst = {"acc": 0.0}
    for j in range(Xa.shape[1]):
        r = best_single_split(Xa[:, j], b_attack)
        rows.append({"feature": j, "target": "attack_vs_normal", **r})
        if r["acc"] > worst["acc"]:
            worst = {"acc": r["acc"], "feature": j, "bal": r["bal"],
                     "n_distinct": r["n_distinct"]}
    print(f"best single feature for attack-vs-Normal: f{worst['feature']} "
          f"acc={worst['acc']:.4f} balanced={worst['bal']:.4f} "
          f"({worst['n_distinct']} distinct values)")

    # target 2: each class one-vs-rest
    print("\nbest single feature per class (one-vs-rest):")
    per_class_worst = {}
    for c, name in enumerate(cn):
        b = (ya == c).astype(np.float64)
        base = float(max(b.mean(), 1 - b.mean()))
        best = {"acc": 0.0}
        for j in range(Xa.shape[1]):
            r = best_single_split(Xa[:, j], b)
            rows.append({"feature": j, "target": f"{name}_vs_rest", **r})
            if r["bal"] > best.get("bal", 0.0):
                best = {"feature": j, **r}
        per_class_worst[name] = best
        print(f"  {name:<16} base={base:.4f}  best f{best['feature']:<3} "
              f"acc={best['acc']:.4f} balanced={best['bal']:.4f}")

    cols = ["feature", "target", "acc", "bal", "n_distinct", "thr"]
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(
            f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c]) for c in cols))
    CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    # The criterion must be BALANCED accuracy, not accuracy. On a one-vs-rest
    # target for a class with 0.77% prevalence, the majority-class baseline
    # already scores 0.9923 accuracy while carrying no information at all --
    # a first version of this probe flagged 23 such pairs as leaks purely
    # because it thresholded raw accuracy. A genuine single-feature separator,
    # of the kind Galal reports (accuracy 1.0000 from one column), has balanced
    # accuracy ~1.0 as well.
    LEAK_BAL = 0.99
    leaked = [r for r in rows if r["bal"] >= LEAK_BAL]
    top = sorted(rows, key=lambda r: -r["bal"])[:8]
    print("highest balanced accuracy from any single feature/threshold:")
    for r in top:
        print(f"    f{r['feature']:<3} {r['target']:<22} bal={r['bal']:.4f} "
              f"acc={r['acc']:.4f} ({r['n_distinct']} distinct)")
    print()
    if leaked:
        print(f">>> LEAK PRESENT: {len(leaked)} (feature, target) pairs reach "
              f">= {LEAK_BAL} BALANCED accuracy from a single threshold.")
        for r in leaked[:10]:
            print(f"    f{r['feature']} {r['target']} acc={r['acc']:.4f} "
                  f"bal={r['bal']:.4f}")
        print("    Every result in this project would be void. Investigate "
              "preprocessing before anything else.")
    else:
        print(f">>> NO SINGLE-FEATURE LEAK. No feature reaches {LEAK_BAL} "
              f"balanced accuracy on any target from one threshold "
              f"(maximum observed {top[0]['bal']:.4f}).")
        print(f"    Best attack-vs-Normal single feature: {worst['acc']:.4f} "
              f"accuracy (base rate {base_attack:.4f}).")
        print("    Our features therefore do not carry the categorical "
              "placeholder leak reported by Galal (arXiv:2608.15761), which "
              "makes four columns separate attack from normal at 1.0000.")
        print("    Consistent with this, our centralized random forest reaches "
              "0.9347 accuracy, close to Galal's leakage-free ceiling of "
              "0.9503 and far below the >0.99 cluster in the literature.")
    print(f"\nwrote {CSV}")


if __name__ == "__main__":
    main()
