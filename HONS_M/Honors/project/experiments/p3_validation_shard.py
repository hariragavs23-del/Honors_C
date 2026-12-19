"""
P3 item A1: carve a validation shard out of the TRAINING pool.

Why this exists
---------------
Every configuration choice in P1, P2 and P2.5 -- optimizer family, learning
rate, step budget and clipping norm -- was ranked by macro-F1 on the same
held-out test set from which results are reported. That is optimistic
selection, and with 3 seeds and some margins as small as 0.003 macro-F1 an
unknown part of the declared optimum is fitted to the test split.

Design decision: PER-CLIENT stratified holdout, 15%
---------------------------------------------------
The shard is drawn per client, stratified by class within each client, at a
fixed 15%. Reasons, stated so the choice can be argued with:

1. It preserves the Dirichlet partition EXACTLY. The partition (alpha=0.5,
   seed 42, 10 clients over the full 126,237-row pool) is computed first and
   the holdout is taken inside each resulting shard, so client membership is
   bit-for-bit identical to every run in P1/P2/P2.5. A global holdout taken
   before partitioning would change every client's size and composition and
   would make the selection runs incomparable to the runs they are meant to
   audit.
2. It mirrors a realistic federated selection procedure: each silo withholds
   part of its own data, and the server scores candidate configurations on the
   union. Nobody in a cross-silo deployment has a centrally drawn validation
   set.
3. The union inherits the federation's own label distribution, so validation
   macro-F1 is comparable in kind to test macro-F1 (both are ~31/0.8/33/15/20).
4. Stratifying within client means even the smallest client (n=1,500) and the
   rarest class (MITM, 970 in the pool) contribute to validation.

Cost: client training shards shrink by 15%. That is a real confound -- a
selection run differs from the runs it audits in BOTH the training-set size and
the scoring set -- so the re-ranking runs (p3_validation_rerank.py) evaluate on
the validation shard AND on the test set from the same trained model. Comparing
those two scorings of the identical model isolates the effect of the scoring set
from the effect of the 15% data reduction. Without that control a ranking
disagreement could not be attributed to optimistic selection.

15% rather than 10%: MITM is 0.77% of the pool (970 rows), so 10% would leave
~97 MITM validation rows and a macro-F1 whose rarest component is dominated by
sampling noise. 15% gives ~145. Reported below.

Outputs: results/tables/v3/p3_validation_shard_spec.md
         results/tables/v3/p3_validation_split.npz  (per-client index arrays)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from data.class_utils import load_class_names
from experiments.fed_runner_v2 import (
    dirichlet_partition, load_global_test, load_training_pool,
)

PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
VAL_FRAC = 0.15
VAL_SEED = 20260901          # fixed, independent of the partition seed

V3 = _ROOT / "results" / "tables" / "v3"
V3.mkdir(parents=True, exist_ok=True)
# See the repository rule in p3_constant_register.py: reports live under docs/.
AUDITS = _ROOT / "docs" / "audits"
AUDITS.mkdir(parents=True, exist_ok=True)
SPEC = AUDITS / "p3_validation_shard_spec.md"
NPZ = V3 / "p3_validation_split.npz"


def row_hashes(A: np.ndarray) -> List[str]:
    A = np.ascontiguousarray(A, dtype=np.float32)
    return [hashlib.sha1(r.tobytes()).hexdigest() for r in A]


def stratified_holdout(y: np.ndarray, frac: float,
                       rng: np.random.Generator) -> np.ndarray:
    """Indices held out of a single client, stratified by class.

    At least one row per present class whenever the class has >= 2 rows, so a
    client never contributes zero of a class it actually holds.
    """
    held: List[int] = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = int(np.floor(len(idx) * frac))
        if len(idx) >= 2:
            k = max(k, 1)
        held.extend(idx[:k].tolist())
    return np.array(sorted(held), dtype=np.int64)


def main() -> None:
    cn = load_class_names()
    X, y = load_training_pool(N_CLIENTS)
    Xte, yte = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    rng = np.random.default_rng(VAL_SEED)

    print("=" * 78)
    print("P3 A1: VALIDATION SHARD (per-client stratified holdout)")
    print("=" * 78)
    print(f"pool {X.shape}  test {Xte.shape}  partition seed {PARTITION_SEED} "
          f"alpha {ALPHA}")
    print(f"holdout fraction {VAL_FRAC}  holdout seed {VAL_SEED}")

    val_idx: Dict[str, np.ndarray] = {}
    trn_idx: Dict[str, np.ndarray] = {}
    rows: List[Dict[str, Any]] = []
    Xv_parts, yv_parts = [], []

    for cid, (Xc, yc) in enumerate(splits):
        h = stratified_holdout(yc, VAL_FRAC, rng)
        keep = np.setdiff1d(np.arange(len(yc), dtype=np.int64), h)
        val_idx[f"val_{cid}"] = h
        trn_idx[f"trn_{cid}"] = keep
        Xv_parts.append(Xc[h]); yv_parts.append(yc[h])
        rows.append({
            "client": cid, "n_total": int(len(yc)), "n_train": int(len(keep)),
            "n_val": int(len(h)),
            "val_frac": float(len(h) / len(yc)),
            "val_per_class": {cn[int(k)]: int(v) for k, v in
                              zip(*np.unique(yc[h], return_counts=True))},
        })
        print(f"  client {cid}: n={len(yc):6d} -> train {len(keep):6d} "
              f"val {len(h):5d} ({100*len(h)/len(yc):.1f}%)")

    Xv = np.vstack(Xv_parts); yv = np.concatenate(yv_parts)

    def dist(v: np.ndarray) -> Dict[str, Tuple[int, float]]:
        u, c = np.unique(v, return_counts=True)
        return {cn[int(i)]: (int(n), round(100.0 * n / len(v), 2))
                for i, n in zip(u, c)}

    dv, dp, dt = dist(yv), dist(y), dist(yte)
    print(f"\nvalidation shard: {Xv.shape}")
    print(f"  val  dist: {dv}")
    print(f"  pool dist: {dp}")
    print(f"  test dist: {dt}")

    # ---- disjointness by construction (index level)
    n_train_total = sum(r["n_train"] for r in rows)
    n_val_total = sum(r["n_val"] for r in rows)
    assert n_train_total + n_val_total == len(y), "split does not partition pool"
    for cid in range(N_CLIENTS):
        inter = np.intersect1d(val_idx[f"val_{cid}"], trn_idx[f"trn_{cid}"])
        assert inter.size == 0, f"client {cid} train/val indices overlap"
    print(f"\nindex-level disjointness: OK "
          f"(train {n_train_total} + val {n_val_total} = pool {len(y)})")

    # ---- row-level overlap audit (the 3.18% train/test collision may recur)
    print("\nrow-level overlap audit (SHA1 of the float32 feature vector):")
    hv = row_hashes(Xv)
    sv = set(hv)
    Xtr_all = np.vstack([splits[c][0][trn_idx[f"trn_{c}"]]
                         for c in range(N_CLIENTS)])
    ytr_all = np.concatenate([splits[c][1][trn_idx[f"trn_{c}"]]
                              for c in range(N_CLIENTS)])
    htr = row_hashes(Xtr_all)
    str_ = set(htr)
    hte = row_hashes(Xte)
    ste = set(hte)

    val_in_train = sum(1 for h in hv if h in str_)
    val_in_test = sum(1 for h in hv if h in ste)
    train_in_test = sum(1 for h in htr if h in ste)
    audit = {
        "n_val": len(hv), "n_val_unique": len(sv),
        "val_internal_duplicates": len(hv) - len(sv),
        "n_train": len(htr), "n_train_unique": len(str_),
        "val_rows_matching_train": val_in_train,
        "val_train_collision_frac": val_in_train / max(len(hv), 1),
        "val_rows_matching_test": val_in_test,
        "val_test_collision_frac": val_in_test / max(len(hv), 1),
        "train_rows_matching_test": train_in_test,
        "train_test_collision_frac": train_in_test / max(len(htr), 1),
    }
    for k, v in audit.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

    np.savez_compressed(
        NPZ,
        **{k: v for k, v in val_idx.items()},
        **{k: v for k, v in trn_idx.items()},
        meta=np.array([json.dumps({
            "partition_seed": PARTITION_SEED, "alpha": ALPHA,
            "n_clients": N_CLIENTS, "val_frac": VAL_FRAC, "val_seed": VAL_SEED,
            "per_client": rows, "audit": audit,
            "val_dist": dv, "pool_dist": dp, "test_dist": dt,
        })], dtype=object),
    )
    print(f"\nwrote {NPZ}")

    # ---- spec document
    def dtab(d: Dict[str, Tuple[int, float]]) -> str:
        return " | ".join(f"{k} {v[0]} ({v[1]}%)" for k, v in d.items())

    lines = [
        "# P3 A1 — Validation shard specification",
        "",
        "Generated by `experiments/p3_validation_shard.py`. Indices in "
        "`p3_validation_split.npz`.",
        "",
        "## Design: per-client stratified holdout, 15%",
        "",
        "The Dirichlet partition (alpha=0.5, **partition seed 42**, 10 clients "
        "over the full 126,237-row pool) is computed **first**, unchanged from "
        "P1/P2/P2.5, and the holdout is taken *inside* each resulting client "
        "shard. Client membership is therefore bit-for-bit identical to every "
        "earlier run. A global holdout drawn before partitioning would change "
        "every client's size and composition and make the selection runs "
        "incomparable to the runs they audit.",
        "",
        "Per-client (rather than global) was chosen for three further reasons: "
        "it mirrors a real federated selection procedure, in which each silo "
        "withholds its own data and the server scores candidates on the union; "
        "the union inherits the federation's label distribution, so validation "
        "macro-F1 is comparable in kind to test macro-F1; and stratifying "
        "within client lets the smallest client (n=1,500) and the rarest class "
        "(MITM) contribute.",
        "",
        f"Holdout fraction **{VAL_FRAC}**, holdout RNG seed **{VAL_SEED}** "
        "(independent of the partition seed). 15% rather than 10% because MITM "
        "is 0.77% of the pool (970 rows); 10% would leave ~97 MITM validation "
        "rows and a macro-F1 whose rarest component is sampling noise.",
        "",
        "## Sizes",
        "",
        "| client | total | train | validation | val % |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['client']} | {r['n_total']} | {r['n_train']} | "
                     f"{r['n_val']} | {100*r['val_frac']:.1f}% |")
    lines += [
        f"| **total** | **{len(y)}** | **{n_train_total}** | "
        f"**{n_val_total}** | **{100*n_val_total/len(y):.1f}%** |",
        "",
        "## Class distribution",
        "",
        "| split | n | distribution |",
        "|---|---|---|",
        f"| training pool (all) | {len(y)} | {dtab(dp)} |",
        f"| validation shard | {len(yv)} | {dtab(dv)} |",
        f"| test set (untouched) | {len(yte)} | {dtab(dt)} |",
        "",
        "The validation shard tracks the pool distribution closely, and both "
        "track the test set. MITM validation count is "
        f"**{dv.get('MITM', (0, 0))[0]}** against {dt.get('MITM', (0,0))[0]} "
        "in test.",
        "",
        "## Disjointness",
        "",
        f"- Index level: train {n_train_total} + validation {n_val_total} = "
        f"pool {len(y)} exactly, and the per-client index sets are verified "
        "disjoint by assertion (the script fails if not).",
        "- The validation shard is drawn from the **training pool only**. The "
        "test set is never touched by this phase.",
        "",
        "## Row-level overlap audit",
        "",
        "SHA1 over the float32 feature vector, the same procedure that found "
        "the 3.18% train/test collision rate. Feature-vector collisions arise "
        "from coarse standardisation of flow features, so they can recur "
        "between any two splits and would inflate validation scores if present.",
        "",
        "| quantity | value |",
        "|---|---|",
        f"| validation rows | {audit['n_val']} |",
        f"| validation unique feature vectors | {audit['n_val_unique']} |",
        f"| duplicates within validation | {audit['val_internal_duplicates']} |",
        f"| validation rows matching a training row | "
        f"{audit['val_rows_matching_train']} "
        f"({100*audit['val_train_collision_frac']:.2f}%) |",
        f"| validation rows matching a test row | "
        f"{audit['val_rows_matching_test']} "
        f"({100*audit['val_test_collision_frac']:.2f}%) |",
        f"| training rows matching a test row (reference) | "
        f"{audit['train_rows_matching_test']} "
        f"({100*audit['train_test_collision_frac']:.2f}%) |",
        "",
        "## The confound this design leaves, and the control for it",
        "",
        "A selection run differs from the runs it audits in **two** ways: it "
        "trains on 85% of each client's data, and it is scored on validation "
        "rather than test. A ranking disagreement could therefore be caused by "
        "optimistic selection *or* by the 15% data reduction.",
        "",
        "`p3_validation_rerank.py` therefore scores **the same trained model on "
        "both sets**. Comparing validation and test scores of an identical "
        "model isolates the scoring-set effect; comparing the test scores of "
        "the 85% runs against the existing 100% runs isolates the data-volume "
        "effect. Item A3's verdict uses the first comparison.",
    ]
    SPEC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {SPEC}")


if __name__ == "__main__":
    main()
