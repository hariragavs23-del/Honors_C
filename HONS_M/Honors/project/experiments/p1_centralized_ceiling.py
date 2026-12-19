"""
P1 (BLOCKING): establish the true centralized, non-private ceiling.

Question this answers
---------------------
The federated NoDP result is accuracy 0.7355 / macro-F1 0.6719. The retired
pipeline's `train_multi_run.py` trained a real RandomForestClassifier on real
pooled client data and reported ~0.92 accuracy. If that RF number reproduces,
~19 accuracy points are lost BEFORE differential privacy is applied, and the
paper's "DP is nearly free" claim is measured against a broken ceiling.

What is run (all on the IDENTICAL fixed held-out test set, 3 seeds each)
-----------------------------------------------------------------------
RandomForest variants (to reproduce or refute ~0.92):
  RF-old-repro   n_estimators=20, max_depth=20, 10,000-row subsample
                 -- exactly what the retired pipeline did
  RF-20-full     n_estimators=20, max_depth=20, full pooled data
  RF-100-full    n_estimators=100, no depth cap  -- a properly sized RF

Same-architecture MLP (IIoTClassifier 42->256->128->64->5), centralized:
  MLP-sgd-fed    SGD lr=0.5 momentum=0.9  -- the federated setting, to test
                 whether the federated hyperparameters are the problem
  MLP-adam       Adam lr=1e-3             -- a sensible centralized default

Interpretation rule stated in advance (so the conclusion is not chosen after
seeing the numbers):
  * RF >> centralized MLP  -> model/optimization problem, not federation
  * centralized MLP ~ federated NoDP -> loss is inherent to data/preprocessing
  * centralized MLP >> federated NoDP -> loss comes from federation/heterogeneity

Reported metrics: accuracy, macro-F1, weighted-F1, per-class F1. Final-epoch
values are the headline for the MLP; the best value seen along the trajectory
is also recorded and explicitly labelled as test-peeking (an upper reference
only, never used as a result).

Outputs: results/tables/v3/p1_centralized_ceiling.csv
         results/tables/v3/p1_raw.json
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
)

from data.class_utils import class_distribution, load_class_names
from experiments.fed_runner_v2 import load_global_test, load_training_pool
from models.dpsgd_federated import IIoTClassifier

SEEDS = [42, 123, 456]
V3 = _ROOT / "results" / "tables" / "v3"
V3.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p1_centralized_ceiling.log"
CSV_PATH = V3 / "p1_centralized_ceiling.csv"
RAW_PATH = V3 / "p1_raw.json"

# Federated NoDP reference from the v2 matrix (for the gap statement)
FED_NODP_ACC = 0.7355
FED_NODP_MF1 = 0.6719


class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, d):
        for x in self.s: x.write(d); x.flush()
    def flush(self):
        for x in self.s: x.flush()


_f = open(LOG_PATH, "w", encoding="utf-8")
_so, _se = sys.stdout, sys.stderr
sys.stdout = _Tee(_so, _f); sys.stderr = _Tee(_se, _f)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)], force=True)
log = logging.getLogger("p1")


def metrics(y_true, y_pred, class_names) -> Dict[str, Any]:
    labels = list(range(len(class_names)))
    rep = classification_report(y_true, y_pred, labels=labels,
                                target_names=class_names, output_dict=True,
                                zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class_f1": {c: float(rep[c]["f1-score"]) for c in class_names},
        "per_class_recall": {c: float(rep[c]["recall"]) for c in class_names},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def run_rf(name, Xtr, ytr, Xte, yte, class_names, seed,
           n_estimators, max_depth, subsample):
    rng = np.random.default_rng(seed)
    X, y = Xtr, ytr
    if subsample and len(X) > subsample:
        idx = rng.choice(len(X), size=subsample, replace=False)
        X, y = X[idx], y[idx]
    t0 = time.perf_counter()
    clf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        random_state=seed, n_jobs=-1,
    )
    clf.fit(X, y)
    pred = clf.predict(Xte)
    m = metrics(yte, pred, class_names)
    m.update({"model": name, "seed": seed, "n_train_used": int(len(X)),
              "wallclock_s": time.perf_counter() - t0,
              "config": {"n_estimators": n_estimators, "max_depth": max_depth,
                         "subsample": subsample}})
    log.info("[%s seed=%d] n_train=%d acc=%.4f mF1=%.4f wF1=%.4f (%.1fs)",
             name, seed, len(X), m["accuracy"], m["macro_f1"], m["weighted_f1"],
             m["wallclock_s"])
    return m


def run_mlp(name, Xtr, ytr, Xte, yte, class_names, seed,
            optimizer, lr, momentum, epochs=80, batch_size=256,
            weight_decay=1e-4, eval_every=10):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = IIoTClassifier(Xtr.shape[1], len(class_names))
    model.train()
    if optimizer == "sgd":
        opt = optim.SGD(model.parameters(), lr=lr, momentum=momentum,
                        weight_decay=weight_decay)
    else:
        opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    Xt = torch.from_numpy(np.asarray(Xtr, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    Xv = torch.from_numpy(np.asarray(Xte, dtype=np.float32))
    n = Xt.shape[0]
    t0 = time.perf_counter()
    traj: List[Dict[str, Any]] = []

    def evaluate():
        model.eval()
        with torch.no_grad():
            pred = model(Xv).argmax(1).numpy()
        model.train()
        return metrics(yte, pred, class_names)

    g = torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = F.cross_entropy(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += float(loss.item())
        if ep % eval_every == 0 or ep == epochs or ep == 1:
            m = evaluate()
            traj.append({"epoch": ep, "train_loss": tot / max(1, n // batch_size),
                         "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
            log.info("  [%s seed=%d] ep%03d loss=%.4f acc=%.4f mF1=%.4f",
                     name, seed, ep, traj[-1]["train_loss"], m["accuracy"],
                     m["macro_f1"])

    final = evaluate()
    best_acc = max(t["accuracy"] for t in traj)
    best_mf1 = max(t["macro_f1"] for t in traj)
    final.update({
        "model": name, "seed": seed, "n_train_used": int(n),
        "wallclock_s": time.perf_counter() - t0,
        "config": {"optimizer": optimizer, "lr": lr, "momentum": momentum,
                   "epochs": epochs, "batch_size": batch_size,
                   "weight_decay": weight_decay},
        "trajectory": traj,
        # test-peeking reference ONLY; never reported as the result
        "best_observed_accuracy_testpeek": best_acc,
        "best_observed_macro_f1_testpeek": best_mf1,
    })
    log.info("[%s seed=%d] FINAL acc=%.4f mF1=%.4f wF1=%.4f (%.1fs)",
             name, seed, final["accuracy"], final["macro_f1"],
             final["weighted_f1"], final["wallclock_s"])
    return final


def main():
    print("=" * 78)
    print("P1: CENTRALIZED NON-PRIVATE CEILING")
    print("=" * 78)
    class_names = load_class_names()
    Xtr, ytr = load_training_pool(10)
    Xte, yte = load_global_test()
    print(f"pooled train: {Xtr.shape}  test: {Xte.shape}")
    print(f"encoder classes: {class_names}")
    print(f"train dist: {class_distribution(ytr)}")
    print(f"test  dist: {class_distribution(yte)}")
    print(f"\nfederated NoDP reference (v2): acc={FED_NODP_ACC:.4f} mF1={FED_NODP_MF1:.4f}")
    print(f"seeds: {SEEDS}\n")

    results: List[Dict[str, Any]] = []

    # ---- RandomForest variants
    rf_specs = [
        ("RF-old-repro", 20, 20, 10000),
        ("RF-20-full", 20, 20, None),
        ("RF-100-full", 100, None, None),
    ]
    for name, ne, md, sub in rf_specs:
        print("-" * 78)
        print(f"RF variant: {name} (n_estimators={ne}, max_depth={md}, subsample={sub})")
        print("-" * 78)
        for sd in SEEDS:
            results.append(run_rf(name, Xtr, ytr, Xte, yte, class_names, sd,
                                  ne, md, sub))

    # ---- MLP variants
    mlp_specs = [
        ("MLP-sgd-fed", "sgd", 0.5, 0.9),
        ("MLP-adam", "adam", 1e-3, 0.0),
    ]
    for name, opt, lr, mom in mlp_specs:
        print("-" * 78)
        print(f"MLP variant: {name} (optimizer={opt}, lr={lr}, momentum={mom})")
        print("-" * 78)
        for sd in SEEDS:
            results.append(run_mlp(name, Xtr, ytr, Xte, yte, class_names, sd,
                                   opt, lr, mom))

    # ---- aggregate + CSV
    models = []
    for r in results:
        if r["model"] not in models:
            models.append(r["model"])
    cols = (["model", "n_seeds", "n_train_used",
             "accuracy_mean", "accuracy_std",
             "macro_f1_mean", "macro_f1_std",
             "weighted_f1_mean", "weighted_f1_std"]
            + [f"{c}_f1_mean" for c in class_names]
            + ["gap_acc_vs_fed_nodp", "gap_mf1_vs_fed_nodp", "wallclock_s_mean"])
    lines = [",".join(cols)]

    print("\n" + "=" * 78)
    print("P1 SUMMARY (mean +/- std over 3 seeds)")
    print("=" * 78)
    print(f"{'model':<16}{'acc':>18}{'macroF1':>18}{'wF1':>10}{'dAcc vs fedNoDP':>17}")
    summary = []
    for m in models:
        rs = [r for r in results if r["model"] == m]
        acc = [r["accuracy"] for r in rs]
        mf = [r["macro_f1"] for r in rs]
        wf = [r["weighted_f1"] for r in rs]
        am, asd = float(np.mean(acc)), float(np.std(acc))
        mm, msd = float(np.mean(mf)), float(np.std(mf))
        wm, wsd = float(np.mean(wf)), float(np.std(wf))
        gap_a = am - FED_NODP_ACC
        gap_m = mm - FED_NODP_MF1
        pcf = {c: float(np.mean([r["per_class_f1"][c] for r in rs])) for c in class_names}
        row = [m, str(len(rs)), str(rs[0]["n_train_used"]),
               f"{am:.6f}", f"{asd:.6f}", f"{mm:.6f}", f"{msd:.6f}",
               f"{wm:.6f}", f"{wsd:.6f}"]
        row += [f"{pcf[c]:.6f}" for c in class_names]
        row += [f"{gap_a:+.6f}", f"{gap_m:+.6f}",
                f"{float(np.mean([r['wallclock_s'] for r in rs])):.1f}"]
        lines.append(",".join(row))
        print(f"{m:<16}{am:>11.4f}+/-{asd:.4f}{mm:>11.4f}+/-{msd:.4f}"
              f"{wm:>10.4f}{gap_a:>+17.4f}")
        summary.append({"model": m, "accuracy_mean": am, "accuracy_std": asd,
                        "macro_f1_mean": mm, "macro_f1_std": msd,
                        "weighted_f1_mean": wm, "weighted_f1_std": wsd,
                        "per_class_f1_mean": pcf,
                        "gap_acc_vs_fed_nodp": gap_a,
                        "gap_mf1_vs_fed_nodp": gap_m})
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nPer-class F1 (mean over seeds):")
    print(f"{'model':<16}" + "".join(f"{c:>16}" for c in class_names))
    for s in summary:
        print(f"{s['model']:<16}" +
              "".join(f"{s['per_class_f1_mean'][c]:>16.4f}" for c in class_names))

    # ---- verdict per the pre-registered interpretation rule
    print("\n" + "=" * 78)
    print("VERDICT (per the interpretation rule fixed in advance)")
    print("=" * 78)
    best_rf = max((s for s in summary if s["model"].startswith("RF")),
                  key=lambda s: s["accuracy_mean"])
    best_mlp = max((s for s in summary if s["model"].startswith("MLP")),
                   key=lambda s: s["accuracy_mean"])
    old_repro = next(s for s in summary if s["model"] == "RF-old-repro")
    print(f"retired-pipeline RF reproduction : acc={old_repro['accuracy_mean']:.4f} "
          f"(claim was ~0.92)")
    print(f"best RF                          : {best_rf['model']} "
          f"acc={best_rf['accuracy_mean']:.4f} mF1={best_rf['macro_f1_mean']:.4f}")
    print(f"best centralized MLP             : {best_mlp['model']} "
          f"acc={best_mlp['accuracy_mean']:.4f} mF1={best_mlp['macro_f1_mean']:.4f}")
    print(f"federated NoDP (v2)              : acc={FED_NODP_ACC:.4f} "
          f"mF1={FED_NODP_MF1:.4f}")
    print("")
    print(f"RF - centralized MLP  (accuracy) : "
          f"{best_rf['accuracy_mean']-best_mlp['accuracy_mean']:+.4f}")
    print(f"centralized MLP - federated NoDP : "
          f"{best_mlp['accuracy_mean']-FED_NODP_ACC:+.4f}")
    print(f"RF - federated NoDP              : "
          f"{best_rf['accuracy_mean']-FED_NODP_ACC:+.4f}")

    RAW_PATH.write_text(json.dumps(
        {"seeds": SEEDS, "class_names": class_names,
         "federated_nodp_reference": {"accuracy": FED_NODP_ACC,
                                      "macro_f1": FED_NODP_MF1},
         "summary": summary, "runs": results},
        indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {CSV_PATH}")
    print(f"wrote {RAW_PATH}")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback; traceback.print_exc(); code = 1
    finally:
        try:
            sys.stdout, sys.stderr = _so, _se
            _f.flush(); _f.close()
        except Exception: pass
        sys.exit(code)
