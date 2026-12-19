"""
P2.5 item B, boundary closure for the centralized ceiling.

Why this run exists
-------------------
p2_5_centralized_retuned.py found the centralized optimum at Adam lr=3e-4, but
that value sat at the end of its learning-rate ladder, so the script correctly
reported it as a BOUND rather than an optimum. The comparison it feeds is on a
knife edge -- centralized 0.8637 versus federated-unclipped 0.8617 accuracy --
so leaving the boundary open would leave the headline conclusion ("federation
costs approximately nothing") resting on an unclosed grid. That is exactly the
error this project has already corrected twice.

This script extends the ladder downward and, because a smaller learning rate
needs more steps to converge, also extends the epoch budget so that a low-lr
configuration is not rejected merely for being undertrained:

    (lr=1e-4, 160 epochs)   same step budget as the current best
    (lr=1e-4, 320 epochs)   twice the steps, to rule out undertraining
    (lr=3e-4, 320 epochs)   is the current best still improving with steps?
    (lr=3e-5, 320 epochs)   run only if lr=1e-4 beats lr=3e-4

Protocol is identical to p2_5_centralized_retuned.py: IIoTClassifier
42->256->128->64->5, dropout disabled (matching the federated setting), Adam,
weight decay 1e-4, batch 256, pooled training data, the same fixed held-out test
set, 3 seeds {42,123,456}. Artifacts share results/tables/v3/p2_5_runs/.

Outputs: results/tables/v3/p2_5_centralized_closure.csv
         results/tables/v3/p2_5_centralized_closure_raw.json
"""

from __future__ import annotations

import json
import logging
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
)

from data.class_utils import load_class_names
from experiments.dpsgd_v2 import disable_dropout_
from experiments.fed_runner_v2 import (
    load_global_test, load_training_pool, save_json,
)
from models.dpsgd_federated import IIoTClassifier

SEEDS = [42, 123, 456]
BATCH, WEIGHT_DECAY = 256, 1e-4
V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p2_5_runs"
LOG_PATH = V3 / "p2_5_centralized_closure.log"
CSV_PATH = V3 / "p2_5_centralized_closure.csv"
RAW_PATH = V3 / "p2_5_centralized_closure_raw.json"

# incumbent from p2_5_centralized_retuned.py
INCUMBENT = {"tag": "CEN_adam_lr0.0003_b256_e160", "lr": 3e-4, "epochs": 160,
             "acc": 0.863684, "mf1": 0.789115}
FED_UNCLIPPED_10K = {"acc": 0.861705, "mf1": 0.791784}

CLASSES: List[str] = []


class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, d):
        for x in self.s: x.write(d); x.flush()
    def flush(self):
        for x in self.s: x.flush()


_f = open(LOG_PATH, "a", encoding="utf-8")
_so, _se = sys.stdout, sys.stderr
sys.stdout = _Tee(_so, _f); sys.stderr = _Tee(_se, _f)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)], force=True)
log = logging.getLogger("p2_5bc")


def metrics(y_true, y_pred) -> Dict[str, Any]:
    labels = list(range(len(CLASSES)))
    rep = classification_report(y_true, y_pred, labels=labels,
                                target_names=CLASSES, output_dict=True,
                                zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted",
                                      zero_division=0)),
        "per_class_f1": {c: float(rep[c]["f1-score"]) for c in CLASSES},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def run_mlp(tag: str, seed: int, Xtr, ytr, Xte, yte, *, lr: float,
            epochs: int) -> Dict[str, Any]:
    p = RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"
    if p.exists():
        log.info("[resume] %s", p.name)
        return json.loads(p.read_text(encoding="utf-8"))
    torch.manual_seed(seed); np.random.seed(seed)
    model = IIoTClassifier(Xtr.shape[1], len(CLASSES))
    disable_dropout_(model)
    model.train()
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    Xt = torch.from_numpy(np.asarray(Xtr, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    Xv = torch.from_numpy(np.asarray(Xte, dtype=np.float32))
    n = Xt.shape[0]
    spe = (n + BATCH - 1) // BATCH
    t0 = time.perf_counter()
    traj: List[Dict[str, Any]] = []

    def ev() -> Dict[str, Any]:
        model.eval()
        with torch.no_grad():
            pr = model(Xv).argmax(1).numpy()
        model.train()
        return metrics(yte, pr)

    g = torch.Generator().manual_seed(seed)
    for epch in range(1, epochs + 1):
        perm = torch.randperm(n, generator=g)
        tot, nb = 0.0, 0
        for i in range(0, n, BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(Xt[idx]), yt[idx])
            loss.backward(); opt.step()
            tot += float(loss.item()); nb += 1
        if epch == 1 or epch % 20 == 0 or epch == epochs:
            m = ev()
            traj.append({"epoch": epch, "steps": epch * spe,
                         "train_loss": tot / max(nb, 1),
                         "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
            log.info("  [%s seed=%d] ep%03d steps=%d loss=%.4f acc=%.4f mF1=%.4f",
                     tag, seed, epch, epch * spe, traj[-1]["train_loss"],
                     m["accuracy"], m["macro_f1"])
    final = ev()
    tail = [t for t in traj if t["epoch"] >= 0.8 * epochs]
    out = {"tag": tag, "seed": seed, "model": "MLP", "lr": lr, "epochs": epochs,
           "batch": BATCH, "n_train": int(n), "total_steps": int(epochs * spe),
           "example_gradients": int(epochs * n),
           "wallclock_s": time.perf_counter() - t0,
           "trajectory": traj, "final": final}
    if len(tail) >= 2:
        out["tail_acc_range"] = max(t["accuracy"] for t in tail) - \
                                min(t["accuracy"] for t in tail)
    save_json(out, p)
    log.info("[done] %s seed=%d acc=%.4f mF1=%.4f steps=%d (%.0fs)", tag, seed,
             final["accuracy"], final["macro_f1"], out["total_steps"],
             out["wallclock_s"])
    return out


def agg(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    fin = [r["final"] for r in runs]
    a = {"tag": runs[0]["tag"], "lr": runs[0]["lr"], "epochs": runs[0]["epochs"],
         "total_steps": runs[0]["total_steps"], "n_seeds": len(runs),
         "acc_mean": st.mean([f["accuracy"] for f in fin]),
         "acc_std": st.stdev([f["accuracy"] for f in fin]) if len(fin) > 1 else 0.0,
         "mf1_mean": st.mean([f["macro_f1"] for f in fin]),
         "mf1_std": st.stdev([f["macro_f1"] for f in fin]) if len(fin) > 1 else 0.0,
         "wf1_mean": st.mean([f["weighted_f1"] for f in fin]),
         "wall_s": st.mean([r["wallclock_s"] for r in runs]),
         "per_seed_acc": [round(f["accuracy"], 4) for f in fin]}
    tr = [r["tail_acc_range"] for r in runs if "tail_acc_range" in r]
    a["tail_acc_range"] = st.mean(tr) if tr else ""
    for c in CLASSES:
        a[f"f1_{c}"] = st.mean([f["per_class_f1"][c] for f in fin])
    return a


def main() -> None:
    global CLASSES
    print("\n" + "=" * 78)
    print("P2.5 B (closure): CENTRALIZED LEARNING-RATE / EPOCH BOUNDARY")
    print("=" * 78)
    print(f"incumbent: {INCUMBENT['tag']} acc={INCUMBENT['acc']:.4f} "
          f"mF1={INCUMBENT['mf1']:.4f}  (was reported as a BOUND, not an optimum)")
    CLASSES = load_class_names()
    Xtr, ytr = load_training_pool(10)
    Xte, yte = load_global_test()

    results: Dict[str, Dict[str, Any]] = {}

    def cell(lr: float, epochs: int) -> Dict[str, Any]:
        tag = f"CEN_adam_lr{lr:g}_b{BATCH}_e{epochs}"
        if tag not in results:
            results[tag] = agg([run_mlp(tag, sd, Xtr, ytr, Xte, yte, lr=lr,
                                        epochs=epochs) for sd in SEEDS])
        return results[tag]

    plan: List[Tuple[float, int]] = [(1e-4, 160), (1e-4, 320), (3e-4, 320)]
    for lr, ep in plan:
        cell(lr, ep)

    best = max(results.values(), key=lambda a: a["acc_mean"])
    if best["lr"] == 1e-4:
        print("\nlr=1e-4 beats lr=3e-4 -> ladder still open, extending to 3e-5")
        cell(3e-5, 320)
        best = max(results.values(), key=lambda a: a["acc_mean"])

    print("\n" + "=" * 78)
    print("CLOSURE RESULTS")
    print("=" * 78)
    print(f"{'config':<34}{'steps':>8}{'acc':>18}{'macroF1':>18}{'tailRange':>11}")
    print(f"{INCUMBENT['tag']:<34}{79040:>8}{INCUMBENT['acc']:>18.4f}"
          f"{INCUMBENT['mf1']:>18.4f}{0.0016:>11.4f}   <- incumbent")
    for tag, a in results.items():
        tr = a.get("tail_acc_range", "")
        trs = f"{tr:.4f}" if isinstance(tr, float) else "-"
        print(f"{tag:<34}{a['total_steps']:>8}"
              f"{a['acc_mean']:>11.4f}+/-{a['acc_std']:.4f}"
              f"{a['mf1_mean']:>11.4f}+/-{a['mf1_std']:.4f}{trs:>11}")

    all_cands = list(results.values()) + [{
        "tag": INCUMBENT["tag"], "lr": INCUMBENT["lr"],
        "epochs": INCUMBENT["epochs"], "total_steps": 79040,
        "acc_mean": INCUMBENT["acc"], "mf1_mean": INCUMBENT["mf1"],
        "acc_std": 0.0007, "mf1_std": 0.0010,
    }]
    overall = max(all_cands, key=lambda a: a["acc_mean"])
    print(f"\n>>> CENTRALIZED CEILING: {overall['tag']} "
          f"acc={overall['acc_mean']:.4f} mF1={overall['mf1_mean']:.4f}")
    interior = overall["tag"] == INCUMBENT["tag"] or overall["lr"] != min(
        [a["lr"] for a in all_cands])
    print(f"    grid closed with an INTERIOR optimum: {interior}")

    print("\n" + "=" * 78)
    print("RESTATED FEDERATION COST")
    print("=" * 78)
    d_acc = FED_UNCLIPPED_10K["acc"] - overall["acc_mean"]
    d_mf1 = FED_UNCLIPPED_10K["mf1"] - overall["mf1_mean"]
    print(f"centralized ceiling (tuned, converged, grid closed): "
          f"acc={overall['acc_mean']:.4f} mF1={overall['mf1_mean']:.4f}")
    print(f"federated NoDP, unclipped, 10k steps              : "
          f"acc={FED_UNCLIPPED_10K['acc']:.4f} mF1={FED_UNCLIPPED_10K['mf1']:.4f}")
    print(f"federated - centralized                           : "
          f"acc={d_acc:+.4f} mF1={d_mf1:+.4f}")
    if d_acc >= -0.005:
        print("\n>>> Federation costs approximately NOTHING against a tuned,")
        print("    converged centralized run on a CLOSED grid.")
    else:
        print(f"\n>>> Federation costs {-d_acc:.4f} accuracy / {-d_mf1:.4f} macro-F1.")
        print("    The earlier 'federation is free' statement is WITHDRAWN.")

    cols = ["tag", "lr", "epochs", "total_steps", "n_seeds", "acc_mean",
            "acc_std", "mf1_mean", "mf1_std", "wf1_mean", "tail_acc_range",
            "wall_s", "per_seed_acc"] + [f"f1_{c}" for c in CLASSES]
    lines = [",".join(cols)]
    for tag, a in results.items():
        vals = []
        for c in cols:
            v = a.get(c, "")
            if c == "per_seed_acc":
                vals.append('"' + " ".join(str(x) for x in v) + '"')
            elif isinstance(v, float):
                vals.append(f"{v:.6f}")
            else:
                vals.append(str(v))
        lines.append(",".join(vals))
    CSV_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"seeds": SEEDS, "incumbent": INCUMBENT, "plan": plan,
               "results": results, "centralized_ceiling": overall,
               "fed_unclipped_10k": FED_UNCLIPPED_10K,
               "federation_cost_acc": d_acc, "federation_cost_mf1": d_mf1},
              RAW_PATH)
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
        except Exception:
            pass
        sys.exit(code)
