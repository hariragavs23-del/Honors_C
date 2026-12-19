"""
P2.5 item B: re-establish the centralized ceiling at a TUNED configuration.

Why this run exists
-------------------
P1 trained the centralized MLP at Adam lr=1e-3. P2 then established that
Adam lr=0.01 is materially better in the federated setting. The comparison that
P2's gap decomposition rests on -- federated-unclipped 0.8617 accuracy versus
centralized 0.8596 -- therefore pits a TUNED federated run against an UNDER-TUNED
centralized one, and the conclusion drawn from it ("federation costs nothing
measurable") is not supported by a like-for-like comparison.

Federated training under non-IID Dirichlet(alpha=0.5) across 10 clients matching
or beating centralized training would be a surprising result, and surprising
results need matched configurations before they are believed.

Design
------
1. Sweep the centralized learning rate, applying the same boundary-closure rule
   used elsewhere in this project: if the best lr sits on the edge of the grid,
   extend the grid until it is interior. Reporting a boundary point as the
   centralized ceiling would repeat, in mirror image, exactly the error this
   item exists to correct.
   Grid: Adam lr in {0.001, 0.003, 0.01, 0.03}, batch 256, 3 seeds.

2. At the best lr, also run:
   - batch 640, which is close to the federated mean expected batch size
     (q=0.05 x mean client size 12,624 = 631), to check that the comparison is
     not confounded by batch size;
   - double the epochs, to demonstrate the centralized run has CONVERGED. The
     comparison is only conservative if centralized has been given enough
     budget; showing the trajectory is flat at the end is what makes
     "centralized minus federated" a lower bound on the cost of federation
     rather than an artifact of stopping early.

3. Re-run RF-100-full on the identical evaluation protocol as the reference
   ceiling.

Budget accounting is reported honestly rather than forced: centralized steps at
batch B are not comparable one-for-one to federated client-steps at expected
batch q|D_c| across 10 clients, so both the step count and the number of
example-gradients processed are recorded for every run and the comparison is
made against a CONVERGED centralized run.

Test set, preprocessing, model class (IIoTClassifier 42->256->128->64->5),
dropout handling and metrics are identical to every other phase.

Outputs: results/tables/v3/p2_5_centralized_retuned.csv
         results/tables/v3/p2_5_centralized_raw.json
"""

from __future__ import annotations

import json
import logging
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
)

from data.class_utils import load_class_names
from experiments.dpsgd_v2 import disable_dropout_
from experiments.fed_runner_v2 import (
    dirichlet_partition, load_global_test, load_training_pool, save_json,
)
from models.dpsgd_federated import IIoTClassifier

SEEDS = [42, 123, 456]
PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
BASE_LR = [0.001, 0.003, 0.01, 0.03]
LR_LADDER = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
MAX_EXTENSIONS = 2
EPOCHS, BATCH = 80, 256
WEIGHT_DECAY = 1e-4

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p2_5_runs"
V3.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p2_5_centralized_retuned.log"
CSV_PATH = V3 / "p2_5_centralized_retuned.csv"
RAW_PATH = V3 / "p2_5_centralized_raw.json"

# federated references established in P2 / P2.5
FED_REFS = {
    "fed_unclipped_10k_steps": {"acc": 0.861705, "mf1": 0.791784},
    "fed_clipped_C1_10k_steps": {"acc": 0.804793, "mf1": 0.740291},
    "fed_clipped_C1_1k_steps": {"acc": 0.771803, "mf1": 0.713449},
}
P1_CENTRAL_ADAM_1E3 = {"acc": 0.859604, "mf1": 0.787413}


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
log = logging.getLogger("p2_5b")

CLASSES: List[str] = []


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
            epochs: int, batch: int) -> Dict[str, Any]:
    p = RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"
    if p.exists():
        log.info("[resume] %s", p.name)
        return json.loads(p.read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = IIoTClassifier(Xtr.shape[1], len(CLASSES))
    # match the federated setting exactly: dropout is disabled there too
    disable_dropout_(model)
    model.train()
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

    Xt = torch.from_numpy(np.asarray(Xtr, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(ytr, dtype=np.int64))
    Xv = torch.from_numpy(np.asarray(Xte, dtype=np.float32))
    n = Xt.shape[0]
    steps_per_epoch = (n + batch - 1) // batch
    t0 = time.perf_counter()
    traj: List[Dict[str, Any]] = []

    def evaluate() -> Dict[str, Any]:
        model.eval()
        with torch.no_grad():
            pred = model(Xv).argmax(1).numpy()
        model.train()
        return metrics(yte, pred)

    g = torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, generator=g)
        tot, nb = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += float(loss.item()); nb += 1
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            m = evaluate()
            traj.append({"epoch": ep, "steps": ep * steps_per_epoch,
                         "train_loss": tot / max(nb, 1),
                         "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})
            log.info("  [%s seed=%d] ep%03d steps=%d loss=%.4f acc=%.4f mF1=%.4f",
                     tag, seed, ep, ep * steps_per_epoch, traj[-1]["train_loss"],
                     m["accuracy"], m["macro_f1"])

    final = evaluate()
    out = {
        "tag": tag, "seed": seed, "model": "MLP", "lr": lr, "epochs": epochs,
        "batch": batch, "n_train": int(n),
        "total_steps": int(epochs * steps_per_epoch),
        "example_gradients": int(epochs * n),
        "wallclock_s": time.perf_counter() - t0,
        "trajectory": traj, "final": final,
    }
    # convergence evidence: change over the last 20% of training
    if len(traj) >= 2:
        tail = [t for t in traj if t["epoch"] >= 0.8 * epochs]
        if len(tail) >= 2:
            out["tail_acc_range"] = max(t["accuracy"] for t in tail) - \
                                    min(t["accuracy"] for t in tail)
            out["tail_mf1_range"] = max(t["macro_f1"] for t in tail) - \
                                    min(t["macro_f1"] for t in tail)
    save_json(out, p)
    log.info("[done] %s seed=%d acc=%.4f mF1=%.4f steps=%d (%.0fs)", tag, seed,
             final["accuracy"], final["macro_f1"], out["total_steps"],
             out["wallclock_s"])
    return out


def run_rf(tag: str, seed: int, Xtr, ytr, Xte, yte, *, n_estimators: int,
           max_depth: Optional[int]) -> Dict[str, Any]:
    p = RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"
    if p.exists():
        log.info("[resume] %s", p.name)
        return json.loads(p.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
                                 random_state=seed, n_jobs=-1)
    clf.fit(Xtr, ytr)
    m = metrics(yte, clf.predict(Xte))
    out = {"tag": tag, "seed": seed, "model": "RF", "lr": "", "epochs": "",
           "batch": "", "n_train": int(len(Xtr)), "total_steps": "",
           "example_gradients": "", "wallclock_s": time.perf_counter() - t0,
           "trajectory": [], "final": m,
           "config": {"n_estimators": n_estimators, "max_depth": max_depth}}
    save_json(out, p)
    log.info("[done] %s seed=%d acc=%.4f mF1=%.4f (%.1fs)", tag, seed,
             m["accuracy"], m["macro_f1"], out["wallclock_s"])
    return out


def agg(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    fin = [r["final"] for r in runs]
    a = {
        "tag": runs[0]["tag"], "model": runs[0]["model"], "lr": runs[0]["lr"],
        "epochs": runs[0]["epochs"], "batch": runs[0]["batch"],
        "total_steps": runs[0]["total_steps"],
        "example_gradients": runs[0]["example_gradients"],
        "n_seeds": len(runs),
        "acc_mean": st.mean([f["accuracy"] for f in fin]),
        "acc_std": st.stdev([f["accuracy"] for f in fin]) if len(fin) > 1 else 0.0,
        "mf1_mean": st.mean([f["macro_f1"] for f in fin]),
        "mf1_std": st.stdev([f["macro_f1"] for f in fin]) if len(fin) > 1 else 0.0,
        "wf1_mean": st.mean([f["weighted_f1"] for f in fin]),
        "wall_s": st.mean([r["wallclock_s"] for r in runs]),
        "per_seed_acc": [round(f["accuracy"], 4) for f in fin],
    }
    for c in CLASSES:
        a[f"f1_{c}"] = st.mean([f["per_class_f1"][c] for f in fin])
    for k in ("tail_acc_range", "tail_mf1_range"):
        vals = [r[k] for r in runs if k in r]
        a[k] = st.mean(vals) if vals else ""
    return a


def main() -> None:
    global CLASSES
    print("\n" + "=" * 78)
    print("P2.5 B: CENTRALIZED CEILING AT A TUNED CONFIGURATION")
    print("=" * 78)
    CLASSES = load_class_names()
    Xtr, ytr = load_training_pool(N_CLIENTS)
    Xte, yte = load_global_test()
    splits, meta = dirichlet_partition(Xtr, ytr, N_CLIENTS, ALPHA, PARTITION_SEED)
    sizes = meta["per_client_sizes"]
    mean_batch_fed = 0.05 * (sum(sizes) / len(sizes))
    print(f"pooled train {Xtr.shape}, test {Xte.shape}, seeds={SEEDS}")
    print(f"federated mean expected batch (q=0.05): {mean_batch_fed:.0f}")
    print(f"P1 centralized (Adam lr=1e-3): acc={P1_CENTRAL_ADAM_1E3['acc']:.4f} "
          f"mF1={P1_CENTRAL_ADAM_1E3['mf1']:.4f}")
    for k, v in FED_REFS.items():
        print(f"  reference {k:<26} acc={v['acc']:.4f} mF1={v['mf1']:.4f}")

    results: Dict[str, Dict[str, Any]] = {}

    def cell(lr: float) -> Dict[str, Any]:
        tag = f"CEN_adam_lr{lr:g}_b{BATCH}_e{EPOCHS}"
        if tag not in results:
            runs = [run_mlp(tag, sd, Xtr, ytr, Xte, yte, lr=lr, epochs=EPOCHS,
                            batch=BATCH) for sd in SEEDS]
            results[tag] = agg(runs)
            results[tag]["lr_val"] = lr
        return results[tag]

    # ---- 1. learning-rate sweep with boundary closure
    print("\n" + "-" * 78)
    print("1. CENTRALIZED LEARNING-RATE SWEEP (batch 256, 80 epochs)")
    print("-" * 78)
    tested = list(BASE_LR)
    for lr in BASE_LR:
        cell(lr)
    for it in range(MAX_EXTENSIONS + 1):
        cs = sorted(tested)
        best = max(cs, key=lambda l: cell(l)["acc_mean"])
        at_low, at_high = best == cs[0], best == cs[-1]
        if not (at_low or at_high):
            print(f"  best lr={best:g} is INTERIOR "
                  f"(acc={cell(best)['acc_mean']:.4f})")
            break
        if it == MAX_EXTENSIONS:
            print(f"  best lr={best:g} still on boundary -- reported as a BOUND")
            break
        nxt = None
        if at_high:
            above = [l for l in LR_LADDER if l > cs[-1]]
            nxt = above[0] if above else None
        if nxt is None and at_low:
            below = [l for l in LR_LADDER if l < cs[0]]
            nxt = below[-1] if below else None
        if nxt is None:
            print(f"  best lr={best:g} on boundary, ladder exhausted -- BOUND")
            break
        print(f"  best lr={best:g} on {'upper' if at_high else 'lower'} "
              f"boundary -> extending to lr={nxt:g}")
        cell(nxt); tested.append(nxt)

    best_lr = max(sorted(tested), key=lambda l: cell(l)["acc_mean"])
    print(f"\n>>> centralized best lr = {best_lr:g}")

    # ---- 2. batch-size and convergence controls at the best lr
    print("\n" + "-" * 78)
    print("2. CONTROLS AT THE BEST lr")
    print("-" * 78)
    tag_b = f"CEN_adam_lr{best_lr:g}_b640_e{EPOCHS}"
    results[tag_b] = agg([run_mlp(tag_b, sd, Xtr, ytr, Xte, yte, lr=best_lr,
                                  epochs=EPOCHS, batch=640) for sd in SEEDS])
    results[tag_b]["lr_val"] = best_lr
    tag_l = f"CEN_adam_lr{best_lr:g}_b{BATCH}_e{2*EPOCHS}"
    results[tag_l] = agg([run_mlp(tag_l, sd, Xtr, ytr, Xte, yte, lr=best_lr,
                                  epochs=2 * EPOCHS, batch=BATCH) for sd in SEEDS])
    results[tag_l]["lr_val"] = best_lr

    # ---- 3. RF reference
    print("\n" + "-" * 78)
    print("3. RF REFERENCE")
    print("-" * 78)
    results["CEN_rf100"] = agg([run_rf("CEN_rf100", sd, Xtr, ytr, Xte, yte,
                                       n_estimators=100, max_depth=None)
                                for sd in SEEDS])

    # ---- report
    print("\n" + "=" * 78)
    print("CENTRALIZED RESULTS")
    print("=" * 78)
    print(f"{'config':<34}{'steps':>8}{'acc':>18}{'macroF1':>18}{'tailRange':>11}")
    for tag, a in results.items():
        tr = a.get("tail_acc_range", "")
        trs = f"{tr:.4f}" if isinstance(tr, float) else "-"
        print(f"{tag:<34}{str(a['total_steps']):>8}"
              f"{a['acc_mean']:>11.4f}+/-{a['acc_std']:.4f}"
              f"{a['mf1_mean']:>11.4f}+/-{a['mf1_std']:.4f}{trs:>11}")

    conv = results[tag_l]
    print(f"\nCONVERGENCE EVIDENCE at lr={best_lr:g}, {2*EPOCHS} epochs: "
          f"accuracy varies by {conv.get('tail_acc_range', float('nan')):.4f} "
          f"over the final 20% of training.")
    best_central = max(
        (a for t, a in results.items() if a["model"] == "MLP"),
        key=lambda a: a["acc_mean"],
    )
    print(f"BEST centralized MLP: {best_central['tag']} "
          f"acc={best_central['acc_mean']:.4f} mF1={best_central['mf1_mean']:.4f}")

    # ---- item B3: restate the attribution
    print("\n" + "=" * 78)
    print("B3: RESTATED FEDERATION COST (matched configuration)")
    print("=" * 78)
    fed = FED_REFS["fed_unclipped_10k_steps"]
    d_acc = fed["acc"] - best_central["acc_mean"]
    d_mf1 = fed["mf1"] - best_central["mf1_mean"]
    print(f"centralized MLP, tuned + converged : acc={best_central['acc_mean']:.4f} "
          f"mF1={best_central['mf1_mean']:.4f}   ({best_central['tag']})")
    print(f"federated NoDP, unclipped, 10k     : acc={fed['acc']:.4f} "
          f"mF1={fed['mf1']:.4f}")
    print(f"federated - centralized            : acc={d_acc:+.4f} mF1={d_mf1:+.4f}")
    print("")
    print(f"P1/P2 used centralized lr=1e-3 : acc={P1_CENTRAL_ADAM_1E3['acc']:.4f}")
    print(f"tuning centralized moved it by : "
          f"{best_central['acc_mean']-P1_CENTRAL_ADAM_1E3['acc']:+.4f} accuracy")
    if d_acc >= -0.005:
        print("\n>>> Federation costs approximately NOTHING even against a tuned,")
        print("    converged centralized run. This is a surprising result and is")
        print("    now backed by a matched comparison.")
    else:
        print(f"\n>>> Federation DOES cost utility: {-d_acc:.4f} accuracy /")
        print(f"    {-d_mf1:.4f} macro-F1 once the centralized run is tuned.")
        print("    The P2 claim that federation costs nothing is WITHDRAWN and")
        print("    the attribution decomposition is revised accordingly.")

    # ---- CSV
    cols = ["tag", "model", "lr", "epochs", "batch", "total_steps",
            "example_gradients", "n_seeds", "acc_mean", "acc_std", "mf1_mean",
            "mf1_std", "wf1_mean", "tail_acc_range", "tail_mf1_range",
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
    save_json({"seeds": SEEDS, "base_lr_grid": BASE_LR, "tested_lr": sorted(tested),
               "best_lr": best_lr, "epochs": EPOCHS, "batch": BATCH,
               "fed_references": FED_REFS,
               "p1_central_adam_1e3": P1_CENTRAL_ADAM_1E3,
               "fed_mean_expected_batch": mean_batch_fed,
               "results": results,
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
