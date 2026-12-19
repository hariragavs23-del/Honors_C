"""
Cross-dataset generality: the corrected DP-SGD pipeline on CICIDS-2017.

Same pipeline, optimiser, aggregation, accountant and protocol as the
Edge-IIoTset matrix; only the dataset changes. CICIDS-2017 has 78 features
(vs 42), 5 classes ['Normal, DDoS, WebAttack, Malware, Reconnaissance'] and a
more severe class imbalance (WebAttack: 88 of 120,000 test rows). 3 seeds, as
in the paper's CICIDS protocol.

Rows: NoDP, Static-0.5, Static-1.0, Static-5.0 (a representative slice of the
privacy-utility curve, enough to confirm the Edge-IIoTset conclusions transfer).
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from experiments.dpsgd_v2 import calibrate_noise_multiplier
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, row_overlap_report, run_federated, save_json,
)

CICIDS_CLASSES = ["Normal", "DDoS", "WebAttack", "Malware", "Reconnaissance"]
SEEDS = [42, 123, 456]
EPSILONS = [0.5, 1.0, 5.0]
PARTITION_SEED, ALPHA, N_CLIENTS, N_ROUNDS = 42, 0.5, 10, 50
Q, LOCAL_EPOCHS, CLIP_NORM, DELTA = 0.05, 1.0, 1.0, 1e-5
OPTIMIZER, LR, MOMENTUM, WEIGHT_DECAY = "sgd", 0.5, 0.9, 1e-4
INPUT_DIM, N_CLASSES = 78, 5
CAPTURE_ROUNDS = (1, 25, 50)

V2 = _ROOT / "results" / "tables" / "v2"
V2.mkdir(parents=True, exist_ok=True)
LOG_PATH = V2 / "cicids_matrix_v2.log"
SUMMARY_CSV = V2 / "cicids_matrix_v2_summary.csv"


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
log = logging.getLogger("cicids")


def load_cicids():
    Xtr = np.load(_ROOT / "results" / "cicids_train_X.npy").astype(np.float32)
    ytr = np.load(_ROOT / "results" / "cicids_train_y.npy").astype(np.int64)
    Xte = np.load(_ROOT / "results" / "cicids_test_X.npy").astype(np.float32)
    yte = np.load(_ROOT / "results" / "cicids_test_y.npy").astype(np.int64)
    return Xtr, ytr, Xte, yte


def slug(s): return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def specs():
    out = [{"row": "NoDP", "use_dp": False, "eps": None}]
    for e in EPSILONS:
        out.append({"row": f"Static-{e}", "use_dp": True, "eps": float(e)})
    return out


def dist(y):
    u, c = np.unique(y, return_counts=True)
    return {CICIDS_CLASSES[int(i)]: int(n) for i, n in zip(u, c)}


def write_summary(loaded: Dict[str, List[Dict[str, Any]]]):
    cols = (["row", "epsilon_t", "n_seeds", "accuracy_mean", "accuracy_std",
             "macro_f1_mean", "macro_f1_std", "weighted_f1_mean", "weighted_f1_std",
             "cumulative_epsilon_mean"]
            + [f"{c}_f1_mean" for c in CICIDS_CLASSES])
    lines = [",".join(cols)]
    for sp in specs():
        rs = loaded.get(sp["row"], [])
        if not rs:
            continue
        fin = [r["final"] for r in rs]
        def m(k): return float(np.mean([f[k] for f in fin]))
        def s(k): return float(np.std([f[k] for f in fin]))
        row = [sp["row"], "" if sp["eps"] is None else f"{sp['eps']:g}", str(len(rs)),
               f"{m('accuracy'):.6f}", f"{s('accuracy'):.6f}",
               f"{m('macro_f1'):.6f}", f"{s('macro_f1'):.6f}",
               f"{m('weighted_f1'):.6f}", f"{s('weighted_f1'):.6f}",
               f"{m('cumulative_epsilon'):.6f}"]
        row += [f"{float(np.mean([f['per_class_f1'][c] for f in fin])):.6f}"
                for c in CICIDS_CLASSES]
        lines.append(",".join(row))
    SUMMARY_CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    print("\n" + "=" * 78)
    print("CICIDS-2017 cross-dataset matrix (corrected pipeline)")
    print("=" * 78)
    Xtr, ytr, Xte, yte = load_cicids()
    print(f"train {Xtr.shape} test {Xte.shape}")
    print(f"train dist: {dist(ytr)}")
    print(f"test  dist: {dist(yte)}")
    splits, meta = dirichlet_partition(Xtr, ytr, N_CLIENTS, ALPHA, PARTITION_SEED)
    print(f"per-client sizes: {meta['per_client_sizes']}")
    ov = row_overlap_report(Xte, splits)
    print(f"row overlap: {ov['train_rows_matching_test']}/{ov['total_train_rows']} "
          f"= {ov['overlap_frac']*100:.4f}%")
    steps = int(round(LOCAL_EPOCHS / Q))
    for e in EPSILONS:
        z = calibrate_noise_multiplier(e, Q, steps, DELTA)
        print(f"  eps_t={e:<4g} -> z={z:.4f}")

    integrity = {"class_order": CICIDS_CLASSES, "partition_meta": meta,
                 "row_overlap": ov, "test_class_dist": dist(yte)}

    loaded: Dict[str, List[Dict[str, Any]]] = {s["row"]: [] for s in specs()}
    for sp in specs():
        for sd in SEEDS:
            p = V2 / f"v2_cicids_{slug(sp['row'])}_seed{sd}.json"
            if p.exists():
                loaded[sp["row"]].append(json.loads(p.read_text(encoding="utf-8")))
    write_summary(loaded)

    total = len(specs()) * len(SEEDS)
    done = sum(len(v) for v in loaded.values())
    t0 = time.perf_counter()
    for sp in specs():
        for sd in SEEDS:
            p = V2 / f"v2_cicids_{slug(sp['row'])}_seed{sd}.json"
            if p.exists():
                continue
            cfg = RunConfig(
                name=f"CICIDS-{sp['row']}", use_dp=sp["use_dp"], epsilon_t=sp["eps"],
                q=Q, local_epochs=LOCAL_EPOCHS, clip_norm=CLIP_NORM, delta=DELTA,
                optimizer=OPTIMIZER, lr=LR, momentum=MOMENTUM,
                weight_decay=WEIGHT_DECAY, n_rounds=N_ROUNDS,
                input_dim=INPUT_DIM, n_classes=N_CLASSES,
            )
            print(f"\n+--- {sp['row']} seed={sd} ({done+1}/{total}) ---+")
            r = run_federated(
                seed=sd, cfg=cfg, client_splits=splits, X_test=Xte, y_test=yte,
                class_names=CICIDS_CLASSES, capture_step_diag_rounds=CAPTURE_ROUNDS,
                integrity=integrity, log=log, progress_every=10,
            )
            save_json(r, p)
            loaded[sp["row"]].append(r)
            write_summary(loaded)
            done += 1
            fin = r["final"]
            log.info("[done] CICIDS %s seed=%d acc=%.4f mF1=%.4f cumEps=%.3f %.0fs | %d/%d",
                     sp["row"], sd, fin["accuracy"], fin["macro_f1"],
                     fin["cumulative_epsilon"], r["wallclock_seconds"], done, total)

    write_summary(loaded)
    print("\n" + "=" * 78)
    print(f"CICIDS matrix done in {(time.perf_counter()-t0)/60:.1f} min")
    print(SUMMARY_CSV.read_text(encoding="utf-8"))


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
