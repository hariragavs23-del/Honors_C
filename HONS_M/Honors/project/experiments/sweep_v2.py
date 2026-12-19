"""
Config sweep on the corrected DP-SGD core.

Purpose: choose (sampling rate q, local epochs, optimiser/lr, clip norm C)
ONCE, on seed 42 at reduced rounds, before spending compute on the 5-seed
matrix. Selection criterion: utility at the HARD privacy setting
(eps_t = 1.0 per round) without wrecking the NoDP ceiling.

Theory being tested: with correct per-example clipping the privatised
gradient is (sum of clipped grads + N(0,(zC)^2)) / (q*N_c), so
    noise : signal  ~  z*sqrt(d) / (q*N_c)
and z is fixed by the accountant given (q, steps_per_round=E/q, eps_t).
Larger q therefore means bigger batches AND fewer steps to compose, both
of which should help. Verified here rather than assumed.

All configs share: Dirichlet(0.5, seed 42) partition, full 126,237-row pool,
full 31,563-row test set, delta=1e-5, dropout disabled, weighted FedAvg.
"""

from __future__ import annotations

import itertools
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

from data.class_utils import class_distribution, load_class_names
from experiments.dpsgd_v2 import calibrate_noise_multiplier
from experiments.fed_runner_v2 import (
    RunConfig,
    dirichlet_partition,
    load_global_test,
    load_training_pool,
    row_overlap_report,
    run_federated,
    save_json,
)

TABLES = _ROOT / "results" / "tables"
LOG_PATH = TABLES / "sweep_v2.log"
OUT_JSON = TABLES / "sweep_v2_results.json"
TABLES.mkdir(parents=True, exist_ok=True)

SEED = 42
N_ROUNDS = 15
ALPHA = 0.5
N_CLIENTS = 10


class _Tee:
    def __init__(self, *s):
        self.s = s

    def write(self, d):
        for x in self.s:
            x.write(d)
            x.flush()

    def flush(self):
        for x in self.s:
            x.flush()


_f = open(LOG_PATH, "w", encoding="utf-8")
_so, _se = sys.stdout, sys.stderr
sys.stdout = _Tee(_so, _f)
sys.stderr = _Tee(_se, _f)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)], force=True,
)
log = logging.getLogger("sweep")


# (label, q, local_epochs, optimizer, lr, clip_norm)
CANDIDATES = [
    ("q05_E1_adam1e-3_C1",   0.05, 1.0, "adam", 1e-3, 1.0),
    ("q05_E1_adam3e-3_C1",   0.05, 1.0, "adam", 3e-3, 1.0),
    ("q10_E1_adam1e-3_C1",   0.10, 1.0, "adam", 1e-3, 1.0),
    ("q02_E1_adam1e-3_C1",   0.02, 1.0, "adam", 1e-3, 1.0),
    ("q05_E2_adam1e-3_C1",   0.05, 2.0, "adam", 1e-3, 1.0),
    ("q05_E1_adam1e-3_C05",  0.05, 1.0, "adam", 1e-3, 0.5),
    ("q05_E1_sgd05_C1",      0.05, 1.0, "sgd",  0.5,  1.0),
]
HARD_EPS = 1.0     # selection criterion
EASY_EPS = 9.68    # sanity


def main() -> None:
    print("=" * 78)
    print("CONFIG SWEEP (corrected DP-SGD core)")
    print("=" * 78)
    print(f"seed={SEED} rounds={N_ROUNDS} alpha={ALPHA} n_clients={N_CLIENTS}")
    print(f"selection criterion: accuracy / macro-F1 at eps_t={HARD_EPS} per round")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, SEED)
    cn = load_class_names()
    print(f"\npool={X.shape} test={Xt.shape}")
    print(f"per-client sizes: {meta['per_client_sizes']}")
    print(f"test class dist : {class_distribution(yt)}")
    ov = row_overlap_report(Xt, splits)
    print(f"row overlap     : {ov['train_rows_matching_test']}/{ov['total_train_rows']}"
          f" = {ov['overlap_frac']*100:.4f}%  "
          f"(test internal dups {ov['n_test_internal_duplicates']}/{ov['n_test_rows']})")

    # Pre-flight: what z / noise:signal each candidate implies
    print("\nPRE-FLIGHT (analytic):")
    hdr = (f"{'label':<24} {'steps':>6} {'z@1.0':>9} {'z@9.68':>9} "
           f"{'n/s small':>10} {'n/s big':>9}")
    print(hdr)
    d = 52485
    small, big = min(meta["per_client_sizes"]), max(meta["per_client_sizes"])
    for (lab, q, E, opt, lr, C) in CANDIDATES:
        st = max(1, int(round(E / q)))
        z1 = calibrate_noise_multiplier(HARD_EPS, q, st, 1e-5)
        z9 = calibrate_noise_multiplier(EASY_EPS, q, st, 1e-5)
        ns_s = z1 * np.sqrt(d) / (q * small)
        ns_b = z1 * np.sqrt(d) / (q * big)
        print(f"{lab:<24} {st:>6} {z1:>9.4f} {z9:>9.4f} {ns_s:>10.2f} {ns_b:>9.2f}")

    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for (lab, q, E, opt, lr, C) in CANDIDATES:
        for row_name, eps_t, use_dp in [
            ("NoDP", None, False),
            (f"Static-{HARD_EPS}", HARD_EPS, True),
        ]:
            cfg = RunConfig(
                name=f"{lab}|{row_name}", use_dp=use_dp, epsilon_t=eps_t,
                q=q, local_epochs=E, clip_norm=C, optimizer=opt, lr=lr,
                n_rounds=N_ROUNDS,
            )
            print("\n" + "-" * 78)
            print(f"RUN {cfg.name}  (steps/round={cfg.steps_per_round})")
            print("-" * 78)
            r = run_federated(
                seed=SEED, cfg=cfg, client_splits=splits,
                X_test=Xt, y_test=yt, class_names=cn, log=log,
                progress_every=3,
            )
            fin = r["final"]
            results.append({
                "label": lab, "row": row_name, "q": q, "local_epochs": E,
                "optimizer": opt, "lr": lr, "clip_norm": C,
                "steps_per_round": cfg.steps_per_round,
                "final_accuracy": fin["accuracy"],
                "final_macro_f1": fin["macro_f1"],
                "final_weighted_f1": fin["weighted_f1"],
                "best_accuracy": r["best_accuracy"],
                "cumulative_epsilon": fin["cumulative_epsilon"],
                "mean_noise_to_signal": fin["mean_noise_to_signal"],
                "mean_frac_clipped": fin["mean_frac_clipped"],
                "per_class_f1": fin["per_class_f1"],
                "wallclock_seconds": r["wallclock_seconds"],
                "accuracy_trace": [x["accuracy"] for x in r["per_round"]],
            })
            save_json({"results": results, "partition_meta": meta,
                       "row_overlap": ov}, OUT_JSON)

    # ---- Summary
    print("\n" + "=" * 78)
    print(f"SWEEP SUMMARY (after {N_ROUNDS} rounds)")
    print("=" * 78)
    print(f"{'label':<24} {'row':<14} {'acc':>7} {'macroF1':>8} {'wtdF1':>7} "
          f"{'cumEps':>8} {'n/s':>7} {'clip%':>6} {'sec':>7}")
    for r in results:
        print(f"{r['label']:<24} {r['row']:<14} {r['final_accuracy']:>7.4f} "
              f"{r['final_macro_f1']:>8.4f} {r['final_weighted_f1']:>7.4f} "
              f"{r['cumulative_epsilon']:>8.3f} {r['mean_noise_to_signal']:>7.2f} "
              f"{r['mean_frac_clipped']*100:>6.1f} {r['wallclock_seconds']:>7.0f}")

    print("\nRanked by macro-F1 at the hard setting (eps_t=1.0):")
    hard = [r for r in results if r["row"] != "NoDP"]
    for i, r in enumerate(sorted(hard, key=lambda z: -z["final_macro_f1"]), 1):
        print(f"  {i}. {r['label']:<24} macroF1={r['final_macro_f1']:.4f} "
              f"acc={r['final_accuracy']:.4f} cumEps={r['cumulative_epsilon']:.3f}")

    print("\nNoDP ceiling by config:")
    for r in sorted([x for x in results if x["row"] == "NoDP"],
                    key=lambda z: -z["final_macro_f1"]):
        print(f"  {r['label']:<24} acc={r['final_accuracy']:.4f} "
              f"macroF1={r['final_macro_f1']:.4f}")

    print(f"\ntotal sweep wallclock: {time.perf_counter()-t0:.0f}s")
    print(f"saved: {OUT_JSON}")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    finally:
        try:
            sys.stdout, sys.stderr = _so, _se
            _f.flush(); _f.close()
        except Exception:
            pass
        sys.exit(code)
