"""
Rule-based adaptive-epsilon comparators on the corrected DP-SGD core.

These are the non-learned adaptive baselines. Each rule is a fixed function
    state s_t = (acc_t, rho_t, tau_t, kappa_t, phi_t)  ->  epsilon_t
run through the SAME DQNEnvV2 the DQN uses (same DP-SGD, same accountant, same
budget, same masking), so a rule and the DQN differ only in how the action is
chosen. Every rule respects the privacy budget via the same affordability mask
the DQN uses: the requested epsilon is lowered to the largest affordable action
not exceeding it (or the cheapest affordable action if none qualifies).

Rules
-----
- Threat-reactive (the paper's stated motivation, Eq. 5's 150*tau term): spend
  more when the round's attack fraction tau_t is high. Tests whether reacting
  to threat intensity actually helps on Edge-IIoTset.
- Progress (back-loaded): epsilon rises with episode progress phi_t. Encodes
  the oracle finding that spending late beats spending early.
- Budget-proportional (front-loaded): epsilon scales with remaining budget
  rho_t -- spend freely early, taper as the budget depletes.
- Accuracy-reactive: spend more while accuracy is low, taper as it rises.

Each rule x 5 seeds, full scale, 50 rounds, budget = 2.0 (matched to the DQN).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.class_utils import load_class_names
from experiments.fed_runner_v2 import (
    dirichlet_partition, load_global_test, load_training_pool, save_json,
)
from reinforcement.dqn_env_v2 import EPSILON_ACTIONS, DQNEnvV2

SEEDS = [42, 123, 456, 789, 2024]
PARTITION_SEED, ALPHA, N_CLIENTS, N_ROUNDS = 42, 0.5, 10, 50
BUDGET = 2.0

V2 = _ROOT / "results" / "tables" / "v2"
V2.mkdir(parents=True, exist_ok=True)
LOG_PATH = V2 / "rule_based_v2.log"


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
log = logging.getLogger("rule")

A = list(EPSILON_ACTIONS)  # [0.1, 0.5, 1.0, 2.0, 5.0]


# --- rules: state -> desired epsilon (in A). Budget masking is applied after.
def rule_threat(s: np.ndarray) -> float:
    tau = float(s[2])
    if tau >= 0.85:
        return 2.0
    if tau >= 0.80:
        return 1.0
    if tau >= 0.50:
        return 0.5
    return 0.1


def rule_progress(s: np.ndarray) -> float:
    phi = float(s[4])
    if phi < 0.5:
        return 0.1
    if phi < 0.8:
        return 0.5
    return 2.0


def rule_budget(s: np.ndarray) -> float:
    rho = float(s[1])
    if rho > 0.66:
        return 2.0
    if rho > 0.33:
        return 0.5
    return 0.1


def rule_accuracy(s: np.ndarray) -> float:
    acc = float(s[0])
    if acc < 0.60:
        return 2.0
    if acc < 0.70:
        return 1.0
    return 0.5


RULES: Dict[str, Callable[[np.ndarray], float]] = {
    "Rule-Threat": rule_threat,
    "Rule-Progress": rule_progress,
    "Rule-Budget": rule_budget,
    "Rule-Accuracy": rule_accuracy,
}


def masked_choice(desired_eps: float, mask: np.ndarray) -> int:
    """Largest affordable action <= desired; else cheapest affordable."""
    di = A.index(min(A, key=lambda e: abs(e - desired_eps)))
    for j in range(di, -1, -1):          # walk down from desired
        if mask[j]:
            return j
    for j in range(len(A)):              # else cheapest affordable
        if mask[j]:
            return j
    return 0


def run_rule(name: str, fn, seed: int, splits, Xt, yt, cn) -> Dict[str, Any]:
    env = DQNEnvV2(
        splits, Xt, yt, class_names=cn, n_rounds=N_ROUNDS,
        privacy_budget=BUDGET, base_seed=seed, reward_mode="paper_eq5",
    )
    s, _ = env.reset(seed=seed)
    for _t in range(N_ROUNDS):
        a = masked_choice(fn(s), env.affordable_mask())
        s, _r, done, _, _ = env.step(a)
        if done:
            break
    return env.episode_summary()


def main() -> None:
    print("\n" + "=" * 78)
    print(f"RULE-BASED ADAPTIVE COMPARATORS (budget {BUDGET}, 50 rounds)")
    print("=" * 78)
    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    cn = load_class_names()

    all_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for name, fn in RULES.items():
        for sd in SEEDS:
            p = V2 / f"v2_{name.replace('-', '_')}_seed{sd}.json"
            if p.exists():
                all_rows.append(json.loads(p.read_text(encoding="utf-8")))
                log.info("[resume] %s", p.name)
                continue
            r = run_rule(name, fn, sd, splits, Xt, yt, cn)
            r["rule"] = name
            r["seed"] = sd
            save_json(r, p)
            all_rows.append(r)
            log.info("[done] %s seed=%d acc=%.4f mF1=%.4f cumEps=%.3f skip=%d hist=%s",
                     name, sd, r["final_accuracy"], r["final_macro_f1"],
                     r["final_cumulative_epsilon"], r["n_skipped_rounds"],
                     r["action_histogram"])

    print("\n" + "=" * 78)
    print("SUMMARY (mean +/- std over seeds)")
    print("=" * 78)
    print(f"{'rule':<16}{'acc':>18}{'macroF1':>18}{'cumEps':>9}{'meanEps_t':>11}{'skip':>6}")
    summary = []
    for name in RULES:
        rs = [r for r in all_rows if r.get("rule") == name]
        if not rs:
            continue
        acc = [r["final_accuracy"] for r in rs]
        mf = [r["final_macro_f1"] for r in rs]
        ce = [r["final_cumulative_epsilon"] for r in rs]
        me = [r["mean_epsilon_t"] for r in rs]
        sk = [r["n_skipped_rounds"] for r in rs]
        print(f"{name:<16}{np.mean(acc):>11.4f}+/-{np.std(acc):.4f}"
              f"{np.mean(mf):>11.4f}+/-{np.std(mf):.4f}"
              f"{np.mean(ce):>9.3f}{np.mean(me):>11.3f}{np.mean(sk):>6.1f}")
        summary.append({
            "rule": name, "n_seeds": len(rs),
            "accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc)),
            "macro_f1_mean": float(np.mean(mf)), "macro_f1_std": float(np.std(mf)),
            "cum_epsilon_mean": float(np.mean(ce)),
            "mean_epsilon_t": float(np.mean(me)),
            "mean_skipped": float(np.mean(sk)),
            "per_class_f1_mean": {
                c: float(np.mean([r["final_per_class_f1"][c] for r in rs]))
                for c in cn
            },
        })
    save_json({"budget": BUDGET, "summary": summary}, V2 / "rule_based_v2_summary.json")
    print(f"\ntotal wallclock {(time.perf_counter()-t0)/60:.1f} min")
    print(f"saved {V2/'rule_based_v2_summary.json'}")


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
