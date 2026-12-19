"""
DQN-Adaptive row on the corrected DP-SGD core.

Two phases, because a full-scale episode costs ~12 min and DQN training needs
hundreds of episodes:

  PHASE A (train)     : the controller is trained on a REDUCED environment
                        (each client subsampled to `TRAIN_SUBSAMPLE` rows), so
                        an episode costs seconds instead of minutes. The
                        state/action/reward semantics, the DP mechanism, the
                        accountant and the budget are all identical to the
                        full-scale environment -- only the amount of data per
                        client changes.
  PHASE B (evaluate)  : the learned greedy policy is deployed on the FULL-scale
                        environment (all 126,237 training rows, full 31,563-row
                        test set, 50 rounds) once per seed. Those are the
                        numbers reported for the DQN-Adaptive row.

This train-cheap / evaluate-at-full-fidelity split is a compute decision and is
reported as such. Nothing about the mechanism or the accounting differs between
the phases.

Budget (default 2.0, override with --budget). With correct accounting the
measured static curve is: eps_t=0.1 -> cum 0.79 (acc 0.657), 0.5 -> 3.48
(0.731), 1.0 -> 5.97 (0.736 == NoDP), 5.0 -> 21.5 (0.738). The curve is FLAT
above eps_t ~ 0.5, so a loose budget leaves no headroom for adaptive
allocation. Budget 2.0 sits in the STEEP region -- constant 0.1 fits (0.79)
but constant 0.5 does not (3.48) -- so the agent must genuinely allocate, and
the matched-budget static comparator is the best constant policy costing
<= 2.0.

Epsilon-greedy decay: paper Table I lists 0.993 per episode, which over 200
episodes only reaches 0.993^200 = 0.245 -- i.e. it never stops exploring. Here
the decay is derived from the episode count so that exploration anneals to
epsilon_end by ~70% of training. Documented deviation.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Limit threads so this can run alongside the static matrix.
_TH = os.environ.get("DQN_THREADS", "6")
os.environ.setdefault("OMP_NUM_THREADS", _TH)
os.environ.setdefault("MKL_NUM_THREADS", _TH)

import numpy as np
import torch

torch.set_num_threads(int(_TH))

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.class_utils import load_class_names  # noqa: E402
from experiments.fed_runner_v2 import (  # noqa: E402
    dirichlet_partition, load_global_test, load_training_pool, save_json,
)
from reinforcement.agent import DQNAgent  # noqa: E402
from reinforcement.dqn_env_v2 import EPSILON_ACTIONS, DQNEnvV2  # noqa: E402

# ---- Experimental spec
SEEDS = [42, 123, 456, 789, 2024]
PARTITION_SEED = 42
ALPHA = 0.5
N_CLIENTS = 10
N_ROUNDS = 50
# Budget chosen from the measured static privacy-utility curve. With correct
# accounting, constant policies over 50 rounds cost:
#   eps_t=0.1 -> 0.79 (acc 0.657) | 0.5 -> 3.48 (acc 0.731) | 1.0 -> 5.97 (0.736)
# and the curve is FLAT above eps_t~0.5 (Static-1.0 already matches NoDP). A
# loose budget therefore leaves nothing for adaptive allocation to exploit.
# Budget 2.0 sits in the STEEP region: constant 0.1 fits, constant 0.5 does
# not, so the agent must genuinely allocate across rounds.
BUDGET = 2.0

# training config -- identical to the static matrix
Q = 0.05
LOCAL_EPOCHS = 1.0
CLIP_NORM = 1.0
DELTA = 1e-5
OPTIMIZER = "sgd"
LR = 0.5
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4

# DQN hyperparameters (paper Table I)
DQN_LR = 0.003
GAMMA = 0.99
BATCH = 32
BUFFER = 10_000
EPS_START, EPS_END = 1.0, 0.05
TARGET_UPDATE_EVERY = 10          # episodes

TRAIN_EPISODES = 50
# 0 == train at FULL scale (no train/eval domain gap). The exact ghost-norm
# clipping backend made a full-scale 50-round episode cost ~1 min, so the
# reduced-scale training phase that an earlier draft needed is unnecessary.
TRAIN_SUBSAMPLE = 0

TABLES = _ROOT / "results" / "tables" / "v2"
MODELS = _ROOT / "results" / "models" / "v2"
TABLES.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)
LOG_PATH = TABLES / "dqn_v2.log"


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
log = logging.getLogger("dqn")


def select_action_masked(agent, state, mask, explore: bool) -> int:
    """epsilon-greedy / greedy action choice restricted to affordable actions.

    Q-values for masked-out actions are set to -inf before the argmax, and
    exploration samples uniformly from the affordable set. This is the standard
    treatment of an infeasible-action set; it is what prevents the agent from
    locking onto an action it can never pay for.
    """
    valid = np.flatnonzero(mask)
    if valid.size == 0:
        return 0
    if explore and np.random.random() < agent.epsilon:
        return int(np.random.choice(valid))
    with torch.no_grad():
        q = agent.q_network(
            torch.FloatTensor(state).unsqueeze(0).to(agent.device)
        ).cpu().numpy().ravel()
    q_masked = np.where(mask, q, -np.inf)
    return int(np.argmax(q_masked))


def subsample(splits, n, seed):
    """Subsample each client to n rows. n<=0 returns the splits unchanged."""
    if not n or n <= 0:
        return splits
    rng = np.random.default_rng(seed)
    out = []
    for X, y in splits:
        if len(X) > n:
            i = rng.choice(len(X), n, replace=False)
            out.append((X[i], y[i]))
        else:
            out.append((X, y))
    return out


def make_env(splits, Xt, yt, cn, base_seed, budget, reward_mode="paper_eq5"):
    return DQNEnvV2(
        splits, Xt, yt, class_names=cn, n_rounds=N_ROUNDS, q=Q,
        local_epochs=LOCAL_EPOCHS, clip_norm=CLIP_NORM, delta=DELTA,
        optimizer=OPTIMIZER, lr=LR, momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY, privacy_budget=budget, base_seed=base_seed,
        reward_mode=reward_mode,
    )


def train_one_seed(seed, splits_small, Xt, yt, cn, episodes, budget,
                   reward_mode="paper_eq5",
                   mask_actions: bool = False) -> Tuple[DQNAgent, Dict]:
    decay = float(np.exp(np.log(EPS_END) / max(1, int(0.7 * episodes))))
    agent = DQNAgent(
        state_size=5, action_size=len(EPSILON_ACTIONS),
        learning_rate=DQN_LR, gamma=GAMMA,
        epsilon_start=EPS_START, epsilon_end=EPS_END, epsilon_decay=decay,
        buffer_size=BUFFER, batch_size=BATCH,
    )
    torch.manual_seed(seed); np.random.seed(seed)
    env = make_env(splits_small, Xt, yt, cn, base_seed=seed, budget=budget,
                   reward_mode=reward_mode)

    hist: List[Dict[str, Any]] = []
    log.info("PHASE A seed=%d: %d episodes, eps decay=%.5f, subsample=%d/client",
             seed, episodes, decay, TRAIN_SUBSAMPLE)
    t0 = time.perf_counter()
    for ep in range(1, episodes + 1):
        s, _ = env.reset(seed=seed)
        total_r, losses = 0.0, []
        for _t in range(N_ROUNDS):
            if mask_actions:
                a = select_action_masked(agent, s, env.affordable_mask(), True)
            else:
                a = agent.select_action(s, explore=True)
            s2, r, done, _, _ = env.step(a)
            agent.store_transition(s, a, r, s2, done)
            l = agent.train()
            if l is not None:
                losses.append(l)
            s = s2
            total_r += r
            if done:
                break
        agent.decay_epsilon()
        if ep % TARGET_UPDATE_EVERY == 0:
            agent.update_target_network()
        summ = env.episode_summary()
        hist.append({
            "episode": ep, "total_reward": total_r,
            "epsilon_greedy": agent.epsilon,
            "mean_loss": float(np.mean(losses)) if losses else None,
            "final_accuracy": summ["final_accuracy"],
            "final_macro_f1": summ["final_macro_f1"],
            "final_cumulative_epsilon": summ["final_cumulative_epsilon"],
            "n_skipped_rounds": summ["n_skipped_rounds"],
            "action_histogram": summ["action_histogram"],
            "mean_epsilon_t": summ["mean_epsilon_t"],
        })
        if ep % 10 == 0 or ep == 1:
            el = time.perf_counter() - t0
            log.info(
                "  seed=%d ep%03d/%d R=%.1f eg=%.3f acc=%.4f mF1=%.4f "
                "cumEps=%.2f skip=%d meanEps=%.2f hist=%s (%.1f min, %.1fs/ep)",
                seed, ep, episodes, total_r, agent.epsilon,
                summ["final_accuracy"], summ["final_macro_f1"],
                summ["final_cumulative_epsilon"], summ["n_skipped_rounds"],
                summ["mean_epsilon_t"], summ["action_histogram"],
                el / 60, el / ep,
            )
    return agent, {"history": hist, "epsilon_decay": decay,
                   "train_wallclock_s": time.perf_counter() - t0}


def evaluate_policy(agent, seed, splits_full, Xt, yt, cn, budget,
                    reward_mode="paper_eq5",
                    mask_actions: bool = False) -> Dict[str, Any]:
    log.info("PHASE B seed=%d: greedy policy on FULL-scale env", seed)
    env = make_env(splits_full, Xt, yt, cn, base_seed=seed, budget=budget,
                   reward_mode=reward_mode)
    s, _ = env.reset(seed=seed)
    t0 = time.perf_counter()
    for t in range(N_ROUNDS):
        if mask_actions:
            a = select_action_masked(agent, s, env.affordable_mask(), False)
        else:
            a = agent.select_action(s, explore=False)   # greedy / deployed
        s, r, done, _, info = env.step(a)
        rec = info["record"]
        if (t + 1) % 5 == 0 or t == 0:
            log.info(
                "  r%02d eps_t=%.2g z=%.3f acc=%.4f mF1=%.4f cumEps=%.3f "
                "rho=%.3f tau=%.3f kap=%.3f R=%.1f skip=%s",
                rec.round, rec.epsilon_t, rec.noise_multiplier_z, rec.accuracy,
                rec.macro_f1, rec.cumulative_epsilon, rec.rho_t, rec.tau_t,
                rec.kappa_t, rec.reward, rec.skipped_no_budget,
            )
        if done:
            break
    out = env.episode_summary()
    out["eval_wallclock_s"] = time.perf_counter() - t0
    out["seed"] = seed
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=TRAIN_EPISODES)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--tag", type=str, default=None,
                    help="suffix for artifact names, e.g. 'b2'")
    ap.add_argument("--reward", type=str, default="paper_eq5",
                    choices=["paper_eq5", "delta_acc"])
    ap.add_argument("--mask-actions", action="store_true",
                    help="restrict the action set to budget-affordable actions")
    ap.add_argument("--skip-existing", action="store_true", default=True)
    args = ap.parse_args()
    budget = float(args.budget)
    tag = args.tag or (
        f"b{budget:g}"
        + ("" if args.reward == "paper_eq5" else f"_{args.reward}")
        + ("_masked" if args.mask_actions else "")
    )

    print("\n" + "=" * 78)
    print("DQN-ADAPTIVE v2 (corrected DP-SGD core)")
    print("=" * 78)
    print(f"seeds={args.seeds} episodes={args.episodes} budget={budget}")
    print(f"action set (Eq. 4) = {list(EPSILON_ACTIONS)}")
    print(f"env: q={Q} steps/round={int(round(LOCAL_EPOCHS/Q))} rounds={N_ROUNDS} "
          f"opt={OPTIMIZER} lr={LR} C={CLIP_NORM} delta={DELTA}")
    print(f"DQN: lr={DQN_LR} gamma={GAMMA} batch={BATCH} buffer={BUFFER} "
          f"target_update_every={TARGET_UPDATE_EVERY} eps {EPS_START}->{EPS_END}")
    print("train scale=" + ("FULL (no domain gap)" if not TRAIN_SUBSAMPLE
                            else f"{TRAIN_SUBSAMPLE}/client")
          + ", eval=FULL scale")
    print(f"threads={_TH}")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits_full, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    cn = load_class_names()
    splits_small = subsample(splits_full, TRAIN_SUBSAMPLE, PARTITION_SEED)
    print(f"\nfull per-client sizes    : {meta['per_client_sizes']}")
    print(f"reduced per-client sizes : {[len(s[1]) for s in splits_small]}")

    all_eval: List[Dict[str, Any]] = []
    for sd in args.seeds:
        ev_path = TABLES / f"v2_DQN_Adaptive_{tag}_seed{sd}.json"
        if ev_path.exists() and args.skip_existing:
            all_eval.append(json.loads(ev_path.read_text(encoding="utf-8")))
            log.info("[resume] %s", ev_path.name)
            continue

        agent, tr = train_one_seed(
            sd, splits_small, Xt, yt, cn, args.episodes, budget, args.reward,
            args.mask_actions)
        agent.save_model(str(MODELS / f"dqn_v2_{tag}_seed{sd}.pt"))
        save_json(tr, TABLES / f"v2_DQN_train_history_{tag}_seed{sd}.json")

        ev = evaluate_policy(agent, sd, splits_full, Xt, yt, cn, budget,
                             args.reward, args.mask_actions)
        ev["reward_mode"] = args.reward
        ev["mask_actions"] = bool(args.mask_actions)
        ev["train_summary"] = {
            "episodes": args.episodes,
            "epsilon_decay": tr["epsilon_decay"],
            "train_wallclock_s": tr["train_wallclock_s"],
            "final_train_epsilon_greedy": agent.epsilon,
            "last10_mean_reward": float(
                np.mean([h["total_reward"] for h in tr["history"][-10:]])
            ),
            "first10_mean_reward": float(
                np.mean([h["total_reward"] for h in tr["history"][:10]])
            ),
        }
        save_json(ev, ev_path)
        all_eval.append(ev)
        log.info(
            "[done] seed=%d acc=%.4f mF1=%.4f cumEps=%.3f skipped=%d hist=%s",
            sd, ev["final_accuracy"], ev["final_macro_f1"],
            ev["final_cumulative_epsilon"], ev["n_skipped_rounds"],
            ev["action_histogram"],
        )

    # ---- summary
    print("\n" + "=" * 78)
    print("DQN-ADAPTIVE SUMMARY (full-scale greedy evaluation)")
    print("=" * 78)
    print(f"{'seed':>6} {'acc':>7} {'macroF1':>8} {'wtdF1':>7} {'cumEps':>8} "
          f"{'meanEps_t':>10} {'skip':>5}")
    for e in all_eval:
        print(f"{e['seed']:>6} {e['final_accuracy']:>7.4f} "
              f"{e['final_macro_f1']:>8.4f} {e['final_weighted_f1']:>7.4f} "
              f"{e['final_cumulative_epsilon']:>8.3f} "
              f"{e['mean_epsilon_t']:>10.3f} {e['n_skipped_rounds']:>5}")
    if all_eval:
        acc = [e["final_accuracy"] for e in all_eval]
        mf1 = [e["final_macro_f1"] for e in all_eval]
        ce = [e["final_cumulative_epsilon"] for e in all_eval]
        print(f"\nmean +/- std over {len(all_eval)} seeds:")
        print(f"  accuracy   : {np.mean(acc):.4f} +/- {np.std(acc):.4f}")
        print(f"  macro F1   : {np.mean(mf1):.4f} +/- {np.std(mf1):.4f}")
        print(f"  cum epsilon: {np.mean(ce):.3f} +/- {np.std(ce):.3f}  "
              f"(budget {budget})")
        save_json({"per_seed": all_eval, "budget": budget,
                   "episodes": args.episodes,
                   "action_set": list(EPSILON_ACTIONS)},
                  TABLES / f"dqn_v2_summary_{tag}.json")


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
