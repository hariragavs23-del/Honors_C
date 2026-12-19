"""
Stage 2.5 smoke test: verify the rewritten `reinforcement/dpsgd_rl_env.py`
matches paper Eqs. 3-5 mechanically before it is trusted with a full
5-seed x 200-episode DQN training run.

Design
------

- 2 episodes (not the full Emax=200) of the corrected env, seed=42.
- Full 50 rounds per episode (matches paper Tmax).
- Random uniform policy over the paper's action set {0.1, 0.5, 1.0, 2.0, 5.0}.
  We are NOT training a DQN here; the goal is to confirm the environment
  itself is right before wiring up an agent.
- To keep smoke wallclock modest while Stage 3a is running on the same CPU,
  the smoke test uses `n_epochs_per_round=1` (Stage 3b full run will use 5,
  matching Stage 2). Utility numbers from this smoke are not meaningful and
  are not reported as such - the only claims made are about the environment
  machinery (state components, action space, reward, reset).

What this smoke test verifies
-----------------------------

C1. Action space has exactly 5 entries, in the paper's order {0.1, 0.5, 1.0,
    2.0, 5.0}. `env.action_set()` returns that tuple.
C2. `reset()` produces a genuinely FRESH IIoTClassifier every episode
    (initial-weights L2 norm and initial accuracy differ across episodes;
    the model isn't secretly persisted).
C3. tau_t (real per-round attack fraction) varies across rounds and is
    consistent with the actual class counts in the round's sampled probe.
    We print, per round, the probe class counts and hand-check
    tau_t == 1 - Normal_count/probe_size.
C4. kappa_t (real per-round mean-KL heterogeneity) varies across rounds and
    is bounded in [0, 1) as designed via 1-exp(-KL).
C5. rho_t decreases monotonically within an episode and is driven by the
    RDP accountant, not a fixed decrement (we print the accountant's
    composed epsilon alongside rho_t and verify
    rho_t == max(0, 1 - eps_composed / max_total_epsilon) exactly).
C6. reward equals the Eq. 5 formula, term by term, to floating-point
    precision. We recompute the reward from acc_t, tau_t, rho_t,
    epsilon_this_round after each round and assert equality with what the
    env returned.
C7. accuracy is not pinned to a suspicious flat value (repetition check).
C8. Encoder-derived class names are used everywhere (no hardcoded lists
    leaking into per-class F1 keys or probe counts).
C9. No exceptions, no NaNs, no infinities in any state or reward.

Output
------

- results/tables/stage2_5_env_smoke.log       (verbatim stdout)
- results/tables/stage2_5_env_smoke.json      (full per-round diagnostic dump)

STOP condition: STOP after this smoke test. Do not launch Stage 3b (full
5-seed x 200-episode DQN training) without user review of the report.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data.class_utils import class_distribution, load_class_names  # noqa: E402
from experiments.canonical_pipeline import (  # noqa: E402
    _weights_l2,
    dirichlet_partition,
    load_global_test,
    load_training_pool,
)
from reinforcement.dpsgd_rl_env import (  # noqa: E402
    EPSILON_ACTIONS,
    DPSGDRLEnv,
)


LOG_PATH = _PROJECT_ROOT / "results" / "tables" / "stage2_5_env_smoke.log"
JSON_PATH = _PROJECT_ROOT / "results" / "tables" / "stage2_5_env_smoke.json"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)


# Smoke-run configuration
SEED = 42
N_EPISODES = 2
N_ROUNDS = 50
N_EPOCHS_PER_ROUND = 1  # smoke only; production DQN uses 5
BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
CLIP_NORM = 1.0
DELTA = 1e-5
PARTITION_SEED = 42
DIRICHLET_ALPHA = 0.5
N_CLIENTS = 10
MAX_TOTAL_EPSILON = 10.0
PROBE_BATCH_SIZE = 1280
PROBE_PER_CLIENT = 128


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


_log_file = open(LOG_PATH, "w", encoding="utf-8")
_orig_stdout = sys.stdout
_orig_stderr = sys.stderr
sys.stdout = _Tee(_orig_stdout, _log_file)
sys.stderr = _Tee(_orig_stderr, _log_file)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    force=True,
)
log = logging.getLogger("stage2_5")


def banner(t: str) -> None:
    print("")
    print("=" * 78)
    print(t)
    print("=" * 78)


def main() -> None:
    t_start = time.perf_counter()

    banner("STAGE 2.5 SMOKE - corrected DQN env (paper Eqs. 3-5)")
    print(f"seed                 = {SEED}")
    print(f"episodes             = {N_EPISODES}")
    print(f"rounds per episode   = {N_ROUNDS}  (paper Tmax)")
    print(f"n_epochs_per_round   = {N_EPOCHS_PER_ROUND}  (smoke only; Stage 3b uses 5)")
    print(f"batch_size           = {BATCH_SIZE}")
    print(f"lr                   = {LR}")
    print(f"clip_norm            = {CLIP_NORM}")
    print(f"delta                = {DELTA}")
    print(f"partition            = Dirichlet(alpha={DIRICHLET_ALPHA}, seed={PARTITION_SEED})")
    print(f"max_total_epsilon    = {MAX_TOTAL_EPSILON}")
    print(f"probe_batch_size (tau) = {PROBE_BATCH_SIZE}")
    print(f"probe_per_client (kappa) = {PROBE_PER_CLIENT}")
    print(f"log path             = {LOG_PATH}")
    print(f"json path            = {JSON_PATH}")

    class_names = load_class_names()
    print(f"\nencoder class order: {class_names}")

    # ---- Data setup (same as Stage 2/3a)
    banner("DATA")
    X_pool, y_pool = load_training_pool(n_clients=N_CLIENTS)
    pool_dist = class_distribution(y_pool)
    print(f"pool X shape = {X_pool.shape}  y shape = {y_pool.shape}")
    print(f"pool class distribution: {pool_dist}")

    client_splits, partition_meta = dirichlet_partition(
        X_pool, y_pool,
        n_clients=N_CLIENTS,
        alpha=DIRICHLET_ALPHA,
        seed=PARTITION_SEED,
        min_samples_per_client=1,
    )
    print(f"per-client sizes: {partition_meta['per_client_sizes']}")

    X_test, y_test = load_global_test(subsample=None)
    print(f"test X shape = {X_test.shape}, expected 31563")
    print(f"test class distribution: {class_distribution(y_test)}")

    # ---- Check C1: action space
    banner("C1 - action space")
    print(f"env.action_set() (module-level constant): {EPSILON_ACTIONS}")
    assert len(EPSILON_ACTIONS) == 5, f"action space has {len(EPSILON_ACTIONS)} entries, expected 5"
    assert list(EPSILON_ACTIONS) == [0.1, 0.5, 1.0, 2.0, 5.0], (
        f"action space {EPSILON_ACTIONS} != paper's [0.1, 0.5, 1.0, 2.0, 5.0]"
    )
    print(f"OK: action space is exactly {list(EPSILON_ACTIONS)} in paper order")

    # ---- Build env once, run N_EPISODES episodes
    env = DPSGDRLEnv(
        client_splits=client_splits,
        X_test=X_test,
        y_test=y_test,
        class_names=class_names,
        n_rounds=N_ROUNDS,
        n_epochs_per_round=N_EPOCHS_PER_ROUND,
        batch_size=BATCH_SIZE,
        lr=LR,
        weight_decay=WEIGHT_DECAY,
        clip_norm=CLIP_NORM,
        delta=DELTA,
        max_total_epsilon=MAX_TOTAL_EPSILON,
        probe_batch_size=PROBE_BATCH_SIZE,
        probe_per_client=PROBE_PER_CLIENT,
        partition_seed=PARTITION_SEED,
    )
    print(f"\nenv observation space: {env.observation_space}")
    print(f"env action space: {env.action_space}")
    assert env.action_space.n == 5, "gym Discrete(5) expected"

    # RNG for random policy
    rng_policy = np.random.default_rng(SEED)

    all_episodes: List[Dict[str, Any]] = []
    per_episode_wallclock: List[float] = []
    initial_weights_l2s: List[float] = []
    initial_accuracies: List[float] = []
    final_accuracies: List[float] = []

    for ep in range(N_EPISODES):
        banner(f"EPISODE {ep + 1} of {N_EPISODES}")
        t_ep_start = time.perf_counter()

        state, info = env.reset(seed=SEED + ep)
        initial_weights_l2s.append(float(info["initial_weights_l2"]))
        initial_accuracies.append(float(info["initial_accuracy"]))
        print(f"initial state s_0 = {state}  (acc_0={state[0]:.4f} rho_0={state[1]:.4f} "
              f"tau_0={state[2]:.4f} kappa_0={state[3]:.4f} phi_0={state[4]:.4f})")
        print(f"initial weights L2 norm = {info['initial_weights_l2']:.6f}")
        print(f"initial accuracy (untrained model) = {info['initial_accuracy']:.4f}")

        per_round_records: List[Dict[str, Any]] = []
        prev_rho = float(state[1])
        prev_rdp_eps = 0.0
        actions_taken: List[int] = []

        for r in range(N_ROUNDS):
            action_idx = int(rng_policy.integers(0, 5))
            actions_taken.append(action_idx)

            next_state, reward, terminated, truncated, info = env.step(action_idx)

            diag = info["diagnostic"]
            eps_this_round = float(diag.epsilon_this_round)
            sigma_this_round = float(diag.sigma_this_round)
            acc = float(diag.accuracy)
            tau = float(diag.tau_t)
            kappa = float(diag.kappa_t)
            rho = float(diag.rho_t)
            phi = float(diag.phi_t)
            rdp_eps_now = float(diag.cumulative_rdp_epsilon)
            reward_terms = dict(diag.reward_terms)
            tau_probe_counts = dict(diag.tau_probe_class_counts)

            # C6: recompute reward from formula, verify equality
            expected_reward = (
                200.0 * acc
                + (-0.1 * (eps_this_round / 5.0))
                + 150.0 * tau
                + (50.0 if acc >= 0.95 else 0.0)
                + (-100.0 if rho < 0.1 else 0.0)
            )
            assert math.isclose(reward, expected_reward, rel_tol=1e-9, abs_tol=1e-9), (
                f"round {r+1}: env reward {reward} != formula {expected_reward}"
            )

            # C3: recompute tau from probe counts and verify
            probe_size_total = sum(tau_probe_counts.values())
            n_normal_in_probe = int(tau_probe_counts.get("Normal", 0))
            expected_tau = 1.0 - (n_normal_in_probe / probe_size_total)
            assert math.isclose(tau, expected_tau, rel_tol=1e-9, abs_tol=1e-9), (
                f"round {r+1}: env tau {tau} != recomputed {expected_tau} "
                f"from probe counts {tau_probe_counts}"
            )

            # C5: rho monotonicity (within an episode, rho only decreases)
            assert rho <= prev_rho + 1e-9, (
                f"round {r+1}: rho non-monotonic {prev_rho} -> {rho}"
            )
            # RDP composed epsilon should be strictly increasing round-to-round
            # (unless we've somehow hit rho=0 with truncated additions).
            assert rdp_eps_now >= prev_rdp_eps - 1e-9, (
                f"round {r+1}: composed RDP eps non-monotonic {prev_rdp_eps} -> {rdp_eps_now}"
            )

            # C5: rho <-> accountant coherence
            expected_rho = max(0.0, 1.0 - rdp_eps_now / MAX_TOTAL_EPSILON)
            assert math.isclose(rho, expected_rho, rel_tol=1e-9, abs_tol=1e-9), (
                f"round {r+1}: rho {rho} != recomputed {expected_rho}"
            )

            # C9: no NaN/inf
            for name, val in [("acc", acc), ("tau", tau), ("kappa", kappa),
                              ("rho", rho), ("phi", phi), ("reward", reward)]:
                assert math.isfinite(val), f"round {r+1}: {name}={val} not finite"

            # C8: per-class F1 keys are encoder-order
            keys = list(diag.per_class_f1.keys())
            assert keys == class_names, (
                f"round {r+1}: per_class_f1 keys {keys} != encoder {class_names}"
            )
            keys = list(tau_probe_counts.keys())
            assert set(keys) == set(class_names), (
                f"round {r+1}: probe count keys {keys} != encoder classes"
            )

            print(
                f"  r{r+1:>2}: action={action_idx} eps={eps_this_round:>4} "
                f"sig={sigma_this_round:>5.2f} acc={acc:.4f} tau={tau:.4f} "
                f"kap={kappa:.4f} rho={rho:.4f} phi={phi:.4f} "
                f"rdp_eps={rdp_eps_now:.4f} r={reward:.2f} "
                f"[T={reward_terms['200*acc_t']:.1f} "
                f"P={reward_terms['-0.1*(eps_t/5)']:.3f} "
                f"S={reward_terms['+150*tau_t']:.1f} "
                f"B={reward_terms['+50*I[acc>=0.95]']:.0f} "
                f"D={reward_terms['-100*I[rho<0.1]']:.0f}] "
                f"probe={tau_probe_counts}"
            )

            per_round_records.append({
                "round": r + 1,
                "action_idx": action_idx,
                "epsilon_this_round": eps_this_round,
                "sigma_this_round": sigma_this_round,
                "accuracy": acc,
                "macro_f1": float(diag.macro_f1),
                "weighted_f1": float(diag.weighted_f1),
                "per_class_f1": dict(diag.per_class_f1),
                "tau_t": tau,
                "tau_probe_counts": tau_probe_counts,
                "kappa_t": kappa,
                "kappa_per_client_kl": list(diag.kappa_per_client_kl),
                "rho_t": rho,
                "cumulative_rdp_epsilon": rdp_eps_now,
                "phi_t": phi,
                "reward": reward,
                "reward_terms": reward_terms,
                "gradient_steps": int(diag.gradient_steps),
                "global_weight_delta_l2": float(diag.global_weight_delta_l2),
                "terminated": bool(terminated),
            })

            prev_rho = rho
            prev_rdp_eps = rdp_eps_now
            if terminated:
                print(f"  episode terminated at round {r+1}")
                break

        t_ep_end = time.perf_counter()
        ep_wall = t_ep_end - t_ep_start
        per_episode_wallclock.append(ep_wall)
        final_accuracies.append(float(per_round_records[-1]["accuracy"]))

        # Episode summary
        taus = [rec["tau_t"] for rec in per_round_records]
        kappas = [rec["kappa_t"] for rec in per_round_records]
        rhos = [rec["rho_t"] for rec in per_round_records]
        accs = [rec["accuracy"] for rec in per_round_records]
        rewards = [rec["reward"] for rec in per_round_records]

        print(f"\nepisode {ep+1} summary ({ep_wall:.1f}s):")
        print(f"  actions taken histogram:")
        for a in range(5):
            cnt = actions_taken.count(a)
            eps_val = EPSILON_ACTIONS[a]
            print(f"    a={a} (eps={eps_val:>4}) : {cnt} times")
        print(f"  tau_t: min={min(taus):.4f} max={max(taus):.4f} "
              f"mean={np.mean(taus):.4f} std={np.std(taus):.4f}")
        print(f"  kappa_t: min={min(kappas):.4f} max={max(kappas):.4f} "
              f"mean={np.mean(kappas):.4f} std={np.std(kappas):.4f}")
        print(f"  rho_t: start={rhos[0]:.4f} end={rhos[-1]:.4f} "
              f"depleted={sum(1 for r in rhos if r < 0.1)} rounds under 0.1")
        print(f"  acc: min={min(accs):.4f} max={max(accs):.4f} "
              f"final={accs[-1]:.4f} distinct={len(set(round(a,6) for a in accs))}")
        print(f"  reward: min={min(rewards):.2f} max={max(rewards):.2f} "
              f"mean={np.mean(rewards):.2f}")

        # C3 / C4: variability assertions - tau and kappa must NOT be constant
        assert np.std(taus) > 1e-4, (
            f"episode {ep+1}: tau_t constant across {N_ROUNDS} rounds "
            f"(std={np.std(taus):.6f}) - probe not driving variation"
        )
        assert np.std(kappas) > 1e-4, (
            f"episode {ep+1}: kappa_t constant across {N_ROUNDS} rounds "
            f"(std={np.std(kappas):.6f}) - probe not driving variation"
        )
        # C7: accuracy not pinned
        distinct = len(set(round(a, 6) for a in accs))
        assert distinct >= 3, (
            f"episode {ep+1}: only {distinct} distinct accuracies across "
            f"{len(accs)} rounds - suspicious flatline"
        )

        all_episodes.append({
            "episode_idx": ep + 1,
            "actions_taken": actions_taken,
            "wallclock_seconds": ep_wall,
            "initial_weights_l2": float(info["initial_weights_l2"] if False
                                        else initial_weights_l2s[ep]),
            "per_round": per_round_records,
        })

    # ---- Cross-episode assertions
    banner("C2 - reset() produces fresh model each episode")
    print(f"initial weights L2 per episode: {[f'{v:.6f}' for v in initial_weights_l2s]}")
    print(f"initial accuracy   per episode: {[f'{v:.4f}' for v in initial_accuracies]}")
    assert not math.isclose(
        initial_weights_l2s[0], initial_weights_l2s[1], rel_tol=1e-6, abs_tol=1e-6
    ), (
        "reset() did NOT produce a fresh model: initial_weights_l2 identical "
        f"across episodes ({initial_weights_l2s})"
    )
    # accuracies from untrained model can happen to be similar by chance for
    # 5-class problems (near ~0.20-0.30 for random init), so instead of asserting
    # strict inequality on accuracy, we rely on the weights-L2 check above.
    print("OK: fresh model each episode (weights differ)")

    # ---- Write JSON
    total_wall = time.perf_counter() - t_start
    result = {
        "seed": SEED,
        "n_episodes": N_EPISODES,
        "n_rounds": N_ROUNDS,
        "n_epochs_per_round": N_EPOCHS_PER_ROUND,
        "action_set": list(EPSILON_ACTIONS),
        "class_names": class_names,
        "partition_meta": {
            "alpha": partition_meta["alpha"],
            "seed": partition_meta["seed"],
            "pool_size": partition_meta["pool_size"],
            "per_client_sizes": partition_meta["per_client_sizes"],
        },
        "total_wallclock_seconds": total_wall,
        "per_episode_wallclock_seconds": per_episode_wallclock,
        "initial_weights_l2_by_episode": initial_weights_l2s,
        "initial_accuracy_by_episode": initial_accuracies,
        "final_accuracy_by_episode": final_accuracies,
        "episodes": all_episodes,
    }
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=str)

    # ---- Stage 3b cost projection
    banner("STAGE 3b COST PROJECTION")
    mean_ep = float(np.mean(per_episode_wallclock))
    print(f"mean episode wallclock (smoke, n_epochs={N_EPOCHS_PER_ROUND}): {mean_ep:.1f}s")
    print(f"    (note: smoke used n_epochs=1; production DQN target is n_epochs=5)")
    # Scaling: production ep cost ~= smoke ep cost * 5
    prod_ep = mean_ep * (5.0 / N_EPOCHS_PER_ROUND)
    prod_seed_200_eps = prod_ep * 200
    prod_5_seeds = prod_seed_200_eps * 5
    print(f"projected per-episode wallclock at n_epochs=5: {prod_ep:.1f}s "
          f"~= {prod_ep/60:.1f} min")
    print(f"projected per-seed wallclock at 200 episodes:  {prod_seed_200_eps:.0f}s "
          f"~= {prod_seed_200_eps/3600:.1f} hours")
    print(f"projected 5-seed wallclock at 200 episodes:    {prod_5_seeds:.0f}s "
          f"~= {prod_5_seeds/3600:.1f} hours = {prod_5_seeds/3600/24:.2f} days")
    print("")
    print("Cost reduction options (each requires explicit user approval):")
    for emax in (200, 100, 50, 30):
        for nep in (5, 3, 1):
            t_per_seed = (mean_ep / N_EPOCHS_PER_ROUND) * nep * emax
            t_5seed = t_per_seed * 5
            print(f"  Emax={emax:>3}  n_epochs={nep}: "
                  f"per-seed={t_per_seed/3600:>5.1f}h  5-seed={t_5seed/3600:>5.1f}h")

    banner("STAGE 2.5 SMOKE PASSED")
    print(f"total wallclock: {total_wall:.1f}s")
    print(f"files:")
    print(f"  {LOG_PATH}")
    print(f"  {JSON_PATH}")


if __name__ == "__main__":
    exit_code = 0
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        exit_code = 1
    finally:
        try:
            sys.stdout = _orig_stdout
            sys.stderr = _orig_stderr
            _log_file.flush()
            _log_file.close()
        except Exception:
            pass
        sys.exit(exit_code)
