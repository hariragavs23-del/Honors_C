"""
DPSGDRLEnv - corrected DQN environment matching the paper's Eqs. 3-5.

This file supersedes the earlier `dpsgd_rl_env.py`, which diverged from the
paper in five specific places (state definition, action set, reward form,
number of rounds, and cross-episode model persistence). Those divergences
are itemised in `docs/audits/phase_0b_static_baseline_audit.md` and
`docs/audits/URGENT_PROVENANCE_UPDATE.md`. This is the single
canonical DQN environment file; no `_v2` or `_paper_correct` sibling
exists to avoid recreating the two-path ambiguity that Phase 7 caught.

Correspondence to paper Eqs. 3-5
--------------------------------

Eq. 3 (state):    s_t = (acc_t, rho_t, tau_t, kappa_t, phi_t)
Eq. 4 (action):   A = {0.1, 0.5, 1.0, 2.0, 5.0}
Eq. 5 (reward):   R_t = 200 * acc_t
                        - 0.1 * (eps_t / 5.0)
                        + 150 * tau_t
                        +  50 * 1[acc_t >= 0.95]
                        - 100 * 1[rho_t <  0.1]

Definitions used here (each fully round-varying, computed from real data):

- acc_t:   `evaluate_model(global_weights, X_test, y_test, class_names=...)`
           from the canonical DP-SGD FedAvg pipeline. Same code path as
           Stage 2. NO synthetic accuracy formula anywhere.

- rho_t:   Privacy budget remaining, normalised to [0, 1] against
           `max_total_epsilon` (episode-level budget). Computed as
              rho_t = max(0.0, 1.0 - accountant.get_epsilon() / max_total_epsilon)
           where `accountant` is a `RenyiPrivacyAccountant` fed one step
           per gradient step per client per round with the actual sigma
           and Poisson subsampling rate q = batch_size / len(client).
           Same per-step accounting as `experiments/canonical_pipeline.py`.

- tau_t:   Real threat severity. Definition: attack-vs-benign class ratio
           observed in a uniformly-random probe of `probe_batch_size` rows
           drawn (without replacement) from the union of all client
           training data at round t, using rng-seed
              tau_seed = 10_000 * episode_idx + round_idx + 1
           "Attack" = every class except `Normal` (encoder index 3).
           Formula:
              tau_t = |{i in probe : y_i != Normal}| / probe_batch_size
           This is stochastic (round-varying) even though the partition is
           static, because each round draws a fresh probe sample.

- kappa_t: Real data heterogeneity. Definition: mean over clients of
           KL-divergence between the client's *round-probe* class
           distribution and the *global pool* class distribution,
           squashed to [0, 1) via 1 - exp(-mean_KL). Formally:
              for each client c:
                sample probe_per_client rows from client c using seed
                    kappa_seed = 10_000 * episode_idx + round_idx * 100 + c + 500
                p_c = empirical class distribution on that probe
              q     = class distribution of the full pool
              KL_c  = sum_k p_c[k] * log((p_c[k]+eps) / (q[k]+eps))
              kappa_t = 1 - exp(- mean_c KL_c)
           The `1-exp(-x)` squash keeps kappa_t in [0, 1) with kappa_t = 0
           iff every client's probe distribution exactly matches the pool.

- phi_t:   Episode progress. Definition: (round_idx_completed) / n_rounds.
           At the initial state (reset) phi_0 = 0. After the last round,
           phi = 1.0 and the episode terminates.

Model reset per episode (Algorithm 1 line 3)
--------------------------------------------

On every call to `reset()`, a fresh `IIoTClassifier` is instantiated with
a new torch seed and its `state_dict()` becomes the initial global model
for the episode. This is a deliberate, documented choice: it matches the
literal reading of Algorithm 1 line 3 ("Reset FL environment; observe
initial state s0"). The prior implementation persisted model weights
across episodes because `reset()` only initialised weights when they were
None, effectively turning 200 episodes into one continuous training run;
that silently changed the meaning of "convergence at episode N" and was
the single most consequential divergence from the paper. Do not restore
that behaviour.

Note on cost: 200 episodes x 50 rounds x (per-round wallclock ~20 s) is
~55 hours per seed at the same defaults used in Stage 2. The Stage 2.5
smoke test measures the actual per-episode wallclock so a projected Stage
3b cost can be reported before the full DQN matrix is launched.
"""

from __future__ import annotations

import copy
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from data.class_utils import load_class_names  # noqa: E402
from experiments.canonical_pipeline import (  # noqa: E402
    _round_composed_epsilon,
    _weight_delta_norm,
    _weights_l2,
    calibrate_sigma_for_round,
    train_client_dpsgd_verified,
)
from models.dpsgd_federated import (  # noqa: E402
    IIoTClassifier,
    evaluate_model,
    fedavg_aggregate,
)
from privacy.privacy_accountant import RenyiPrivacyAccountant  # noqa: E402


logger = logging.getLogger(__name__)


# Paper Eq. 4: action set is EXACTLY these five values, in this order.
EPSILON_ACTIONS: Tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0)


def _kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> float:
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p = p / p.sum()
    q = q / q.sum()
    return float(np.sum(p * (np.log(p) - np.log(q))))


def _class_dist_vec(y: np.ndarray, n_classes: int) -> np.ndarray:
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=n_classes).astype(np.float64)
    total = counts.sum()
    if total <= 0:
        return np.full(n_classes, 1.0 / n_classes)
    return counts / total


@dataclass
class RoundDiagnostic:
    """Machine-readable record of one env step, for the smoke test / audit."""

    episode_idx: int
    round_idx: int
    action_idx: int
    epsilon_this_round: float
    sigma_this_round: float
    gradient_steps: int
    global_weight_delta_l2: float
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class_f1: Dict[str, float]
    tau_t: float
    tau_probe_size: int
    tau_probe_class_counts: Dict[str, int]
    kappa_t: float
    kappa_per_client_kl: List[float]
    rho_t: float
    cumulative_rdp_epsilon: float
    phi_t: float
    reward: float
    reward_terms: Dict[str, float]
    normal_class_index: int


class DPSGDRLEnv(gym.Env):
    """DQN environment for adaptive DP-SGD federated learning.

    Uses the same real primitives (`train_client_dpsgd_verified`,
    `fedavg_aggregate`, `evaluate_model`, `RenyiPrivacyAccountant`) as
    `experiments/canonical_pipeline.py`. Nothing about DP or federation is
    simulated by a formula.

    Parameters
    ----------
    client_splits : list of (X_train, y_train) numpy tuples, one per client.
        Typically produced by
        `experiments.canonical_pipeline.dirichlet_partition(...)`.
    X_test, y_test : the fixed held-out global test set (same as Stage 2).
    class_names : encoder-derived class names in encoder-index order. If
        None, resolved via `data.class_utils.load_class_names()`.
    n_rounds : `Tmax`. Default 50 to match the paper.
    n_epochs_per_round : DP-SGD local epochs per federated round. Default
        5 to match Stage 2.
    batch_size, lr, weight_decay, clip_norm, delta : DP-SGD
        hyperparameters. Defaults match Stage 2 exactly.
    max_total_epsilon : per-episode privacy budget used to normalise
        `rho_t`. Default 10.0, from `config/config.yaml`
        `initial_privacy_budget`.
    probe_batch_size : rows drawn per round to compute `tau_t`. Default 1280.
    probe_per_client : rows drawn per client per round to compute
        `kappa_t`. Default 128.
    partition_seed : rng seed used to salt the per-round tau/kappa
        probes. Default 42.
    normal_class_name : which class is treated as 'benign' when computing
        `tau_t` (attack fraction = 1 - benign fraction). Default
        'Normal'. Must exist in `class_names`.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        client_splits: List[Tuple[np.ndarray, np.ndarray]],
        X_test: np.ndarray,
        y_test: np.ndarray,
        class_names: Optional[List[str]] = None,
        n_rounds: int = 50,
        n_epochs_per_round: int = 5,
        batch_size: int = 128,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        clip_norm: float = 1.0,
        delta: float = 1e-5,
        input_dim: int = 42,
        n_classes: int = 5,
        max_total_epsilon: float = 10.0,
        probe_batch_size: int = 1280,
        probe_per_client: int = 128,
        partition_seed: int = 42,
        normal_class_name: str = "Normal",
        use_sigma_calibration: bool = True,
    ) -> None:
        super().__init__()
        if class_names is None:
            class_names = load_class_names()
        if len(class_names) != n_classes:
            raise ValueError(
                f"n_classes={n_classes} disagrees with len(class_names)={len(class_names)}"
            )
        if normal_class_name not in class_names:
            raise ValueError(
                f"normal_class_name={normal_class_name!r} not in {class_names}"
            )

        self.client_splits = [
            (np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int64))
            for X, y in client_splits
        ]
        self.X_test = np.asarray(X_test, dtype=np.float32)
        self.y_test = np.asarray(y_test, dtype=np.int64)
        self.class_names = list(class_names)
        self.normal_class_index = self.class_names.index(normal_class_name)

        self.n_rounds = int(n_rounds)
        self.n_epochs_per_round = int(n_epochs_per_round)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.clip_norm = float(clip_norm)
        self.delta = float(delta)
        self.input_dim = int(input_dim)
        self.n_classes = int(n_classes)
        self.max_total_epsilon = float(max_total_epsilon)
        self.probe_batch_size = int(probe_batch_size)
        self.probe_per_client = int(probe_per_client)
        self.partition_seed = int(partition_seed)

        # Precompute pooled labels and pool class distribution (constant for
        # a fixed partition, used only when computing kappa_t vs the *pool*).
        all_y = [y for _, y in self.client_splits]
        self._pool_y = np.concatenate(all_y)
        self._pool_dist = _class_dist_vec(self._pool_y, self.n_classes)

        # Also cache the pool X for tau_t probes so we don't rebuild each round.
        all_X = [X for X, _ in self.client_splits]
        self._pool_X_len = sum(len(X) for X in all_X)
        # Store per-client offsets and views instead of stacking (memory-friendly).
        self._client_y_arrays = [y.copy() for _, y in self.client_splits]

        # Sigma calibration mode (paper Section III-D honest accounting when
        # True; paper Eq. 1 single-application formula when False). See the
        # matching `DPConfig.use_sigma_calibration` flag in
        # `experiments/canonical_pipeline.py` for the full explanation.
        self.use_sigma_calibration = bool(use_sigma_calibration)

        # Precompute per-round topology so calibration does not repeat the
        # size arithmetic each step.
        self._per_client_n_steps_per_round: List[int] = []
        self._per_client_sampling_rate: List[float] = []
        for _cid, (X_c, _y_c) in enumerate(self.client_splits):
            if len(X_c) < self.batch_size:
                self._per_client_n_steps_per_round.append(0)
                self._per_client_sampling_rate.append(0.0)
                continue
            self._per_client_n_steps_per_round.append(
                self.n_epochs_per_round * math.ceil(len(X_c) / self.batch_size)
            )
            self._per_client_sampling_rate.append(
                self.batch_size / float(len(X_c))
            )

        # Gym spaces (Eq. 3 state, Eq. 4 action)
        # State: [acc_t, rho_t, tau_t, kappa_t, phi_t], all in [0, 1].
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(5,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(EPSILON_ACTIONS))

        # Runtime state (initialised in reset()).
        self.episode_idx: int = -1
        self.round_idx: int = 0
        self.global_weights: Any = None
        self.accountant: Optional[RenyiPrivacyAccountant] = None
        self.prev_state: np.ndarray = np.zeros(5, dtype=np.float32)
        self.diagnostics: List[RoundDiagnostic] = []

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset for a new episode.

        Fresh IIoTClassifier weights (per Algorithm 1 line 3 as written).
        Fresh RDP accountant. Round counter zero. Diagnostics list cleared.
        """
        super().reset(seed=seed)

        self.episode_idx += 1
        self.round_idx = 0
        self.accountant = RenyiPrivacyAccountant(delta=self.delta)
        self.diagnostics = []

        # Fresh model weights, deterministic per (env seed, episode_idx).
        if seed is None:
            init_seed = self.partition_seed + self.episode_idx + 1
        else:
            init_seed = int(seed) + self.episode_idx
        torch.manual_seed(init_seed)
        np.random.seed(init_seed)
        init_model = IIoTClassifier(self.input_dim, self.n_classes)
        self.global_weights = copy.deepcopy(init_model.state_dict())

        # Initial state s_0 has acc_0 evaluated on the untrained model.
        acc0, macro0, weighted0, per_class0 = evaluate_model(
            self.global_weights,
            self.X_test,
            self.y_test,
            input_dim=self.input_dim,
            class_names=self.class_names,
        )
        rho0 = 1.0  # No budget consumed yet.
        tau0 = self._compute_tau(self.round_idx)
        kappa0, _kl_list0 = self._compute_kappa(self.round_idx)
        phi0 = 0.0

        state = np.array([acc0, rho0, tau0, kappa0, phi0], dtype=np.float32)
        self.prev_state = state

        info = {
            "episode_idx": self.episode_idx,
            "initial_accuracy": float(acc0),
            "initial_macro_f1": float(macro0),
            "initial_weighted_f1": float(weighted0),
            "initial_per_class_f1": {k: float(v) for k, v in per_class0.items()},
            "initial_weights_l2": _weights_l2(self.global_weights),
            "class_names": list(self.class_names),
            "normal_class_index": self.normal_class_index,
            "action_space": list(EPSILON_ACTIONS),
        }
        return state, info

    def step(self, action):
        if self.global_weights is None or self.accountant is None:
            raise RuntimeError("reset() must be called before step()")
        if not (0 <= int(action) < len(EPSILON_ACTIONS)):
            raise ValueError(
                f"action {action} out of range for A={EPSILON_ACTIONS}"
            )

        epsilon = float(EPSILON_ACTIONS[int(action)])
        weights_before = copy.deepcopy(self.global_weights)

        # ---- Sigma selection (per-round calibrated vs legacy Eq. 1)
        if self.use_sigma_calibration:
            calibrated_sigma_this_round = calibrate_sigma_for_round(
                target_epsilon=epsilon,
                per_client_n_steps=self._per_client_n_steps_per_round,
                per_client_sampling_rate=self._per_client_sampling_rate,
                delta=self.delta,
            )
            sigma_for_clients: Optional[float] = float(calibrated_sigma_this_round)
        else:
            sigma_for_clients = None  # falls back to Eq. 1 inside train_client

        # ---- Real federated DP-SGD round using canonical primitives.
        client_new_weights = []
        total_steps = 0
        sigma_used: float = 0.0
        for cid, (X_c, y_c) in enumerate(self.client_splits):
            new_w, _avg_loss, n_steps, sigma = train_client_dpsgd_verified(
                X_c,
                y_c,
                global_weights=self.global_weights,
                use_dp=True,
                epsilon=epsilon,
                clip_norm=self.clip_norm,
                delta=self.delta,
                n_epochs=self.n_epochs_per_round,
                batch_size=self.batch_size,
                lr=self.lr,
                weight_decay=self.weight_decay,
                input_dim=self.input_dim,
                n_classes=self.n_classes,
                client_seed=(
                    (self.partition_seed + self.episode_idx * 10_000)
                    + self.round_idx * 100
                    + cid
                ),
                grad_diagnostics=None,
                sigma_override=sigma_for_clients,
            )
            client_new_weights.append(new_w)
            total_steps += int(n_steps)
            sigma_used = float(sigma)

        # FedAvg
        self.global_weights = fedavg_aggregate(client_new_weights, self.input_dim)
        delta_l2 = _weight_delta_norm(weights_before, self.global_weights)

        # ---- RDP accounting: one step per gradient step, Poisson q per client.
        if sigma_used > 0:
            for cid, (X_c, _y_c) in enumerate(self.client_splits):
                if len(X_c) < self.batch_size:
                    continue
                q = self.batch_size / float(len(X_c))
                n_client_steps = self.n_epochs_per_round * math.ceil(
                    len(X_c) / self.batch_size
                )
                for _ in range(n_client_steps):
                    self.accountant.step(sigma_used, sampling_rate=q)

        # ---- Evaluate global model
        acc, macro_f1, weighted_f1, per_class = evaluate_model(
            self.global_weights,
            self.X_test,
            self.y_test,
            input_dim=self.input_dim,
            class_names=self.class_names,
        )

        # ---- Compute state components
        self.round_idx += 1
        rdp_eps_composed = float(self.accountant.get_epsilon())
        rho_t = max(0.0, 1.0 - rdp_eps_composed / self.max_total_epsilon)
        tau_t_val, tau_probe_counts = self._compute_tau_with_counts(self.round_idx)
        kappa_t_val, per_client_kl = self._compute_kappa(self.round_idx)
        phi_t = min(1.0, self.round_idx / self.n_rounds)

        # ---- Reward (Eq. 5 verbatim)
        term_acc = 200.0 * float(acc)
        term_priv = -0.1 * (epsilon / 5.0)
        term_threat = 150.0 * float(tau_t_val)
        term_high_acc_bonus = 50.0 if acc >= 0.95 else 0.0
        term_budget_penalty = -100.0 if rho_t < 0.1 else 0.0
        reward = (
            term_acc
            + term_priv
            + term_threat
            + term_high_acc_bonus
            + term_budget_penalty
        )
        reward_terms = {
            "200*acc_t": term_acc,
            "-0.1*(eps_t/5)": term_priv,
            "+150*tau_t": term_threat,
            "+50*I[acc>=0.95]": term_high_acc_bonus,
            "-100*I[rho<0.1]": term_budget_penalty,
            "total": reward,
        }

        # ---- Diagnostics
        diag = RoundDiagnostic(
            episode_idx=self.episode_idx,
            round_idx=self.round_idx,
            action_idx=int(action),
            epsilon_this_round=epsilon,
            sigma_this_round=sigma_used,
            gradient_steps=total_steps,
            global_weight_delta_l2=float(delta_l2),
            accuracy=float(acc),
            macro_f1=float(macro_f1),
            weighted_f1=float(weighted_f1),
            per_class_f1={k: float(v) for k, v in per_class.items()},
            tau_t=float(tau_t_val),
            tau_probe_size=int(self.probe_batch_size),
            tau_probe_class_counts=tau_probe_counts,
            kappa_t=float(kappa_t_val),
            kappa_per_client_kl=[float(x) for x in per_client_kl],
            rho_t=float(rho_t),
            cumulative_rdp_epsilon=rdp_eps_composed,
            phi_t=float(phi_t),
            reward=float(reward),
            reward_terms=reward_terms,
            normal_class_index=self.normal_class_index,
        )
        self.diagnostics.append(diag)

        # ---- Next state
        next_state = np.array(
            [acc, rho_t, tau_t_val, kappa_t_val, phi_t], dtype=np.float32
        )
        self.prev_state = next_state

        terminated = self.round_idx >= self.n_rounds
        truncated = False
        info = {
            "diagnostic": diag,
            "epsilon_this_round": epsilon,
            "sigma_this_round": sigma_used,
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "per_class_f1": diag.per_class_f1,
            "rdp_epsilon": rdp_eps_composed,
            "reward_terms": reward_terms,
            "tau_probe_class_counts": tau_probe_counts,
        }
        return next_state, float(reward), bool(terminated), bool(truncated), info

    # ------------------------------------------------------------------
    # Internal: real-data state components
    # ------------------------------------------------------------------

    def _compute_tau_with_counts(self, round_idx: int) -> Tuple[float, Dict[str, int]]:
        """tau_t = fraction of non-Normal samples in a fresh per-round probe."""
        seed = self.partition_seed + self.episode_idx * 10_000 + round_idx + 1
        rng = np.random.default_rng(seed)
        pool_len = self._pool_X_len
        probe_size = min(self.probe_batch_size, pool_len)
        probe_indices = rng.choice(pool_len, size=probe_size, replace=False)

        # Map probe indices to actual client labels.
        # Build client boundaries once (cache).
        if not hasattr(self, "_client_boundaries"):
            boundaries: List[int] = [0]
            for X, _ in self.client_splits:
                boundaries.append(boundaries[-1] + len(X))
            self._client_boundaries = boundaries

        probe_labels = np.empty(probe_size, dtype=np.int64)
        for i, idx in enumerate(probe_indices):
            # Locate which client this global index falls in.
            cid = np.searchsorted(self._client_boundaries, idx, side="right") - 1
            local_idx = idx - self._client_boundaries[cid]
            probe_labels[i] = self._client_y_arrays[cid][local_idx]

        counts = np.bincount(probe_labels, minlength=self.n_classes)
        n_normal = int(counts[self.normal_class_index])
        tau_t = 1.0 - (n_normal / probe_size)
        counts_dict = {
            self.class_names[k]: int(counts[k]) for k in range(self.n_classes)
        }
        return float(tau_t), counts_dict

    def _compute_tau(self, round_idx: int) -> float:
        tau, _ = self._compute_tau_with_counts(round_idx)
        return tau

    def _compute_kappa(self, round_idx: int) -> Tuple[float, List[float]]:
        """kappa_t = 1 - exp(- mean_c KL(p_c || q_pool)) with per-round sample."""
        kl_list: List[float] = []
        for cid, (_X_c, y_c) in enumerate(self.client_splits):
            seed = (
                self.partition_seed
                + self.episode_idx * 10_000
                + round_idx * 100
                + cid
                + 500
            )
            rng = np.random.default_rng(seed)
            if len(y_c) == 0:
                kl_list.append(0.0)
                continue
            probe_size = min(self.probe_per_client, len(y_c))
            probe_labels = y_c[rng.choice(len(y_c), size=probe_size, replace=False)]
            p_c = _class_dist_vec(probe_labels, self.n_classes)
            kl_list.append(_kl_divergence(p_c, self._pool_dist))
        mean_kl = float(np.mean(kl_list)) if kl_list else 0.0
        kappa = 1.0 - math.exp(-mean_kl)
        return kappa, kl_list

    # ------------------------------------------------------------------
    # Convenience for introspection / logging
    # ------------------------------------------------------------------

    def action_epsilon(self, action_idx: int) -> float:
        return float(EPSILON_ACTIONS[int(action_idx)])

    def action_set(self) -> Tuple[float, ...]:
        return EPSILON_ACTIONS
