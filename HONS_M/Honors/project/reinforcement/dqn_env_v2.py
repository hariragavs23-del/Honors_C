"""
DQN environment on the corrected DP-SGD core -- paper Eqs. 3-5, verbatim.

Supersedes `reinforcement/dpsgd_rl_env.py` (which was built on the v1 DP core
containing the five bugs fixed in `experiments/dpsgd_v2.py`). This is the only
environment used for the reported DQN-Adaptive row.

Eq. 3  state   s_t = (acc_t, rho_t, tau_t, kappa_t, phi_t)
Eq. 4  action  A   = {0.1, 0.5, 1.0, 2.0, 5.0}
Eq. 5  reward  R_t = 200*acc_t - 0.1*(eps_t/5) + 150*tau_t
                     + 50*1[acc_t >= 0.95] - 100*1[rho_t < 0.1]

State component definitions (each computed from real data every round)
---------------------------------------------------------------------
acc_t   : accuracy of the aggregated global model on the fixed held-out test
          set, via the same `evaluate()` used by every static row.
rho_t   : privacy budget remaining, max(0, 1 - cumulative_eps / budget), where
          cumulative_eps is the EXACT subsampled-Gaussian RDP composition of
          every step taken so far (example-level; see dpsgd_v2 B3 note).
tau_t   : threat severity = fraction of non-Normal (attack) examples in a
          fresh per-round probe of `probe_size` rows drawn without replacement
          from the union of client training data. Round-varying by
          construction.
kappa_t : data heterogeneity = 1 - exp(-mean_c KL(p_c || p_pool)), where p_c is
          client c's class distribution on a fresh per-round probe of
          `probe_per_client` rows and p_pool is the pooled class distribution.
          The 1-exp(-x) squash maps mean-KL into [0,1).
phi_t   : t / Tmax.

Budget enforcement (an implementation decision the paper does not specify)
-------------------------------------------------------------------------
Eq. 5 only *penalises* low remaining budget (-100 when rho < 0.1). With the
real reward magnitudes here the accuracy term (200*acc ~ 150) dominates that
penalty, so a purely penalty-based budget would be rational to ignore: the
agent would overspend every round. To make the allocation problem well posed
this environment enforces the budget as a HARD constraint -- if spending
eps_t this round would exceed the budget, the round is skipped: no training,
no privacy spend, the model stays frozen and evaluation continues to the
horizon. That matches deployment semantics ("the budget is gone, you must stop
training") and is reported explicitly.

Model reset per episode
-----------------------
`reset()` builds a FRESH model every episode, matching Algorithm 1 line 3 as
written. The v1 environment persisted weights across episodes, which silently
turned N episodes into one long training run.
"""

from __future__ import annotations

import copy
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.class_utils import load_class_names  # noqa: E402
from experiments.dpsgd_v2 import (  # noqa: E402
    ExampleLevelAccountant,
    calibrate_noise_multiplier,
    disable_dropout_,
    round_epsilon,
    train_client_round,
    weighted_fedavg,
)
from experiments.fed_runner_v2 import evaluate  # noqa: E402
from models.dpsgd_federated import IIoTClassifier  # noqa: E402

# Paper Eq. 4
EPSILON_ACTIONS: Tuple[float, ...] = (0.1, 0.5, 1.0, 2.0, 5.0)


def _kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-9) -> float:
    p = np.asarray(p, dtype=np.float64) + eps
    q = np.asarray(q, dtype=np.float64) + eps
    p /= p.sum()
    q /= q.sum()
    return float(np.sum(p * (np.log(p) - np.log(q))))


def _dist(y: np.ndarray, k: int) -> np.ndarray:
    c = np.bincount(np.asarray(y, dtype=np.int64), minlength=k).astype(np.float64)
    s = c.sum()
    return np.full(k, 1.0 / k) if s <= 0 else c / s


@dataclass
class RoundRecord:
    round: int
    action_idx: int
    epsilon_t: float
    noise_multiplier_z: float
    skipped_no_budget: bool
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class_f1: Dict[str, float]
    tau_t: float
    tau_probe_counts: Dict[str, int]
    kappa_t: float
    kappa_per_client_kl: List[float]
    rho_t: float
    cumulative_epsilon: float
    phi_t: float
    reward: float
    reward_terms: Dict[str, float]
    global_update_l2: float
    mean_frac_clipped: float


class DQNEnvV2:
    """Adaptive-epsilon environment over the corrected DP-SGD federated core."""

    def __init__(
        self,
        client_splits: List[Tuple[np.ndarray, np.ndarray]],
        X_test: np.ndarray,
        y_test: np.ndarray,
        *,
        class_names: Optional[List[str]] = None,
        n_rounds: int = 50,
        q: float = 0.05,
        local_epochs: float = 1.0,
        clip_norm: float = 1.0,
        delta: float = 1e-5,
        optimizer: str = "sgd",
        lr: float = 0.5,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        privacy_budget: float = 8.0,
        input_dim: int = 42,
        n_classes: int = 5,
        probe_size: int = 2048,
        probe_per_client: int = 256,
        base_seed: int = 42,
        chunk_size: int = 1024,
        normal_class_name: str = "Normal",
        reward_mode: str = "paper_eq5",
    ) -> None:
        self.class_names = list(class_names or load_class_names())
        if normal_class_name not in self.class_names:
            raise ValueError(f"{normal_class_name!r} not in {self.class_names}")
        self.normal_idx = self.class_names.index(normal_class_name)

        self.client_splits = [
            (np.asarray(X, np.float32), np.asarray(y, np.int64))
            for X, y in client_splits
        ]
        self.X_test = np.asarray(X_test, np.float32)
        self.y_test = np.asarray(y_test, np.int64)
        self.sizes = [int(len(y)) for _, y in self.client_splits]

        self.n_rounds = int(n_rounds)
        self.q = float(q)
        self.local_epochs = float(local_epochs)
        self.steps_per_round = max(1, int(round(local_epochs / q)))
        self.clip_norm = float(clip_norm)
        self.delta = float(delta)
        self.optimizer = optimizer
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.budget = float(privacy_budget)
        self.input_dim = int(input_dim)
        self.n_classes = int(n_classes)
        self.probe_size = int(probe_size)
        self.probe_per_client = int(probe_per_client)
        self.base_seed = int(base_seed)
        self.chunk_size = int(chunk_size)
        if reward_mode not in ("paper_eq5", "delta_acc"):
            raise ValueError(f"unknown reward_mode {reward_mode!r}")
        self.reward_mode = reward_mode
        self._prev_acc = 0.0

        # Pooled label distribution and flat index map for probes
        self._client_y = [y for _, y in self.client_splits]
        self._pool_y = np.concatenate(self._client_y)
        self._pool_dist = _dist(self._pool_y, self.n_classes)
        self._bounds = np.cumsum([0] + self.sizes)

        # z is a pure function of (eps_t, q, steps, delta): cache it.
        self._z_cache: Dict[float, float] = {}

        self.episode_idx = -1
        self.round_idx = 0
        self.global_state: Optional[Dict[str, torch.Tensor]] = None
        self.accountant: Optional[ExampleLevelAccountant] = None
        self.records: List[RoundRecord] = []

    # -- helpers ---------------------------------------------------------

    @property
    def n_actions(self) -> int:
        return len(EPSILON_ACTIONS)

    def z_for(self, eps_t: float) -> float:
        k = round(float(eps_t), 10)
        if k not in self._z_cache:
            self._z_cache[k] = calibrate_noise_multiplier(
                eps_t, self.q, self.steps_per_round, self.delta
            )
        return self._z_cache[k]

    def _cost_if(self, eps_t: float) -> float:
        """Cumulative epsilon that WOULD result from spending eps_t this round."""
        if self.accountant is None:
            return 0.0
        return self.accountant.epsilon_if(
            self.q, self.z_for(eps_t), self.steps_per_round
        )

    def affordable_mask(self) -> np.ndarray:
        """Boolean mask over EPSILON_ACTIONS: which actions fit the budget now.

        Used for action masking. Without it, a greedy policy can lock onto an
        action it can never afford and freeze the model for the whole episode
        (observed on 3 of 5 seeds under the paper's reward). Masking is the
        standard remedy for constrained action spaces and it guarantees the
        agent always makes progress. If nothing is affordable the mask keeps the
        cheapest action so the interface always returns a valid choice.
        """
        m = np.array(
            [self._cost_if(e) <= self.budget + 1e-12 for e in EPSILON_ACTIONS],
            dtype=bool,
        )
        if not m.any():
            m[int(np.argmin(EPSILON_ACTIONS))] = True
        return m

    def _tau(self, rnd: int) -> Tuple[float, Dict[str, int]]:
        rng = np.random.default_rng(
            self.base_seed + self.episode_idx * 100_003 + rnd * 17 + 1
        )
        n = int(self._bounds[-1])
        m = min(self.probe_size, n)
        idx = rng.choice(n, size=m, replace=False)
        cid = np.searchsorted(self._bounds, idx, side="right") - 1
        labels = np.empty(m, dtype=np.int64)
        for j, (c, gi) in enumerate(zip(cid, idx)):
            labels[j] = self._client_y[c][gi - self._bounds[c]]
        counts = np.bincount(labels, minlength=self.n_classes)
        tau = 1.0 - float(counts[self.normal_idx]) / m
        return tau, {self.class_names[k]: int(counts[k]) for k in range(self.n_classes)}

    def _kappa(self, rnd: int) -> Tuple[float, List[float]]:
        kls: List[float] = []
        for c, y_c in enumerate(self._client_y):
            rng = np.random.default_rng(
                self.base_seed + self.episode_idx * 100_003 + rnd * 17 + 500 + c
            )
            m = min(self.probe_per_client, len(y_c))
            probe = y_c[rng.choice(len(y_c), size=m, replace=False)]
            kls.append(_kl(_dist(probe, self.n_classes), self._pool_dist))
        mean_kl = float(np.mean(kls)) if kls else 0.0
        return 1.0 - math.exp(-mean_kl), kls

    def _eval(self) -> Dict[str, Any]:
        return evaluate(
            self.global_state, self.X_test, self.y_test,
            self.class_names, self.input_dim, self.n_classes,
        )

    def _rho(self) -> float:
        cum = self.accountant.epsilon() if self.accountant else 0.0
        return max(0.0, 1.0 - cum / self.budget)

    # -- gym-ish API -----------------------------------------------------

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        self.episode_idx += 1
        self.round_idx = 0
        self.accountant = ExampleLevelAccountant(delta=self.delta)
        self.records = []

        init_seed = (self.base_seed if seed is None else int(seed)) + self.episode_idx
        torch.manual_seed(init_seed)
        np.random.seed(init_seed % (2**31 - 1))
        m = IIoTClassifier(self.input_dim, self.n_classes)
        disable_dropout_(m)
        self.global_state = {k: v.detach().clone() for k, v in m.state_dict().items()}

        ev = self._eval()
        self._prev_acc = float(ev["accuracy"])   # baseline for delta_acc reward
        tau, tau_counts = self._tau(0)
        kappa, _ = self._kappa(0)
        state = np.array(
            [ev["accuracy"], 1.0, tau, kappa, 0.0], dtype=np.float32
        )
        info = {
            "episode_idx": self.episode_idx,
            "initial": ev,
            "action_set": list(EPSILON_ACTIONS),
            "budget": self.budget,
            "steps_per_round": self.steps_per_round,
            "tau_probe_counts": tau_counts,
        }
        return state, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.global_state is None or self.accountant is None:
            raise RuntimeError("call reset() first")
        a = int(action)
        if not 0 <= a < len(EPSILON_ACTIONS):
            raise ValueError(f"action {a} outside {EPSILON_ACTIONS}")

        eps_t = float(EPSILON_ACTIONS[a])
        z_t = self.z_for(eps_t)
        rnd = self.round_idx + 1

        # -- hard budget check: would this round overspend?
        cum_now = self.accountant.epsilon()
        probe = ExampleLevelAccountant(delta=self.delta)
        for h in self.accountant.history:
            probe.add_round(h["q"], h["z"], int(h["steps"]))
        probe.add_round(self.q, z_t, self.steps_per_round)
        would_be = probe.epsilon()
        skipped = would_be > self.budget

        prev = self.global_state
        if not skipped:
            new_states = []
            fracs = []
            for cid, (X_c, y_c) in enumerate(self.client_splits):
                st, res = train_client_round(
                    X_c, y_c, self.global_state,
                    model_ctor=lambda: IIoTClassifier(self.input_dim, self.n_classes),
                    use_dp=True, q=self.q, z=z_t, clip_norm=self.clip_norm,
                    steps=self.steps_per_round, lr=self.lr,
                    weight_decay=self.weight_decay, optimizer_name=self.optimizer,
                    momentum=self.momentum,
                    seed=self.base_seed * 7919
                    + self.episode_idx * 100_003 + rnd * 1_009 + cid,
                    client_id=cid, chunk_size=self.chunk_size,
                    disable_dropout=True,
                )
                new_states.append(st)
                fracs.append(res.frac_clipped)
            self.global_state = weighted_fedavg(new_states, self.sizes)
            self.accountant.add_round(self.q, z_t, self.steps_per_round)
            mean_frac = float(np.mean(fracs))
        else:
            mean_frac = 0.0

        upd = math.sqrt(
            sum(
                float((self.global_state[k].float() - prev[k].float()).norm(2).item()) ** 2
                for k in prev
            )
        )

        self.round_idx = rnd
        ev = self._eval()
        tau, tau_counts = self._tau(rnd)
        kappa, kls = self._kappa(rnd)
        rho = self._rho()
        phi = min(1.0, rnd / self.n_rounds)
        cum = self.accountant.epsilon()
        acc = ev["accuracy"]

        if self.reward_mode == "paper_eq5":
            # -- Eq. 5, verbatim
            t_acc = 200.0 * acc
            t_priv = -0.1 * (eps_t / 5.0)
            t_threat = 150.0 * tau
            t_bonus = 50.0 if acc >= 0.95 else 0.0
            t_pen = -100.0 if rho < 0.1 else 0.0
            reward = t_acc + t_priv + t_threat + t_bonus + t_pen
            terms = {
                "200*acc_t": t_acc,
                "-0.1*(eps_t/5)": t_priv,
                "+150*tau_t": t_threat,
                "+50*I[acc>=0.95]": t_bonus,
                "-100*I[rho<0.1]": t_pen,
                "total": reward,
            }
        else:
            # -- Corrected reward: potential-based shaping of the TRUE objective
            #
            # The objective actually being pursued is "maximise final accuracy
            # subject to the privacy budget". A pure terminal reward
            # (R_T = K*acc_T) expresses that but is too sparse to learn from in
            # a few tens of episodes. Rewarding the per-round IMPROVEMENT,
            #     R_t = K * (acc_t - acc_{t-1}),
            # telescopes to K*(acc_T - acc_0) over an episode, so it is
            # potential-based shaping: it has the same optimal policy as the
            # terminal objective (Ng et al. 1999) while providing a dense
            # signal. The budget remains a hard constraint, so the agent is
            # rewarded for spending privacy exactly where it buys the most
            # accuracy -- which is the trade-off Eq. 5 fails to express, since
            # Eq. 5 prices privacy at <= 0.1 per round against an accuracy term
            # worth ~150.
            K = 1000.0
            t_delta = K * (acc - self._prev_acc)
            t_pen = -100.0 if rho < 0.1 else 0.0
            reward = t_delta + t_pen
            terms = {
                f"{K:g}*(acc_t - acc_prev)": t_delta,
                "-100*I[rho<0.1]": t_pen,
                "total": reward,
            }
        self._prev_acc = acc

        rec = RoundRecord(
            round=rnd, action_idx=a, epsilon_t=eps_t, noise_multiplier_z=z_t,
            skipped_no_budget=bool(skipped),
            accuracy=acc, macro_f1=ev["macro_f1"], weighted_f1=ev["weighted_f1"],
            per_class_f1=ev["per_class_f1"],
            tau_t=tau, tau_probe_counts=tau_counts,
            kappa_t=kappa, kappa_per_client_kl=kls,
            rho_t=rho, cumulative_epsilon=cum, phi_t=phi,
            reward=reward, reward_terms=terms,
            global_update_l2=upd, mean_frac_clipped=mean_frac,
        )
        self.records.append(rec)

        nxt = np.array([acc, rho, tau, kappa, phi], dtype=np.float32)
        done = rnd >= self.n_rounds
        return nxt, float(reward), bool(done), False, {"record": rec}

    def episode_summary(self) -> Dict[str, Any]:
        if not self.records:
            return {}
        last = self.records[-1]
        acts = [r.action_idx for r in self.records]
        return {
            "episode_idx": self.episode_idx,
            "n_rounds": len(self.records),
            "total_reward": float(sum(r.reward for r in self.records)),
            "final_accuracy": last.accuracy,
            "final_macro_f1": last.macro_f1,
            "final_weighted_f1": last.weighted_f1,
            "final_per_class_f1": last.per_class_f1,
            "final_cumulative_epsilon": last.cumulative_epsilon,
            "budget": self.budget,
            "n_skipped_rounds": sum(1 for r in self.records if r.skipped_no_budget),
            "action_histogram": {
                str(EPSILON_ACTIONS[i]): acts.count(i)
                for i in range(len(EPSILON_ACTIONS))
            },
            "mean_epsilon_t": float(np.mean([r.epsilon_t for r in self.records])),
            "tau_min": float(min(r.tau_t for r in self.records)),
            "tau_max": float(max(r.tau_t for r in self.records)),
            "tau_std": float(np.std([r.tau_t for r in self.records])),
            "kappa_min": float(min(r.kappa_t for r in self.records)),
            "kappa_max": float(max(r.kappa_t for r in self.records)),
            "kappa_std": float(np.std([r.kappa_t for r in self.records])),
            "records": [asdict(r) for r in self.records],
        }
