"""
Canonical DP-SGD federated learning pipeline.

Every reported number in the rebuilt Table III (NoDP, Static-1.0, Static-5.0,
Static-9.68, DQN-Adaptive) must come from this module. No shortcuts, no
substitutions.

Primitives reused (unchanged):
  * IIoTClassifier          - real 4-layer MLP  (models/dpsgd_federated.py)
  * fedavg_aggregate        - real weight average across clients
  * RenyiPrivacyAccountant  - RDP composition with min over orders
  * evaluate_model          - real forward pass on the fixed held-out test set

New in this module:
  * train_client_dpsgd_verified: DP-SGD training with per-step recording of
    pre-clip, post-clip, and post-noise gradient norms, and post-training
    weight-delta norm, so that "DP is actually applied" is testable rather
    than assumed.
  * run_seed_config: end-to-end one seed of one config, with pre-flight
    integrity checks (encoder-driven class mapping, test/train row-hash
    disjointness, per-client class distributions).

NoDP handling: when `use_dp=False`, gradient clipping AND noise addition are
both skipped (sigma=0). The old `epsilon_to_sigma(eps>=100) -> 0.001` hack
is not used anywhere in this module.

Author-of-record for every number this module emits: the code in this file.
Anything under `results/tables/` from before the rebuild is untrustworthy
reference material.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import random
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from data.class_utils import (  # noqa: E402
    assert_matches_expected_distribution,
    class_distribution,
    load_class_names,
)
from models.dpsgd_federated import (  # noqa: E402
    IIoTClassifier,
    evaluate_model,
    fedavg_aggregate,
)
from privacy.privacy_accountant import RenyiPrivacyAccountant  # noqa: E402

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DPConfig:
    """Differential-privacy configuration for one experiment row.

    `use_sigma_calibration` controls how the per-step Gaussian noise scale
    sigma is chosen when `use_dp` is True:

    - True (default, recommended): for each round, sigma is chosen via
      `calibrate_sigma_for_round()` so that the round's RDP-composed
      privacy cost across ALL gradient steps (per-client `q_c = batch_size /
      len(client_c)`, per-client `n_steps_c`) equals the round's target
      epsilon. This is the standard Abadi et al. 2016 (moments accountant)
      approach applied at round granularity.
    - False (legacy): sigma is computed once per round from paper Eq. 1's
      single-application Gaussian mechanism formula
          sigma = clip_norm * sqrt(2*ln(1.25/delta)) / epsilon
      and applied at every gradient step. The round's real composed cost
      then exceeds the nominal per-round epsilon. This mode reproduces
      the archived Stage 3a Static-eps runs at
      `results/tables/archive_uncalibrated_sigma/` for like-for-like
      comparison; do NOT use it for new reported numbers.

    `dp_mechanism` selects WHERE the Gaussian noise is applied:

    - "per_step_dpsgd" (Abadi et al. 2016, paper ref [7]): noise is added to
      the clipped gradient at EVERY local SGD step. For the Stage 3a
      partition that is ~4,955 noise events per round. Local training is
      itself noisy, so each client's update direction is dominated by noise.
    - "client_level_dpfedavg" (Geyer et al. 2017, paper ref [10]): local
      training runs CLEAN (no per-step noise); the client's total update
      delta_i = theta_local - theta_global is clipped to L2 norm C and
      noised ONCE before transmission; the server then FedAvg-aggregates
      the noised updates. That is 1 noise event per client per round
      (10 per round here), and it is the mechanism paper Eq. 1 + Eq. 2
      literally describe ("adds Gaussian noise ... the server aggregates
      the noisy updates").

    Both mechanisms are accounted with the same `RenyiPrivacyAccountant`;
    they differ only in the number and sensitivity of the composed events.
    """

    name: str  # e.g. "NoDP", "Static-1.0", "Static-9.68", "DQN-Adaptive"
    use_dp: bool
    static_epsilon: Optional[float] = None  # None => DQN chooses per round
    clip_norm: float = 1.0
    delta: float = 1e-5
    use_sigma_calibration: bool = True
    dp_mechanism: str = "per_step_dpsgd"


@dataclass
class TrainingConfig:
    """Federated training loop hyperparameters."""

    n_rounds: int = 20
    n_epochs_per_round: int = 5
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    input_dim: int = 42
    n_classes: int = 5


# ---------------------------------------------------------------------------
# Integrity helpers
# ---------------------------------------------------------------------------


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _row_hashes(X: np.ndarray) -> set:
    """Return a set of sha1 hashes, one per row. Used for train/test overlap."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    return {hashlib.sha1(row.tobytes()).hexdigest() for row in X}


def analyze_test_train_row_overlap(
    X_test: np.ndarray,
    client_splits: List[Tuple[np.ndarray, np.ndarray]],
    max_overlap_frac: float = 0.10,
    log: logging.Logger = logger,
) -> Dict[str, Any]:
    """Report byte-identical row overlap between the fixed test set and each
    client's training split, plus internal test duplication.

    Behaviour
    ---------
    - Always logs, per client:
        * unique training-row hashes,
        * how many *training rows* (with multiplicity) share their feature
          vector with any test row,
        * how many *unique test hashes* are hit by that client.
    - Raises AssertionError only if the overall fraction of training rows
      hitting a test hash exceeds `max_overlap_frac`. Small overlap is
      expected for Edge-IIoTset because standardised network-flow feature
      vectors are frequently coarse enough that different real samples end
      up byte-identical after preprocessing (the test set itself contains
      ~3% internal hash duplicates for the same reason).

    Rationale: the user's spec calls for the overlap check to be "logged",
    not to reject the run outright. Silently ignoring it, or hard-failing on
    it, would both be wrong.
    """
    test_hashes_list = list(_row_hashes_iter(X_test))
    test_hash_set = set(test_hashes_list)

    n_test_rows = int(len(X_test))
    n_test_unique = len(test_hash_set)
    n_test_internal_dups = n_test_rows - n_test_unique

    per_client: List[Dict[str, int]] = []
    total_train_rows = 0
    total_train_rows_hitting_test = 0
    for cid, (X_c, _) in enumerate(client_splits):
        client_hashes = list(_row_hashes_iter(X_c))
        client_hash_set = set(client_hashes)
        rows_hit = sum(1 for h in client_hashes if h in test_hash_set)
        unique_hits = len(test_hash_set & client_hash_set)

        per_client.append({
            "client_id": cid,
            "n_train_rows": int(len(X_c)),
            "unique_train_hashes": len(client_hash_set),
            "train_rows_matching_a_test_row": rows_hit,
            "unique_test_hashes_hit": unique_hits,
        })
        total_train_rows += int(len(X_c))
        total_train_rows_hitting_test += rows_hit

        log.info(
            "[integrity] client %d: n_train=%d unique=%d "
            "rows_matching_test=%d unique_test_hashes_hit=%d",
            cid, len(X_c), len(client_hash_set), rows_hit, unique_hits,
        )

    frac = total_train_rows_hitting_test / max(total_train_rows, 1)
    log.info(
        "[integrity] test set: n=%d unique=%d internal_duplicates=%d",
        n_test_rows, n_test_unique, n_test_internal_dups,
    )
    log.info(
        "[integrity] overall: %d/%d = %.4f%% of train rows are byte-identical to some test row",
        total_train_rows_hitting_test, total_train_rows, frac * 100.0,
    )

    if frac > max_overlap_frac:
        raise AssertionError(
            f"[integrity] test/train row overlap fraction {frac:.4f} exceeds threshold "
            f"{max_overlap_frac:.4f}. Investigate: this may be genuine leakage."
        )

    return {
        "n_test_rows": n_test_rows,
        "n_test_unique_hashes": n_test_unique,
        "n_test_internal_duplicates": n_test_internal_dups,
        "total_train_rows": total_train_rows,
        "total_train_rows_matching_test": total_train_rows_hitting_test,
        "overall_overlap_frac": frac,
        "per_client": per_client,
    }


def _row_hashes_iter(X: np.ndarray):
    X = np.ascontiguousarray(X, dtype=np.float32)
    for row in X:
        yield hashlib.sha1(row.tobytes()).hexdigest()


def log_client_class_distributions(
    client_splits: List[Tuple[np.ndarray, np.ndarray]],
    log: logging.Logger = logger,
) -> List[Dict[str, int]]:
    """Log and return per-client class distribution using encoder mapping."""
    dists: List[Dict[str, int]] = []
    for cid, (_, y_c) in enumerate(client_splits):
        dist = class_distribution(y_c)
        dists.append(dist)
        log.info("[integrity] client %d train class dist: %s", cid, dist)
    return dists


# ---------------------------------------------------------------------------
# DP-SGD client training
# ---------------------------------------------------------------------------


@dataclass
class GradStepRecord:
    step: int
    pre_clip_norm: float
    post_clip_norm: float
    post_noise_norm: float
    clip_coef: float
    sigma: float
    loss: float


def _global_grad_norm(model: nn.Module) -> float:
    total_sq = 0.0
    for param in model.parameters():
        if param.grad is not None:
            total_sq += float(param.grad.data.norm(2).item()) ** 2
    return total_sq ** 0.5


def _weights_l2(weights) -> float:
    total_sq = 0.0
    for tensor in weights.values():
        total_sq += float(tensor.detach().float().norm(2).item()) ** 2
    return total_sq ** 0.5


def _weight_delta_norm(old_weights, new_weights) -> float:
    total_sq = 0.0
    for key in old_weights.keys():
        diff = new_weights[key].detach().float() - old_weights[key].detach().float()
        total_sq += float(diff.norm(2).item()) ** 2
    return total_sq ** 0.5


# ---------------------------------------------------------------------------
# Sigma calibration (per-round)
# ---------------------------------------------------------------------------


_RDP_ORDERS_DEFAULT: Tuple[float, ...] = (1.25, 1.5, 2, 3, 4, 5, 8, 16, 32, 64)


def _round_composed_epsilon(
    sigma: float,
    per_client_n_steps: List[int],
    per_client_sampling_rate: List[float],
    delta: float,
    orders: Tuple[float, ...] = _RDP_ORDERS_DEFAULT,
) -> float:
    """Composed (epsilon, delta) cost of one round at a fixed sigma.

    Sums RDP contributions across all (n_steps_c, q_c) pairs at each order,
    converts to (epsilon, delta), returns min over orders. Uses the exact
    same formulas as `privacy.privacy_accountant.RenyiPrivacyAccountant`.
    """
    if sigma <= 0.0 or not math.isfinite(sigma):
        return math.inf
    log_inv_delta = math.log(1.0 / delta)
    inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma)
    best_eps = math.inf
    for alpha in orders:
        rdp = 0.0
        for n_c, q_c in zip(per_client_n_steps, per_client_sampling_rate):
            q = min(1.0, max(0.0, float(q_c)))
            if q == 0.0 or n_c == 0:
                continue
            if q == 1.0:
                rdp += float(n_c) * alpha * inv_two_sigma_sq
            else:
                rdp += float(n_c) * (q * q) * alpha * inv_two_sigma_sq
        eps = rdp + log_inv_delta / (alpha - 1.0)
        if eps < best_eps:
            best_eps = eps
    return best_eps


def calibrate_sigma_for_round(
    target_epsilon: float,
    per_client_n_steps: List[int],
    per_client_sampling_rate: List[float],
    delta: float,
    orders: Tuple[float, ...] = _RDP_ORDERS_DEFAULT,
    sigma_lo: float = 1e-4,
    sigma_hi: float = 1e6,
    max_iter: int = 80,
    rel_tol: float = 1e-4,
) -> float:
    """Find sigma such that ONE round's composed epsilon equals `target_epsilon`.

    Definition of "one round": every gradient step across every client's
    local DP-SGD training this round, counted with its own Poisson
    subsampling rate `q_c = batch_size / len(client_c)`. Same accounting
    machinery as `privacy.privacy_accountant.RenyiPrivacyAccountant`.

    This is the standard Abadi et al. 2016 (moments accountant) calibration
    approach applied at round granularity: we pick the noise scale such
    that the round's real composed cost, not a single-application formula,
    matches the target.

    Behaviour at extreme targets
    ---------------------------
    - target > round_cost_at_sigma_lo: even minimal noise satisfies the
      target trivially; return sigma_lo (so we do not over-noise).
    - target < round_cost_at_sigma_hi: even huge noise still costs more
      than target; return sigma_hi with a warning (target unachievable).

    Contract
    --------
    Returns a positive `sigma` such that
        _round_composed_epsilon(sigma, ...) is close to target_epsilon
        (within rel_tol * target_epsilon).
    """
    if target_epsilon <= 0.0:
        raise ValueError(f"target_epsilon must be > 0, got {target_epsilon}")

    eps_at_lo = _round_composed_epsilon(
        sigma_lo, per_client_n_steps, per_client_sampling_rate, delta, orders
    )
    if eps_at_lo <= target_epsilon:
        return sigma_lo

    eps_at_hi = _round_composed_epsilon(
        sigma_hi, per_client_n_steps, per_client_sampling_rate, delta, orders
    )
    if eps_at_hi >= target_epsilon:
        # target unachievable at sigma_hi (typically because the round has
        # too many steps for target to be satisfiable at any finite sigma).
        return sigma_hi

    lo, hi = sigma_lo, sigma_hi
    for _ in range(max_iter):
        mid = math.sqrt(lo * hi)  # geometric midpoint (sigma spans many orders)
        eps_mid = _round_composed_epsilon(
            mid, per_client_n_steps, per_client_sampling_rate, delta, orders
        )
        if abs(eps_mid - target_epsilon) <= rel_tol * target_epsilon:
            return mid
        if eps_mid > target_epsilon:
            lo = mid  # need more noise
        else:
            hi = mid  # can reduce noise
    return math.sqrt(lo * hi)


def calibrate_sigma_client_level(
    target_epsilon: float,
    n_noise_events_per_round: int,
    delta: float,
    orders: Tuple[float, ...] = _RDP_ORDERS_DEFAULT,
) -> float:
    """Calibrate the noise MULTIPLIER z for client-level DP-FedAvg.

    One Gaussian release per client per round, each at sampling rate q=1
    (every client participates in every round, so there is no subsampling
    amplification). Returns z such that the round's composed
    (epsilon, delta) cost equals `target_epsilon`.

    Closed form: with n events at q=1,
        eps(alpha) = n*alpha/(2 z^2) + log(1/delta)/(alpha - 1)
    We reuse `_round_composed_epsilon` (which treats sigma as the noise
    multiplier) so the arithmetic is identical to the accountant's.

    The absolute noise standard deviation applied to the clipped update is
        sigma_abs = z * clip_norm.
    """
    return calibrate_sigma_for_round(
        target_epsilon=target_epsilon,
        per_client_n_steps=[1] * int(n_noise_events_per_round),
        per_client_sampling_rate=[1.0] * int(n_noise_events_per_round),
        delta=delta,
        orders=orders,
    )


@dataclass
class ClientLevelRecord:
    """Diagnostics for one client's client-level DP update."""

    client_id: int
    n_steps: int
    avg_loss: float
    pre_clip_update_norm: float
    post_clip_update_norm: float
    clip_coef: float
    noise_norm: float
    noised_update_norm: float
    noise_to_signal_ratio: float
    sigma_abs: float
    noise_multiplier: float


def train_client_clean_then_noise_update(
    X_local: np.ndarray,
    y_local: np.ndarray,
    global_weights,
    *,
    use_dp: bool,
    clip_norm: float,
    sigma_abs: float,
    noise_multiplier: float,
    n_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    input_dim: int,
    n_classes: int,
    client_seed: int,
    client_id: int = 0,
) -> Tuple[Optional[Dict[str, torch.Tensor]], ClientLevelRecord]:
    """Client-level DP-FedAvg local step (Geyer et al.; paper Eq. 1 + Eq. 2).

    1. Train locally with NO per-step noise and NO per-step gradient clipping
       (ordinary mini-batch SGD/Adam on the local dataset).
    2. Form the update delta_i = theta_local - theta_global.
    3. Clip delta_i to L2 norm `clip_norm` (this is the sensitivity bound).
    4. Add N(0, sigma_abs^2 I) ONCE to the clipped update.

    Returns (noised_update_delta_state_dict, diagnostics). The caller
    aggregates the returned deltas and adds the mean to theta_global.

    When `use_dp` is False, steps 3 and 4 are skipped and the raw delta is
    returned (so the same code path serves the NoDP row).
    """
    empty_ok = len(X_local) < 2 or len(np.unique(y_local)) < 2
    if empty_ok:
        zero_delta = {
            k: torch.zeros_like(v, dtype=torch.float32)
            for k, v in global_weights.items()
        }
        return zero_delta, ClientLevelRecord(
            client_id=client_id, n_steps=0, avg_loss=0.0,
            pre_clip_update_norm=0.0, post_clip_update_norm=0.0, clip_coef=1.0,
            noise_norm=0.0, noised_update_norm=0.0, noise_to_signal_ratio=0.0,
            sigma_abs=float(sigma_abs), noise_multiplier=float(noise_multiplier),
        )

    set_all_seeds(client_seed)

    model = IIoTClassifier(input_dim, n_classes)
    model.load_state_dict(copy.deepcopy(global_weights))
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.from_numpy(np.asarray(X_local, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_local, dtype=np.int64))
    loader = DataLoader(
        TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=True, drop_last=False
    )

    total_loss = 0.0
    n_steps = 0
    # ---- Step 1: CLEAN local training (no per-step clip, no per-step noise)
    for _epoch in range(n_epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_steps += 1
    avg_loss = total_loss / max(n_steps, 1)

    # ---- Step 2: form the update delta
    local_state = model.state_dict()
    delta: Dict[str, torch.Tensor] = {}
    for key in global_weights.keys():
        delta[key] = (
            local_state[key].detach().float() - global_weights[key].detach().float()
        )

    pre_clip_norm = math.sqrt(
        sum(float(t.norm(2).item()) ** 2 for t in delta.values())
    )

    if not use_dp:
        return delta, ClientLevelRecord(
            client_id=client_id, n_steps=n_steps, avg_loss=avg_loss,
            pre_clip_update_norm=pre_clip_norm,
            post_clip_update_norm=pre_clip_norm, clip_coef=1.0,
            noise_norm=0.0, noised_update_norm=pre_clip_norm,
            noise_to_signal_ratio=0.0,
            sigma_abs=0.0, noise_multiplier=0.0,
        )

    # ---- Step 3: clip the update to L2 norm C (sensitivity bound)
    clip_coef = min(1.0, clip_norm / (pre_clip_norm + 1e-12))
    for key in delta.keys():
        delta[key] = delta[key] * clip_coef
    post_clip_norm = math.sqrt(
        sum(float(t.norm(2).item()) ** 2 for t in delta.values())
    )

    # ---- Step 4: add Gaussian noise ONCE
    noise_sq = 0.0
    if sigma_abs > 0:
        for key in delta.keys():
            noise = torch.normal(mean=0.0, std=float(sigma_abs), size=delta[key].shape)
            noise_sq += float(noise.norm(2).item()) ** 2
            delta[key] = delta[key] + noise
    noise_norm = math.sqrt(noise_sq)
    noised_norm = math.sqrt(
        sum(float(t.norm(2).item()) ** 2 for t in delta.values())
    )

    return delta, ClientLevelRecord(
        client_id=client_id, n_steps=n_steps, avg_loss=avg_loss,
        pre_clip_update_norm=pre_clip_norm,
        post_clip_update_norm=post_clip_norm,
        clip_coef=clip_coef,
        noise_norm=noise_norm,
        noised_update_norm=noised_norm,
        noise_to_signal_ratio=(
            noise_norm / post_clip_norm if post_clip_norm > 0 else float("inf")
        ),
        sigma_abs=float(sigma_abs),
        noise_multiplier=float(noise_multiplier),
    )


def apply_mean_update(global_weights, client_deltas: List[Dict[str, torch.Tensor]]):
    """theta_{t+1} = theta_t + mean_i(delta_i).

    Uniform (unweighted) mean, matching the existing `fedavg_aggregate`
    used by the per-step path, so the two mechanisms differ ONLY in where
    noise is applied. NOTE: paper Eq. 2 specifies |D_i|/sum|D_j| weighting;
    neither path implements that weighting. Flagged in the mechanism report.
    """
    if not client_deltas:
        return copy.deepcopy(global_weights)
    new_weights = copy.deepcopy(global_weights)
    n = float(len(client_deltas))
    for key in new_weights.keys():
        acc = torch.zeros_like(new_weights[key], dtype=torch.float32)
        for delta in client_deltas:
            acc = acc + delta[key].detach().float()
        new_weights[key] = new_weights[key].detach().float() + acc / n
    return new_weights


def train_client_dpsgd_verified(
    X_local: np.ndarray,
    y_local: np.ndarray,
    global_weights,
    *,
    use_dp: bool,
    epsilon: float,
    clip_norm: float,
    delta: float,
    n_epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    input_dim: int,
    n_classes: int,
    client_seed: int,
    grad_diagnostics: Optional[List[GradStepRecord]] = None,
    sigma_override: Optional[float] = None,
) -> Tuple[Any, float, int, float]:
    """Train one client for one federated round.

    Returns (new_weights, avg_loss, n_steps, sigma_used).
    If `grad_diagnostics` is a list, one `GradStepRecord` is appended per
    gradient step (used by the smoke test to prove DP is real).

    NoDP (`use_dp=False`) skips BOTH clipping and noise. Static-eps uses real
    per-parameter Gaussian noise.

    Sigma selection
    ---------------
    - If `sigma_override` is not None and `use_dp` is True, uses that
      value directly. Callers should compute it via
      `calibrate_sigma_for_round()` so that the round's composed cost
      matches the target per-round epsilon (paper Section III-D honest
      accounting).
    - If `sigma_override` is None and `use_dp` is True, falls back to
      paper Eq. 1's single-application Gaussian mechanism formula
        sigma = clip_norm * sqrt(2*ln(1.25/delta)) / epsilon.
      This is the LEGACY behaviour used to produce the archived Static-eps
      runs at `results/tables/archive_uncalibrated_sigma/`. Under it, the
      round's real composed cost exceeds the nominal epsilon (see
      `results/tables/stage3a_sigma_calibration_report.md`).
    """
    if len(X_local) < 2 or len(np.unique(y_local)) < 2:
        return copy.deepcopy(global_weights), 0.0, 0, 0.0

    set_all_seeds(client_seed)

    model = IIoTClassifier(input_dim, n_classes)
    if global_weights is not None:
        model.load_state_dict(copy.deepcopy(global_weights))
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    if use_dp:
        if sigma_override is not None:
            sigma = float(sigma_override)
        else:
            sigma = float(clip_norm * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon)
    else:
        sigma = 0.0

    X_t = torch.from_numpy(np.asarray(X_local, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_local, dtype=np.int64))
    loader = DataLoader(
        TensorDataset(X_t, y_t),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    total_loss = 0.0
    n_steps = 0

    for _epoch in range(n_epochs):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()

            pre_clip_norm = _global_grad_norm(model)

            if use_dp:
                clip_coef = min(1.0, clip_norm / (pre_clip_norm + 1e-6))
                with torch.no_grad():
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.data.mul_(clip_coef)
                post_clip_norm = _global_grad_norm(model)

                if sigma > 0:
                    with torch.no_grad():
                        for param in model.parameters():
                            if param.grad is not None:
                                noise = torch.normal(
                                    mean=0.0,
                                    std=sigma,
                                    size=param.grad.shape,
                                )
                                param.grad.data.add_(noise)
                post_noise_norm = _global_grad_norm(model)
            else:
                clip_coef = 1.0
                post_clip_norm = pre_clip_norm
                post_noise_norm = pre_clip_norm

            if grad_diagnostics is not None:
                grad_diagnostics.append(
                    GradStepRecord(
                        step=n_steps,
                        pre_clip_norm=pre_clip_norm,
                        post_clip_norm=post_clip_norm,
                        post_noise_norm=post_noise_norm,
                        clip_coef=clip_coef,
                        sigma=sigma,
                        loss=float(loss.item()),
                    )
                )

            optimizer.step()
            total_loss += float(loss.item())
            n_steps += 1

    avg_loss = total_loss / max(n_steps, 1)
    return model.state_dict(), avg_loss, n_steps, sigma


# ---------------------------------------------------------------------------
# Full pipeline (one seed, one config)
# ---------------------------------------------------------------------------


def run_seed_config(
    *,
    seed: int,
    dp_config: DPConfig,
    training_config: TrainingConfig,
    client_splits: List[Tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Optional[List[str]] = None,
    epsilon_schedule: Optional[List[float]] = None,
    capture_grad_diagnostics_first_round: bool = False,
    grad_diag_capture_rounds: Optional[List[int]] = None,
    grad_diag_capture_first_n_steps: int = 5,
    log: logging.Logger = logger,
) -> Dict[str, Any]:
    """Run one (seed, config) end-to-end. Returns a per-round metric dict.

    Pre-flight integrity: verifies test/train row overlap (report-only) and
    logs per-client class distributions before any training starts.

    `epsilon_schedule` is a list of length `training_config.n_rounds`. When
    provided, overrides `dp_config.static_epsilon` per round (used by the
    adaptive DQN row). For Static and NoDP rows, leave None.

    Gradient diagnostic capture options
    -----------------------------------
    - `capture_grad_diagnostics_first_round=True` (legacy): captures every
      gradient step of client 0 for round 1 only. Kept for Stage 1
      backwards compatibility.
    - `grad_diag_capture_rounds=[r1, r2, ...]` (1-indexed): captures the
      first `grad_diag_capture_first_n_steps` steps of client 0 for each
      listed round. Preferred for Stage 2+ (samples different points in
      training rather than exhausting a single round).
    """
    if class_names is None:
        class_names = load_class_names()

    log.info("=" * 72)
    log.info(
        "run_seed_config: seed=%d config=%s use_dp=%s eps=%s rounds=%d",
        seed,
        dp_config.name,
        dp_config.use_dp,
        dp_config.static_epsilon,
        training_config.n_rounds,
    )
    log.info("=" * 72)

    # ---- Pre-flight integrity checks
    integrity: Dict[str, Any] = {}
    integrity["encoder_class_order"] = list(class_names)
    integrity["row_overlap"] = analyze_test_train_row_overlap(
        X_test, client_splits, log=log
    )
    integrity["client_class_dists"] = log_client_class_distributions(client_splits, log=log)
    integrity["global_test_class_dist"] = class_distribution(y_test)
    log.info("[integrity] global test class dist: %s", integrity["global_test_class_dist"])

    # ---- Initialise global model
    set_all_seeds(seed)
    init_model = IIoTClassifier(training_config.input_dim, training_config.n_classes)
    global_weights = copy.deepcopy(init_model.state_dict())
    init_weights_l2 = _weights_l2(global_weights)
    log.info("[init] initial global weights L2 norm = %.6f", init_weights_l2)

    # ---- Accountant
    if dp_config.use_dp:
        accountant = RenyiPrivacyAccountant(delta=dp_config.delta)
    else:
        accountant = None

    per_round_records: List[Dict[str, Any]] = []
    round0_grad_records: List[GradStepRecord] = []
    multi_round_grad_records: Dict[int, List[GradStepRecord]] = {}

    capture_round_set = set(int(r) for r in (grad_diag_capture_rounds or []))

    # Precompute per-client (n_steps, q) for this training config so sigma
    # calibration does not depend on runtime state.
    per_client_n_steps_for_round: List[int] = []
    per_client_sampling_rate: List[float] = []
    for _cid, (X_c, _y_c) in enumerate(client_splits):
        if len(X_c) < training_config.batch_size:
            per_client_n_steps_for_round.append(0)
            per_client_sampling_rate.append(0.0)
            continue
        per_client_n_steps_for_round.append(
            training_config.n_epochs_per_round
            * math.ceil(len(X_c) / training_config.batch_size)
        )
        per_client_sampling_rate.append(
            training_config.batch_size / float(len(X_c))
        )

    for round_idx in range(training_config.n_rounds):
        if epsilon_schedule is not None:
            round_epsilon = float(epsilon_schedule[round_idx])
        elif dp_config.use_dp:
            if dp_config.static_epsilon is None:
                raise ValueError(
                    f"DP is enabled but no static_epsilon and no schedule provided "
                    f"for {dp_config.name}"
                )
            round_epsilon = float(dp_config.static_epsilon)
        else:
            round_epsilon = math.inf

        # ---- Sigma selection (per-round calibrated OR legacy Eq. 1)
        if dp_config.use_dp:
            if dp_config.dp_mechanism == "client_level_dpfedavg":
                # One Gaussian release per client per round, q=1.
                if dp_config.use_sigma_calibration:
                    z = calibrate_sigma_client_level(
                        target_epsilon=round_epsilon,
                        n_noise_events_per_round=len(client_splits),
                        delta=dp_config.delta,
                    )
                    sigma_source = "client_level_calibrated"
                else:
                    z = float(
                        math.sqrt(2.0 * math.log(1.25 / dp_config.delta)) / round_epsilon
                    )
                    sigma_source = "client_level_eq1"
                sigma_for_clients: Optional[float] = float(z * dp_config.clip_norm)
                noise_multiplier_this_round = float(z)
            elif dp_config.use_sigma_calibration:
                calibrated_sigma_this_round = calibrate_sigma_for_round(
                    target_epsilon=round_epsilon,
                    per_client_n_steps=per_client_n_steps_for_round,
                    per_client_sampling_rate=per_client_sampling_rate,
                    delta=dp_config.delta,
                )
                sigma_for_clients = float(calibrated_sigma_this_round)
                noise_multiplier_this_round = float(calibrated_sigma_this_round)
                sigma_source = "calibrated_per_round"
            else:
                sigma_for_clients = None  # train_client_dpsgd_verified uses Eq. 1
                noise_multiplier_this_round = float(
                    dp_config.clip_norm
                    * math.sqrt(2.0 * math.log(1.25 / dp_config.delta))
                    / round_epsilon
                )
                sigma_source = "eq1_legacy"
        else:
            sigma_for_clients = None
            noise_multiplier_this_round = 0.0
            sigma_source = "no_dp"

        weights_before = copy.deepcopy(global_weights)
        round_number = round_idx + 1

        # ===== CLIENT-LEVEL DP-FedAvg branch (paper Eq. 1 + Eq. 2 literal) =====
        if dp_config.dp_mechanism == "client_level_dpfedavg":
            client_deltas: List[Dict[str, torch.Tensor]] = []
            client_level_records: List[ClientLevelRecord] = []
            for cid, (X_c, y_c) in enumerate(client_splits):
                delta_i, cl_rec = train_client_clean_then_noise_update(
                    X_c,
                    y_c,
                    global_weights=global_weights,
                    use_dp=dp_config.use_dp,
                    clip_norm=dp_config.clip_norm,
                    sigma_abs=float(sigma_for_clients or 0.0),
                    noise_multiplier=noise_multiplier_this_round,
                    n_epochs=training_config.n_epochs_per_round,
                    batch_size=training_config.batch_size,
                    lr=training_config.lr,
                    weight_decay=training_config.weight_decay,
                    input_dim=training_config.input_dim,
                    n_classes=training_config.n_classes,
                    client_seed=seed * 10_000 + round_idx * 100 + cid,
                    client_id=cid,
                )
                client_deltas.append(delta_i)
                client_level_records.append(cl_rec)

            global_weights = apply_mean_update(global_weights, client_deltas)
            delta_norm = _weight_delta_norm(weights_before, global_weights)
            round_sigma_used = float(sigma_for_clients or 0.0)

            # Accounting: one Gaussian release per client per round at q=1.
            if accountant is not None and noise_multiplier_this_round > 0:
                for _cid in range(len(client_splits)):
                    accountant.step(noise_multiplier_this_round, sampling_rate=1.0)
            cumulative_rdp_eps = (
                float(accountant.get_epsilon()) if accountant is not None else 0.0
            )

            acc, macro_f1, weighted_f1, per_class = evaluate_model(
                global_weights, X_test, y_test,
                input_dim=training_config.input_dim, class_names=class_names,
            )

            if dp_config.use_dp and noise_multiplier_this_round > 0:
                predicted_round_eps = _round_composed_epsilon(
                    noise_multiplier_this_round,
                    [1] * len(client_splits),
                    [1.0] * len(client_splits),
                    dp_config.delta,
                )
            else:
                predicted_round_eps = 0.0

            mean_ratio = float(
                np.mean([r.noise_to_signal_ratio for r in client_level_records])
            ) if client_level_records else 0.0

            record = {
                "round": round_number,
                "epsilon_this_round": None if math.isinf(round_epsilon) else round_epsilon,
                "sigma_this_round": round_sigma_used,
                "noise_multiplier": noise_multiplier_this_round,
                "sigma_source": sigma_source,
                "dp_mechanism": dp_config.dp_mechanism,
                "predicted_round_composed_epsilon": float(predicted_round_eps),
                "gradient_steps_total": sum(r.n_steps for r in client_level_records),
                "global_weight_delta_l2": delta_norm,
                "accuracy": float(acc),
                "macro_f1": float(macro_f1),
                "weighted_f1": float(weighted_f1),
                "per_class_f1": {k: float(v) for k, v in per_class.items()},
                "cumulative_rdp_epsilon": cumulative_rdp_eps,
                "mean_noise_to_signal_ratio": mean_ratio,
                "client_level_records": [asdict(r) for r in client_level_records],
                "per_client": [
                    {"client_id": r.client_id, "n_train": int(len(client_splits[r.client_id][0])),
                     "n_steps": r.n_steps, "avg_loss": r.avg_loss}
                    for r in client_level_records
                ],
            }
            per_round_records.append(record)
            log.info(
                "[seed=%d %s|client-level] round %d: eps=%s z=%.4f sigma_abs=%.4f "
                "acc=%.4f macro_f1=%.4f rdp_eps=%.4f delta_l2=%.4f "
                "noise/signal=%.1f steps=%d",
                seed, dp_config.name, round_number,
                f"{round_epsilon:.4f}" if math.isfinite(round_epsilon) else "inf",
                noise_multiplier_this_round, round_sigma_used,
                acc, macro_f1, cumulative_rdp_eps, delta_norm, mean_ratio,
                record["gradient_steps_total"],
            )
            continue
        # ===== end client-level branch =====

        client_new_weights = []
        round_sigma_used: float = 0.0
        per_client_summary: List[Dict[str, Any]] = []

        for cid, (X_c, y_c) in enumerate(client_splits):
            legacy_capture = (
                capture_grad_diagnostics_first_round
                and round_idx == 0
                and cid == 0
            )
            multi_capture = (
                cid == 0 and round_number in capture_round_set
            )

            client_diag: Optional[List[GradStepRecord]] = None
            multi_sink: Optional[List[GradStepRecord]] = None
            if legacy_capture:
                client_diag = round0_grad_records
            elif multi_capture:
                multi_sink = []
                client_diag = multi_sink
                multi_round_grad_records[round_number] = multi_sink

            new_w, avg_loss, n_steps, sigma = train_client_dpsgd_verified(
                X_c,
                y_c,
                global_weights=global_weights,
                use_dp=dp_config.use_dp,
                epsilon=round_epsilon,
                clip_norm=dp_config.clip_norm,
                delta=dp_config.delta,
                n_epochs=training_config.n_epochs_per_round,
                batch_size=training_config.batch_size,
                lr=training_config.lr,
                weight_decay=training_config.weight_decay,
                input_dim=training_config.input_dim,
                n_classes=training_config.n_classes,
                client_seed=seed * 10_000 + round_idx * 100 + cid,
                grad_diagnostics=client_diag,
                sigma_override=sigma_for_clients,
            )
            if multi_sink is not None and grad_diag_capture_first_n_steps is not None:
                del multi_sink[grad_diag_capture_first_n_steps:]
            client_new_weights.append(new_w)
            round_sigma_used = sigma
            per_client_summary.append(
                {"client_id": cid, "n_train": int(len(X_c)), "n_steps": n_steps, "avg_loss": avg_loss}
            )

        # ---- FedAvg (real weight averaging)
        global_weights = fedavg_aggregate(client_new_weights, training_config.input_dim)
        delta_norm = _weight_delta_norm(weights_before, global_weights)

        # ---- Privacy accounting: RDP per gradient step under Poisson-like
        # sampling q = batch_size / len(client_dataset).
        if accountant is not None and round_sigma_used > 0:
            for cid, (X_c, _) in enumerate(client_splits):
                if len(X_c) < training_config.batch_size:
                    continue
                q = training_config.batch_size / float(len(X_c))
                n_client_steps = (
                    training_config.n_epochs_per_round
                    * math.ceil(len(X_c) / training_config.batch_size)
                )
                for _ in range(n_client_steps):
                    accountant.step(round_sigma_used, sampling_rate=q)

        cumulative_rdp_eps = (
            float(accountant.get_epsilon()) if accountant is not None else 0.0
        )

        # ---- Evaluate on real held-out global test set
        acc, macro_f1, weighted_f1, per_class = evaluate_model(
            global_weights,
            X_test,
            y_test,
            input_dim=training_config.input_dim,
            class_names=class_names,
        )

        # Predicted 1-round composed cost at chosen sigma (for auditability).
        # For calibrated runs, this should be ~= round_epsilon; for legacy
        # Eq. 1 runs, it will be higher than round_epsilon.
        if dp_config.use_dp and round_sigma_used > 0:
            predicted_round_eps = _round_composed_epsilon(
                round_sigma_used,
                per_client_n_steps_for_round,
                per_client_sampling_rate,
                dp_config.delta,
            )
        else:
            predicted_round_eps = 0.0

        # Per-step noise-to-signal diagnostic: at each step the clipped
        # gradient has norm <= clip_norm while the injected noise vector has
        # expected norm sigma*sqrt(d). Reported so the two mechanisms can be
        # compared on the same diagnostic.
        if dp_config.use_dp and round_sigma_used > 0:
            _n_params = sum(int(t.numel()) for t in global_weights.values())
            _expected_noise_norm = round_sigma_used * math.sqrt(_n_params)
            _per_step_ratio = _expected_noise_norm / max(dp_config.clip_norm, 1e-12)
        else:
            _per_step_ratio = 0.0

        record = {
            "round": round_idx + 1,
            "epsilon_this_round": None if math.isinf(round_epsilon) else round_epsilon,
            "sigma_this_round": round_sigma_used,
            "noise_multiplier": noise_multiplier_this_round,
            "sigma_source": sigma_source,
            "dp_mechanism": dp_config.dp_mechanism,
            "mean_noise_to_signal_ratio": float(_per_step_ratio),
            "predicted_round_composed_epsilon": float(predicted_round_eps),
            "gradient_steps_total": sum(c["n_steps"] for c in per_client_summary),
            "global_weight_delta_l2": delta_norm,
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "per_class_f1": {k: float(v) for k, v in per_class.items()},
            "cumulative_rdp_epsilon": cumulative_rdp_eps,
            "per_client": per_client_summary,
        }
        per_round_records.append(record)

        log.info(
            "[seed=%d %s] round %d: eps=%s sigma=%.4f "
            "acc=%.4f macro_f1=%.4f rdp_eps=%.4f delta_l2=%.4f steps=%d",
            seed,
            dp_config.name,
            round_idx + 1,
            f"{round_epsilon:.4f}" if math.isfinite(round_epsilon) else "inf",
            round_sigma_used,
            acc,
            macro_f1,
            cumulative_rdp_eps,
            delta_norm,
            record["gradient_steps_total"],
        )

    multi_round_grad_out: Dict[str, List[Dict[str, Any]]] = {}
    for round_number, records in multi_round_grad_records.items():
        multi_round_grad_out[str(round_number)] = [asdict(r) for r in records]

    result = {
        "seed": seed,
        "config": asdict(dp_config),
        "training_config": asdict(training_config),
        "integrity": integrity,
        "per_round": per_round_records,
        "final": per_round_records[-1] if per_round_records else None,
        "first_round_first_client_grad_records": [
            asdict(r) for r in round0_grad_records
        ],
        "multi_round_first_client_grad_records": multi_round_grad_out,
    }
    return result


# ---------------------------------------------------------------------------
# Data loading (encoder-driven)
# ---------------------------------------------------------------------------


def load_client_splits(
    n_clients: int = 10,
    subsample_per_client: Optional[int] = None,
    seed: int = 42,
    processed_dir: Optional[Path] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Load real preprocessed client training splits.

    If `subsample_per_client` is set, each client's training data is randomly
    subsampled to that size (used only for the Stage 1 smoke test).
    """
    import pickle

    if processed_dir is None:
        processed_dir = _PROJECT_ROOT / "data" / "processed"
    processed_dir = Path(processed_dir)

    rng = np.random.default_rng(seed)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for cid in range(n_clients):
        path = processed_dir / f"client_{cid}_preprocessed.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Missing preprocessed client file: {path}")
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        X_train, y_train = data["train"]
        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        if subsample_per_client is not None and len(X_train) > subsample_per_client:
            idx = rng.choice(len(X_train), size=subsample_per_client, replace=False)
            X_train = X_train[idx]
            y_train = y_train[idx]
        splits.append((X_train, y_train))
    return splits


def load_training_pool(
    n_clients: int = 10,
    processed_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate all preprocessed clients' training data into one pool.

    Returned pool represents the full real Edge-IIoTset training data
    (before any Dirichlet re-partition). The pool preserves the encoder-
    derived integer labels; class-name mapping is via
    `data.class_utils.load_class_names`.
    """
    import pickle

    if processed_dir is None:
        processed_dir = _PROJECT_ROOT / "data" / "processed"
    processed_dir = Path(processed_dir)

    Xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for cid in range(n_clients):
        path = processed_dir / f"client_{cid}_preprocessed.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Missing preprocessed client file: {path}")
        with open(path, "rb") as handle:
            data = pickle.load(handle)
        X, y = data["train"]
        Xs.append(np.asarray(X, dtype=np.float32))
        ys.append(np.asarray(y, dtype=np.int64))
    return np.vstack(Xs), np.concatenate(ys)


def dirichlet_partition(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    n_clients: int,
    alpha: float = 0.5,
    seed: int = 42,
    min_samples_per_client: int = 1,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Label-Dirichlet non-IID partition (standard FL benchmark).

    For each class c, samples a proportion vector p_c ~ Dirichlet(alpha *
    ones(n_clients)) and assigns that fraction of class-c samples to each
    client. Small alpha -> more heterogeneous; alpha=0.5 is the moderate
    non-IID default in recent FL literature.

    Returns (client_splits, meta) where `meta` records the per-class
    proportion draws so the partition is fully reproducible from
    (seed, alpha, n_clients, class counts).
    """
    if alpha <= 0:
        raise ValueError("alpha must be > 0")

    rng = np.random.default_rng(seed)
    y_pool = np.asarray(y_pool, dtype=np.int64)
    n_classes = int(y_pool.max()) + 1

    per_client_index_lists: List[List[int]] = [[] for _ in range(n_clients)]
    proportions_by_class: Dict[int, List[float]] = {}
    counts_by_class: Dict[int, int] = {}

    for c in range(n_classes):
        idx_c = np.where(y_pool == c)[0]
        counts_by_class[c] = int(len(idx_c))
        if len(idx_c) == 0:
            proportions_by_class[c] = [0.0] * n_clients
            continue

        rng.shuffle(idx_c)
        props = rng.dirichlet(alpha * np.ones(n_clients))
        proportions_by_class[c] = [float(p) for p in props]

        # Cut positions in idx_c
        cuts = (np.cumsum(props)[:-1] * len(idx_c)).astype(int)
        splits = np.split(idx_c, cuts)
        for k, split in enumerate(splits):
            per_client_index_lists[k].extend(split.tolist())

    client_splits: List[Tuple[np.ndarray, np.ndarray]] = []
    per_client_sizes: List[int] = []
    for k in range(n_clients):
        idx_arr = np.array(per_client_index_lists[k], dtype=np.int64)
        rng.shuffle(idx_arr)
        Xk = X_pool[idx_arr]
        yk = y_pool[idx_arr]
        client_splits.append((Xk, yk))
        per_client_sizes.append(int(len(idx_arr)))

    # Loud failure if any client got fewer than the minimum required samples
    for k, size in enumerate(per_client_sizes):
        if size < min_samples_per_client:
            raise AssertionError(
                f"Dirichlet(alpha={alpha}) partition left client {k} with only "
                f"{size} samples (< min {min_samples_per_client}). Retry with a "
                f"different seed or larger alpha."
            )

    meta = {
        "alpha": float(alpha),
        "seed": int(seed),
        "n_clients": int(n_clients),
        "n_classes": int(n_classes),
        "pool_size": int(len(y_pool)),
        "class_counts_in_pool": counts_by_class,
        "proportions_by_class": proportions_by_class,
        "per_client_sizes": per_client_sizes,
    }
    return client_splits, meta


def load_global_test(
    subsample: Optional[int] = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load the fixed held-out global test set (real Edge-IIoTset)."""
    X = np.load(_PROJECT_ROOT / "results" / "test_set_X.npy")
    y = np.load(_PROJECT_ROOT / "results" / "test_set_y.npy")
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if subsample is not None and len(X) > subsample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X), size=subsample, replace=False)
        X = X[idx]
        y = y[idx]
    return X, y


# ---------------------------------------------------------------------------
# Convenience I/O
# ---------------------------------------------------------------------------


def save_result_json(result: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=_json_default)


def _json_default(value: Any):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return str(value)
