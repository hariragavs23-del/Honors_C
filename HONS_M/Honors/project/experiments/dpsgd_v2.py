"""
Corrected DP-SGD federated core (v2).

This module replaces the DP mechanics in `experiments/canonical_pipeline.py`.
The v1 path is left on disk untouched as an audit trail; nothing here imports
its DP functions.

Five confirmed correctness bugs in v1, all fixed here
-----------------------------------------------------

B1. BATCH-MEAN CLIPPING instead of PER-EXAMPLE CLIPPING.
    v1 clipped the batch-averaged gradient to norm C and then added
    N(0, (zC)^2) to that average. Abadi et al. 2016 Alg. 1 requires clipping
    EACH per-example gradient to C, summing, adding N(0,(zC)^2) to the SUM,
    then dividing by the batch size.
    Consequences of the v1 form:
      - the sensitivity of a batch mean to one example is not bounded by C,
        so the subsampled-Gaussian RDP analysis did not apply and the
        reported epsilon was not rigorously supported;
      - noise:signal was z*sqrt(d)/C ~= 130 instead of z*sqrt(d)/B, i.e. it
        threw away a factor of B (~128-1000x) of signal-to-noise for free.
    Fixed by `per_example_grad_sum_clipped()` + division by expected batch.

B2. CRUDE SUBSAMPLED-GAUSSIAN RDP.
    v1 used rdp = q^2 * alpha / (2 z^2), a small-q/small-alpha approximation.
    Measured against the exact bound at q=0.01, z=1.0, 100 steps it gives
    eps=0.503 where the true value is 1.303 -- it UNDERSTATED privacy cost
    by 2.6x. Fixed by delegating to `opacus.accountants.analysis.rdp`
    (Mironov et al. exact subsampled-Gaussian RDP).

B3. RDP COMPOSED ACROSS CLIENTS BY SUMMING.
    Client datasets are DISJOINT, so an individual example belongs to exactly
    one client. The released global models depend on that example only
    through its own client's noisy updates; every other client's releases are
    independent of it. Example-level DP therefore composes over ONE client's
    step sequence, and the dataset-level guarantee is the MAX over clients,
    not the sum. v1 summed over all 10 clients, a ~10x overstatement.
    Fixed: all clients share one sampling rate q and step count, so the
    per-client cost is identical and max == any. See `round_epsilon()`.

B4. NARROW RDP ORDER GRID (max alpha = 64).
    Made low-epsilon targets appear unreachable (a spurious eps >= 0.183
    floor) and left cumulative epsilon needlessly loose. Fixed by `ORDERS`
    below, which spans alpha in [1.01, 4096].

B5. UNWEIGHTED FEDAVG.
    Paper Eq. 2 specifies theta = sum_i (|D_i| / sum_j |D_j|) theta_i.
    v1's `fedavg_aggregate` took an unweighted mean, which is a different
    estimator under the Dirichlet(0.5) partition where client sizes span
    1,500 to 22,200. Fixed by `weighted_fedavg()`.

Additional correctness item
---------------------------
v1 used shuffled fixed-size minibatches. The subsampled-Gaussian amplification
analysis assumes POISSON sampling (each example included independently with
probability q). `poisson_sample()` implements that.

Sampling / accounting convention used here
------------------------------------------
- One sampling rate `q` shared by all clients => identical per-client privacy
  cost, so the max-over-clients guarantee is exactly one client's chain.
- Steps per client per round = round(local_epochs / q). At q=0.05 and
  local_epochs=1 that is 20 steps, and the expected batch for client c is
  q*|D_c| (so larger clients contribute larger batches, which is what we
  want).
- The privatised gradient is (sum of clipped per-example grads + noise)
  divided by the EXPECTED batch size q*|D_c|, which keeps the estimator
  unbiased under Poisson sampling.
- Noise multiplier `z` is calibrated per round so that the round's exact
  composed (epsilon, delta) cost equals the round's target epsilon_t.
- Reported cumulative epsilon composes ALL steps taken so far in one exact
  call (tighter than summing per-round epsilons).
"""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.func import functional_call, grad, vmap

from opacus.accountants.analysis import rdp as _rdp

# Opacus emits a UserWarning when the optimal RDP order sits at a grid edge.
# ORDERS below is wide enough that this is informational; silence it so logs
# stay readable.
warnings.filterwarnings(
    "ignore", message="Optimal order is the .* alpha", category=UserWarning
)

# ---------------------------------------------------------------------------
# RDP order grid (fixes B4)
# ---------------------------------------------------------------------------

ORDERS: Tuple[float, ...] = tuple(
    [1.0 + x / 100.0 for x in range(1, 10)]        # 1.01 .. 1.09
    + [1.0 + x / 10.0 for x in range(1, 10)]       # 1.1  .. 1.9
    + [float(x) for x in range(2, 64)]             # 2 .. 63
    + [64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 1024.0, 2048.0, 4096.0]
)


# ---------------------------------------------------------------------------
# Accounting (fixes B2, B3, B4)
# ---------------------------------------------------------------------------


def steps_rdp(q: float, z: float, steps: int) -> np.ndarray:
    """Exact subsampled-Gaussian RDP vector for `steps` steps at rate q."""
    if steps <= 0 or z <= 0:
        return np.zeros(len(ORDERS))
    return np.asarray(
        _rdp.compute_rdp(q=float(q), noise_multiplier=float(z), steps=int(steps),
                         orders=list(ORDERS)),
        dtype=np.float64,
    )


def eps_from_rdp(rdp_vec: np.ndarray, delta: float) -> float:
    """Convert an accumulated RDP vector to (epsilon, delta)-DP."""
    if not np.any(rdp_vec > 0):
        return 0.0
    eps, _order = _rdp.get_privacy_spent(
        orders=list(ORDERS), rdp=list(rdp_vec), delta=float(delta)
    )
    return float(eps)


def round_epsilon(q: float, z: float, steps_per_client: int, delta: float) -> float:
    """Epsilon for ONE round under example-level DP.

    Because client datasets are disjoint and every client uses the same
    (q, z, steps), the max-over-clients guarantee equals one client's cost.
    This is the B3 fix: no summation over clients.
    """
    return eps_from_rdp(steps_rdp(q, z, steps_per_client), delta)


def calibrate_noise_multiplier(
    target_epsilon: float,
    q: float,
    steps_per_client: int,
    delta: float,
    z_lo: float = 1e-3,
    z_hi: float = 1e6,
    max_iter: int = 200,
    rel_tol: float = 1e-6,
) -> float:
    """Smallest z whose one-round exact composed cost equals `target_epsilon`.

    Monotone decreasing in z, so a geometric bisection is exact to tolerance.
    """
    if target_epsilon <= 0:
        raise ValueError("target_epsilon must be > 0")
    if round_epsilon(q, z_lo, steps_per_client, delta) <= target_epsilon:
        return z_lo
    if round_epsilon(q, z_hi, steps_per_client, delta) >= target_epsilon:
        return z_hi
    lo, hi = z_lo, z_hi
    for _ in range(max_iter):
        mid = math.sqrt(lo * hi)
        e = round_epsilon(q, mid, steps_per_client, delta)
        if abs(e - target_epsilon) <= rel_tol * target_epsilon:
            return mid
        if e > target_epsilon:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


class ExampleLevelAccountant:
    """Accumulates exact RDP for one client's chain (== the global guarantee).

    All clients share (q, z, steps) so a single chain represents the
    worst-case example. Tracks the full (q, z, steps) history so cumulative
    epsilon is computed by composing everything at once rather than summing
    per-round epsilons.
    """

    def __init__(self, delta: float = 1e-5) -> None:
        self.delta = float(delta)
        self._rdp = np.zeros(len(ORDERS), dtype=np.float64)
        self.history: List[Dict[str, float]] = []

    def add_round(self, q: float, z: float, steps: int) -> None:
        self._rdp += steps_rdp(q, z, steps)
        self.history.append({"q": float(q), "z": float(z), "steps": int(steps)})

    def epsilon(self) -> float:
        return eps_from_rdp(self._rdp, self.delta)

    def epsilon_if(self, q: float, z: float, steps: int) -> float:
        """Epsilon that WOULD result from one more round at (q, z, steps).

        O(1) in the number of rounds already composed: RDP is additive, so the
        candidate cost is one vector addition rather than a replay of history.
        """
        return eps_from_rdp(self._rdp + steps_rdp(q, z, steps), self.delta)

    def rdp_vector(self) -> List[float]:
        return [float(v) for v in self._rdp]


# ---------------------------------------------------------------------------
# Poisson sampling (amplification-analysis prerequisite)
# ---------------------------------------------------------------------------


def poisson_sample(n: int, q: float, generator: torch.Generator) -> torch.Tensor:
    """Indices of a Poisson subsample: each of n items included w.p. q."""
    mask = torch.rand(n, generator=generator) < q
    return mask.nonzero(as_tuple=True)[0]


# ---------------------------------------------------------------------------
# Per-example gradients + clipping (fixes B1)
# ---------------------------------------------------------------------------


def disable_dropout_(model: nn.Module) -> int:
    """Put every Dropout module in eval mode (identity). Returns how many.

    Rationale: with dropout active, `vmap` needs `randomness='different'`,
    which (a) makes per-example gradients depend on how the batch is chunked
    and (b) stacks sampling noise on top of DP noise. DP-SGD already
    regularises heavily, so the standard practice is to train without
    dropout. Disabling it makes per-example gradients a deterministic
    function of the parameters and the batch, which is what makes the
    clipping invariant testable and the runs exactly reproducible.
    Applied identically to the NoDP and DP paths so no row is advantaged.
    """
    n = 0
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.eval()
            n += 1
    return n


def _make_per_sample_grad_fn(model: nn.Module, deterministic: bool = True):
    """vmap(grad(per-sample loss)).

    deterministic=True  -> randomness='error': asserts the model has no live
                           randomness, so chunking cannot change the result.
    deterministic=False -> randomness='different': each sample draws its own
                           dropout mask (results then depend on chunk size).
    """

    def loss_fn(params, buffers, x, y):
        out = functional_call(model, (params, buffers), (x.unsqueeze(0),))
        return F.cross_entropy(out, y.unsqueeze(0))

    return vmap(
        grad(loss_fn),
        in_dims=(None, None, 0, 0),
        randomness="error" if deterministic else "different",
    )


@dataclass
class StepDiag:
    step: int
    batch_size: int
    mean_per_example_norm: float
    max_per_example_norm: float
    frac_clipped: float
    clipped_sum_norm: float
    noise_norm: float
    privatised_grad_norm: float
    noise_to_signal: float
    loss: float


def per_example_grad_sum_clipped(
    model: nn.Module,
    params: Dict[str, torch.Tensor],
    buffers: Dict[str, torch.Tensor],
    grad_fn,
    X: torch.Tensor,
    y: torch.Tensor,
    clip_norm: float,
    chunk_size: int = 256,
) -> Tuple[Dict[str, torch.Tensor], float, float, float]:
    """Sum of per-example gradients, each clipped to L2 norm `clip_norm`.

    Chunked so peak memory stays bounded even when a Poisson sample is large
    (a 22k-example client at q=0.05 draws ~1,100 samples; materialising all
    per-example gradients at once would be ~230 MB).

    Returns (summed_clipped_grads, mean_norm, max_norm, frac_clipped).
    """
    total: Dict[str, torch.Tensor] = {
        k: torch.zeros_like(v) for k, v in params.items()
    }
    norms_all: List[torch.Tensor] = []
    n = X.shape[0]

    for start in range(0, n, chunk_size):
        xb = X[start : start + chunk_size]
        yb = y[start : start + chunk_size]
        per_sample = grad_fn(params, buffers, xb, yb)

        b = xb.shape[0]
        sq = torch.zeros(b)
        for g in per_sample.values():
            sq += g.reshape(b, -1).pow(2).sum(dim=1)
        norms = sq.sqrt()
        norms_all.append(norms)

        # Per-example scaling factor min(1, C/||g_i||)
        factor = (clip_norm / (norms + 1e-6)).clamp(max=1.0)
        for k, g in per_sample.items():
            shape = [b] + [1] * (g.dim() - 1)
            total[k] += (g * factor.reshape(shape)).sum(dim=0)

    if norms_all:
        all_norms = torch.cat(norms_all)
        mean_norm = float(all_norms.mean().item())
        max_norm = float(all_norms.max().item())
        frac_clipped = float((all_norms > clip_norm).float().mean().item())
    else:
        mean_norm = max_norm = frac_clipped = 0.0

    return total, mean_norm, max_norm, frac_clipped


def _dict_norm(d: Dict[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float(t.norm(2).item()) ** 2 for t in d.values()))


# ---------------------------------------------------------------------------
# Fast EXACT per-example clipping for all-Linear networks ("ghost norm")
# ---------------------------------------------------------------------------
#
# vmap materialises a [B, d] per-example gradient tensor and pays a fixed
# per-call overhead, which dominates when there are many small steps
# (here 200 optimiser steps per federated round). For a network whose only
# parameterised layers are nn.Linear, both the per-example gradient NORMS and
# the CLIPPED SUM can be computed in closed form from two quantities that a
# single backward pass already provides:
#
#   for a Linear layer with input a_i (in,) and pre-activation output z_i,
#       dL/dW_i = g_i a_i^T   where g_i = dL/dz_i
#       ||dL/dW_i||_F^2 = ||g_i||^2 * ||a_i||^2
#       ||dL/db_i||^2   = ||g_i||^2
#   so the per-example squared norm contributed by that layer is
#       ||g_i||^2 * (||a_i||^2 + 1)
#   and, given per-example scale factors c_i,
#       sum_i c_i dL/dW_i = (c * g)^T @ a        (one matmul)
#       sum_i c_i dL/db_i = (c * g).sum(0)
#
# This is algebraically identical to clipping each per-example gradient and
# summing -- not an approximation. `verify_dpsgd_v2.py` checks it against the
# vmap path to ~1e-6.
#
# Requires the loss to be summed (not averaged) so that g_i are true
# per-example gradients.


def _linear_layers(model: nn.Module) -> List[nn.Linear]:
    return [m for m in model.modules() if isinstance(m, nn.Linear)]


def supports_ghost_clipping(model: nn.Module) -> bool:
    """True iff every parameterised module is nn.Linear (so the closed form
    applies) and the model exposes a `net` Sequential we can walk in order."""
    if not hasattr(model, "net") or not isinstance(model.net, nn.Sequential):
        return False
    for module in model.modules():
        if module is model or isinstance(module, nn.Sequential):
            continue
        if list(module.parameters(recurse=False)) and not isinstance(module, nn.Linear):
            return False
    return True


def ghost_grad_sum_clipped(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    clip_norm: float,
    norm_sink: Optional[List[float]] = None,
) -> Tuple[Dict[str, torch.Tensor], float, float, float]:
    """Exact clipped sum of per-example gradients, without materialising them.

    Returns (summed_clipped_grads_by_param_name, mean_norm, max_norm,
    frac_clipped) -- the same contract as `per_example_grad_sum_clipped`.

    If `norm_sink` is given, the exact UNCLIPPED per-example gradient norms are
    appended to it. This is a read-only diagnostic: it does not touch the
    returned gradients, so numerics are unaffected (verified by
    verify_dpsgd_v2.py, which reproduces bitwise with and without it).
    """
    acts: List[torch.Tensor] = []
    pre: List[torch.Tensor] = []
    lins: List[nn.Linear] = []
    names: List[Tuple[str, str]] = []

    name_of = {id(m): n for n, m in model.named_modules()}

    h = X
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            acts.append(h)
            h = layer(h)
            pre.append(h)
            lins.append(layer)
            base = name_of[id(layer)]
            names.append((f"{base}.weight", f"{base}.bias"))
        else:
            h = layer(h)

    loss = F.cross_entropy(h, y, reduction="sum")
    grads = torch.autograd.grad(loss, pre)

    b = X.shape[0]
    sq = torch.zeros(b)
    for a, g in zip(acts, grads):
        sq = sq + g.pow(2).sum(dim=1) * (a.pow(2).sum(dim=1) + 1.0)
    norms = sq.clamp(min=0).sqrt()

    if norm_sink is not None:
        norm_sink.extend(norms.detach().tolist())

    factor = (clip_norm / (norms + 1e-6)).clamp(max=1.0)

    out: Dict[str, torch.Tensor] = {}
    for lin, a, g, (wn, bn) in zip(lins, acts, grads, names):
        gc = g * factor.unsqueeze(1)
        out[wn] = gc.transpose(0, 1) @ a
        if lin.bias is not None:
            out[bn] = gc.sum(dim=0)

    return (
        out,
        float(norms.mean().item()),
        float(norms.max().item()),
        float((norms > clip_norm).float().mean().item()),
    )


# ---------------------------------------------------------------------------
# One client, one federated round
# ---------------------------------------------------------------------------


@dataclass
class ClientRoundResult:
    client_id: int
    n_train: int
    n_steps: int
    expected_batch: float
    mean_batch: float
    avg_loss: float
    mean_per_example_norm: float
    max_per_example_norm: float
    frac_clipped: float
    mean_noise_to_signal: float
    update_norm: float


def train_client_round(
    X_local: np.ndarray,
    y_local: np.ndarray,
    global_state: Dict[str, torch.Tensor],
    *,
    model_ctor,
    use_dp: bool,
    q: float,
    z: float,
    clip_norm: float,
    steps: int,
    lr: float,
    weight_decay: float,
    optimizer_name: str,
    momentum: float,
    seed: int,
    client_id: int = 0,
    chunk_size: int = 256,
    disable_dropout: bool = True,
    backend: str = "ghost",
    clip_enabled: bool = True,
    collect_step_diag: bool = False,
    step_diag_sink: Optional[List[StepDiag]] = None,
    norm_sink: Optional[List[float]] = None,
) -> Tuple[Dict[str, torch.Tensor], ClientRoundResult]:
    """Run `steps` DP-SGD steps on one client and return its new local state.

    Every step, on every path:
      1. Poisson-sample the local dataset at rate q
      2. per-example gradients, each clipped to `clip_norm`
      3. sum them
      4. add N(0, (z*clip_norm)^2 I) to the SUM   [skipped when z == 0]
      5. divide by the EXPECTED batch size q*|D_c|
      6. hand the result to the optimiser as the gradient

    `use_dp=False` sets z = 0, i.e. NoDP is this identical algorithm with
    sigma = 0. Sampling, clipping, optimiser and step count are unchanged, so
    the ONLY difference between the NoDP row and a Static-eps row is the
    Gaussian noise. This is deliberate: it makes the noise the single
    controlled variable.
    """
    torch.manual_seed(seed)
    np.random.seed(seed % (2**31 - 1))
    gen = torch.Generator().manual_seed(seed)

    # Safety: per-example clipping is what bounds sensitivity. Adding noise
    # without clipping gives NO differential-privacy guarantee, so that
    # combination must be impossible to request by accident. clip_enabled=False
    # is permitted only as a NoDP (z=0) optimisation diagnostic.
    if (not clip_enabled) and use_dp and z > 0:
        raise ValueError(
            "clip_enabled=False with use_dp=True and z>0 is not a valid DP "
            "mechanism: without per-example clipping the sensitivity is "
            "unbounded and the epsilon accounting is meaningless."
        )

    model = model_ctor()
    model.load_state_dict(copy.deepcopy(global_state))
    model.train()
    if disable_dropout:
        disable_dropout_(model)

    if optimizer_name == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "sgd":
        optimizer = optim.SGD(
            model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
        )
    else:
        raise ValueError(f"unknown optimizer {optimizer_name!r}")

    use_ghost = backend == "ghost" and supports_ghost_clipping(model)
    if backend == "ghost" and not use_ghost:
        raise ValueError(
            "backend='ghost' requested but the model has non-Linear "
            "parameterised layers; use backend='vmap'"
        )
    grad_fn = (
        None if use_ghost
        else _make_per_sample_grad_fn(model, deterministic=disable_dropout)
    )
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    X_t = torch.from_numpy(np.asarray(X_local, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_local, dtype=np.int64))
    n_local = X_t.shape[0]
    expected_batch = q * n_local
    sigma_abs = z * clip_norm if use_dp else 0.0

    losses: List[float] = []
    batch_sizes: List[int] = []
    mean_norms: List[float] = []
    max_norms: List[float] = []
    frac_clips: List[float] = []
    n_to_s: List[float] = []

    for step in range(steps):
        idx = poisson_sample(n_local, q, gen)
        bs = int(idx.numel())
        batch_sizes.append(bs)

        params = {k: v.detach() for k, v in model.named_parameters()}

        if bs == 0:
            # Poisson can yield an empty sample. The correct behaviour is to
            # still release noise (the step is accounted either way), so the
            # gradient is pure noise / expected_batch.
            summed = {k: torch.zeros_like(v) for k, v in params.items()}
            mean_norm = max_norm = frac_clipped = 0.0
            loss_val = float("nan")
        else:
            Xb, yb = X_t[idx], y_t[idx]
            # Per-example clipping is applied on EVERY path, including the
            # non-private one. NoDP is therefore exactly this algorithm with
            # sigma = 0, so the injected noise is the single difference
            # between the NoDP row and the Static-eps rows. (Leaving NoDP
            # unclipped would confound two variables and, empirically, made
            # SGD(lr=0.5, mom=0.9) diverge to NaN on some seeds because a
            # rare large gradient is unbounded without clipping.)
            if not clip_enabled:
                # Diagnostic path only (NoDP): ordinary summed gradient, no
                # per-example clipping. Used to test whether clipping is doing
                # optimisation work in addition to privacy work.
                model.zero_grad(set_to_none=True)
                _loss = F.cross_entropy(model(Xb), yb, reduction="sum")
                _loss.backward()
                summed = {
                    k: (p.grad.detach().clone() if p.grad is not None
                        else torch.zeros_like(p))
                    for k, p in model.named_parameters()
                }
                model.zero_grad(set_to_none=True)
                mean_norm = _dict_norm(summed) / max(bs, 1)
                max_norm = float("nan")
                frac_clipped = 0.0
            elif use_ghost:
                summed, mean_norm, max_norm, frac_clipped = ghost_grad_sum_clipped(
                    model, Xb, yb, clip_norm, norm_sink=norm_sink
                )
            else:
                summed, mean_norm, max_norm, frac_clipped = per_example_grad_sum_clipped(
                    model, params, buffers, grad_fn, Xb, yb, clip_norm, chunk_size
                )
            with torch.no_grad():
                out = model(Xb)
                loss_val = float(F.cross_entropy(out, yb).item())

        losses.append(loss_val)
        signal_norm = _dict_norm(summed)

        # Add noise to the SUM, then divide by the EXPECTED batch size.
        noise_sq = 0.0
        privatised: Dict[str, torch.Tensor] = {}
        for k, v in summed.items():
            if sigma_abs > 0:
                noise = torch.normal(
                    mean=0.0, std=sigma_abs, size=v.shape, generator=gen
                )
                noise_sq += float(noise.norm(2).item()) ** 2
                privatised[k] = (v + noise) / expected_batch
            else:
                privatised[k] = v / max(expected_batch, 1e-12)
        noise_norm = math.sqrt(noise_sq)
        ratio = noise_norm / signal_norm if signal_norm > 0 else float("nan")

        mean_norms.append(mean_norm)
        max_norms.append(max_norm)
        frac_clips.append(frac_clipped)
        if math.isfinite(ratio):
            n_to_s.append(ratio)

        if collect_step_diag and step_diag_sink is not None:
            step_diag_sink.append(
                StepDiag(
                    step=step,
                    batch_size=bs,
                    mean_per_example_norm=mean_norm,
                    max_per_example_norm=max_norm,
                    frac_clipped=frac_clipped,
                    clipped_sum_norm=signal_norm,
                    noise_norm=noise_norm,
                    privatised_grad_norm=_dict_norm(privatised),
                    noise_to_signal=ratio,
                    loss=loss_val,
                )
            )

        # Apply as gradient (name-based so the vmap and ghost backends, which
        # both key by parameter name, are interchangeable)
        optimizer.zero_grad(set_to_none=True)
        named = dict(model.named_parameters())
        for k, g in privatised.items():
            named[k].grad = g.detach().clone()
        optimizer.step()

    new_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    update_norm = math.sqrt(
        sum(
            float((new_state[k].float() - global_state[k].float()).norm(2).item()) ** 2
            for k in global_state
        )
    )
    finite_losses = [x for x in losses if math.isfinite(x)]

    return new_state, ClientRoundResult(
        client_id=client_id,
        n_train=int(n_local),
        n_steps=int(steps),
        expected_batch=float(expected_batch),
        mean_batch=float(np.mean(batch_sizes)) if batch_sizes else 0.0,
        avg_loss=float(np.mean(finite_losses)) if finite_losses else float("nan"),
        mean_per_example_norm=float(np.mean(mean_norms)) if mean_norms else 0.0,
        max_per_example_norm=float(np.max(max_norms)) if max_norms else 0.0,
        frac_clipped=float(np.mean(frac_clips)) if frac_clips else 0.0,
        mean_noise_to_signal=float(np.mean(n_to_s)) if n_to_s else 0.0,
        update_norm=update_norm,
    )


# ---------------------------------------------------------------------------
# Aggregation (fixes B5) -- paper Eq. 2
# ---------------------------------------------------------------------------


def weighted_fedavg(
    client_states: List[Dict[str, torch.Tensor]],
    client_sizes: Sequence[int],
) -> Dict[str, torch.Tensor]:
    """theta = sum_i (|D_i| / sum_j |D_j|) * theta_i   (paper Eq. 2)."""
    if not client_states:
        raise ValueError("no client states to aggregate")
    total = float(sum(client_sizes))
    if total <= 0:
        raise ValueError("client sizes sum to zero")
    weights = [float(n) / total for n in client_sizes]
    out: Dict[str, torch.Tensor] = {}
    for key in client_states[0].keys():
        acc = torch.zeros_like(client_states[0][key], dtype=torch.float32)
        for w, st in zip(weights, client_states):
            acc += w * st[key].float()
        out[key] = acc
    return out
