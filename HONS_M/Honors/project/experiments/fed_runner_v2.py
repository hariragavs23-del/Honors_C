"""
Federated training runner on the corrected DP-SGD core (`dpsgd_v2`).

One entry point, `run_federated()`, produces every row of the rebuilt
Table III: NoDP, Static-eps for any eps, and (via `epsilon_schedule`) the
DQN-Adaptive row. No row uses a different model, optimiser, partition,
aggregation rule, or accountant.

Per round t:
  1. eps_t := static target, or schedule[t] for the adaptive row
  2. z_t   := calibrate_noise_multiplier(eps_t, q, steps_per_round, delta)
             so the round's EXACT composed cost equals eps_t
  3. every client runs `steps_per_round` DP-SGD steps (Poisson sample ->
     per-example clip to C -> sum -> add N(0,(z_t C)^2) -> / expected batch)
  4. server aggregates with paper Eq. 2 weights |D_i| / sum_j |D_j|
  5. accountant composes this round exactly; cumulative epsilon is the
     example-level guarantee (max over clients == any client, since all
     clients share q and steps)
  6. global model evaluated on the fixed held-out test set
"""

from __future__ import annotations

import copy
import json
import logging
import math
import pickle
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.class_utils import class_distribution, load_class_names  # noqa: E402
from experiments.dpsgd_v2 import (  # noqa: E402
    ExampleLevelAccountant,
    StepDiag,
    calibrate_noise_multiplier,
    disable_dropout_,
    ghost_grad_sum_clipped,
    round_epsilon,
    train_client_round,
    weighted_fedavg,
)
from models.dpsgd_federated import IIoTClassifier  # noqa: E402

logger = logging.getLogger(__name__)


def _mean_or_nan(vals: Sequence[float]) -> float:
    """Mean of the finite entries; NaN if there are none.

    Numerically identical to np.nanmean, including returning NaN for an all-NaN
    input, but without the RuntimeWarning that np.nanmean emits on an empty
    slice. An all-NaN input means the run has diverged.
    """
    finite = [float(v) for v in vals if v is not None and math.isfinite(v)]
    return float(np.mean(finite)) if finite else float("nan")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class RunConfig:
    """One experimental row."""

    name: str
    use_dp: bool
    epsilon_t: Optional[float] = None      # per-round target; None for NoDP
    q: float = 0.05                        # Poisson sampling rate (all clients)
    local_epochs: float = 1.0              # steps_per_round = local_epochs / q
    clip_norm: float = 1.0
    delta: float = 1e-5
    optimizer: str = "adam"
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 1e-4
    n_rounds: int = 50
    input_dim: int = 42
    n_classes: int = 5
    disable_dropout: bool = True
    chunk_size: int = 1024   # only used by the vmap backend
    # "ghost" = exact closed-form per-example clipping for all-Linear nets
    # (~13x faster, verified equivalent to "vmap" to ~4e-8). See dpsgd_v2.
    backend: str = "ghost"
    # Diagnostic only: disable per-example clipping (NoDP runs only). Used to
    # test whether clipping is doing optimisation work as well as privacy work.
    clip_enabled: bool = True

    @property
    def steps_per_round(self) -> int:
        return max(1, int(round(self.local_epochs / self.q)))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_training_pool(n_clients: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for cid in range(n_clients):
        p = _ROOT / "data" / "processed" / f"client_{cid}_preprocessed.pkl"
        if not p.exists():
            raise FileNotFoundError(p)
        with open(p, "rb") as fh:
            d = pickle.load(fh)
        X, y = d["train"]
        Xs.append(np.asarray(X, dtype=np.float32))
        ys.append(np.asarray(y, dtype=np.int64))
    return np.vstack(Xs), np.concatenate(ys)


def load_global_test() -> Tuple[np.ndarray, np.ndarray]:
    X = np.load(_ROOT / "results" / "test_set_X.npy").astype(np.float32)
    y = np.load(_ROOT / "results" / "test_set_y.npy").astype(np.int64)
    return X, y


def load_validation_split(
    splits: List[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray,
           Dict[str, Any]]:
    """Apply the P3 per-client validation holdout to an existing partition.

    Takes the UNMODIFIED Dirichlet partition and returns (reduced_splits,
    X_val, y_val, meta), where reduced_splits are the 85% training portions and
    (X_val, y_val) is the union of the 15% held-out portions. The partition
    itself is untouched, so client membership matches every P1/P2/P2.5 run.

    Requires results/tables/v3/p3_validation_split.npz, written by
    experiments/p3_validation_shard.py.
    """
    p = _ROOT / "results" / "tables" / "v3" / "p3_validation_split.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found; run experiments/p3_validation_shard.py first"
        )
    z = np.load(p, allow_pickle=True)
    meta = json.loads(str(z["meta"][0]))
    reduced: List[Tuple[np.ndarray, np.ndarray]] = []
    Xv, yv = [], []
    for cid, (X_c, y_c) in enumerate(splits):
        ti = z[f"trn_{cid}"]
        vi = z[f"val_{cid}"]
        reduced.append((X_c[ti], y_c[ti]))
        Xv.append(X_c[vi]); yv.append(y_c[vi])
    return reduced, np.vstack(Xv), np.concatenate(yv), meta


def dirichlet_partition(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    alpha: float,
    seed: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Label-Dirichlet non-IID partition (fixed across all rows)."""
    rng = np.random.default_rng(seed)
    n_classes = int(y.max()) + 1
    buckets: List[List[int]] = [[] for _ in range(n_clients)]
    props_by_class: Dict[int, List[float]] = {}
    for c in range(n_classes):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        props = rng.dirichlet(alpha * np.ones(n_clients))
        props_by_class[c] = [float(p) for p in props]
        cuts = (np.cumsum(props)[:-1] * len(idx)).astype(int)
        for k, part in enumerate(np.split(idx, cuts)):
            buckets[k].extend(part.tolist())
    splits = []
    for k in range(n_clients):
        ix = np.array(buckets[k], dtype=np.int64)
        rng.shuffle(ix)
        splits.append((X[ix], y[ix]))
    meta = {
        "alpha": float(alpha),
        "seed": int(seed),
        "n_clients": int(n_clients),
        "pool_size": int(len(y)),
        "per_client_sizes": [int(len(s[1])) for s in splits],
        "proportions_by_class": props_by_class,
    }
    return splits, meta


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(
    state: Dict[str, torch.Tensor],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    input_dim: int,
    n_classes: int,
) -> Dict[str, Any]:
    model = IIoTClassifier(input_dim, n_classes)
    model.load_state_dict(state)
    model.eval()  # dropout off, no grad
    with torch.no_grad():
        preds = (
            model(torch.from_numpy(X_test)).argmax(dim=1).numpy()
        )
    labels = list(range(len(class_names)))
    rep = classification_report(
        y_test, preds, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_test, preds, average="weighted", zero_division=0)
        ),
        "per_class_f1": {c: float(rep[c]["f1-score"]) for c in class_names},
        "per_class_recall": {c: float(rep[c]["recall"]) for c in class_names},
        "per_class_precision": {c: float(rep[c]["precision"]) for c in class_names},
        "confusion_matrix": confusion_matrix(y_test, preds, labels=labels).tolist(),
    }


# ---------------------------------------------------------------------------
# Integrity
# ---------------------------------------------------------------------------


def row_overlap_report(
    X_test: np.ndarray, splits: List[Tuple[np.ndarray, np.ndarray]]
) -> Dict[str, Any]:
    import hashlib

    def hashes(A: np.ndarray):
        A = np.ascontiguousarray(A, dtype=np.float32)
        return [hashlib.sha1(r.tobytes()).hexdigest() for r in A]

    th = hashes(X_test)
    ts = set(th)
    tot = 0
    hit = 0
    for X_c, _ in splits:
        ch = hashes(X_c)
        tot += len(ch)
        hit += sum(1 for h in ch if h in ts)
    return {
        "n_test_rows": len(th),
        "n_test_unique": len(ts),
        "n_test_internal_duplicates": len(th) - len(ts),
        "total_train_rows": tot,
        "train_rows_matching_test": hit,
        "overlap_frac": hit / max(tot, 1),
    }


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run_federated(
    *,
    seed: int,
    cfg: RunConfig,
    client_splits: List[Tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Optional[List[str]] = None,
    epsilon_schedule: Optional[Sequence[float]] = None,
    capture_step_diag_rounds: Sequence[int] = (),
    capture_norm_rounds: Sequence[int] = (),
    # Optional SECOND evaluation set scored from the same global model every
    # round. Used by P3 to score one trained model on both the validation shard
    # and the test set, which separates the scoring-set effect from the
    # data-volume effect when auditing a configuration selection.
    X_eval2: Optional[np.ndarray] = None,
    y_eval2: Optional[np.ndarray] = None,
    eval2_label: str = "eval2",
    # Optional PROBE set: a fixed, identified subset of training examples whose
    # exact unclipped per-example gradient norms are measured at the GLOBAL
    # model at the end of selected rounds. Used by P3 item C to test whether the
    # same individual examples are persistently in the clipped set, which a
    # marginal distribution cannot show.
    probe_X: Optional[np.ndarray] = None,
    probe_y: Optional[np.ndarray] = None,
    probe_rounds: Sequence[int] = (),
    probe_chunk: int = 512,
    integrity: Optional[Dict[str, Any]] = None,
    log: logging.Logger = logger,
    progress_every: int = 1,
) -> Dict[str, Any]:
    if class_names is None:
        class_names = load_class_names()

    steps = cfg.steps_per_round
    sizes = [int(len(y)) for _, y in client_splits]
    model_ctor = lambda: IIoTClassifier(cfg.input_dim, cfg.n_classes)

    torch.manual_seed(seed)
    np.random.seed(seed)
    init = model_ctor()
    if cfg.disable_dropout:
        disable_dropout_(init)
    global_state = {k: v.detach().clone() for k, v in init.state_dict().items()}

    accountant = ExampleLevelAccountant(delta=cfg.delta) if cfg.use_dp else None

    log.info(
        "run: %s seed=%d rounds=%d q=%.4f steps/round=%d local_epochs=%.2f "
        "opt=%s lr=%g C=%.2f delta=%g dp=%s backend=%s",
        cfg.name, seed, cfg.n_rounds, cfg.q, steps, cfg.local_epochs,
        cfg.optimizer, cfg.lr, cfg.clip_norm, cfg.delta, cfg.use_dp,
        cfg.backend,
    )

    # Pre-compute z per distinct target so calibration is not repeated.
    z_cache: Dict[float, float] = {}

    def z_for(eps_t: float) -> float:
        key = round(float(eps_t), 10)
        if key not in z_cache:
            z_cache[key] = calibrate_noise_multiplier(
                eps_t, cfg.q, steps, cfg.delta
            )
        return z_cache[key]

    per_round: List[Dict[str, Any]] = []
    step_diags: Dict[int, List[Dict[str, Any]]] = {}
    capture = set(int(r) for r in capture_step_diag_rounds)
    capture_norms = set(int(r) for r in capture_norm_rounds)
    norm_stats: Dict[int, Dict[str, Any]] = {}
    probe_at = set(int(r) for r in probe_rounds)
    probe_norms: Dict[int, List[float]] = {}
    t_start = time.perf_counter()

    def _probe(state: Dict[str, torch.Tensor]) -> List[float]:
        """Exact unclipped per-example gradient norms of the probe set.

        Measured at the GLOBAL model, so the values are comparable across
        rounds and across configurations. Uses a clip norm large enough that
        the clipping factor is always 1, i.e. the returned gradients are the
        ordinary ones and only the norms are read out.
        """
        m = model_ctor()
        m.load_state_dict(copy.deepcopy(state))
        m.train()
        if cfg.disable_dropout:
            disable_dropout_(m)
        Xp = torch.from_numpy(np.asarray(probe_X, dtype=np.float32))
        yp = torch.from_numpy(np.asarray(probe_y, dtype=np.int64))
        out: List[float] = []
        for i in range(0, Xp.shape[0], probe_chunk):
            sink: List[float] = []
            ghost_grad_sum_clipped(m, Xp[i:i + probe_chunk],
                                   yp[i:i + probe_chunk], 1e9,
                                   norm_sink=sink)
            out.extend(sink)
        return out

    for rnd in range(1, cfg.n_rounds + 1):
        if cfg.use_dp:
            eps_t = (
                float(epsilon_schedule[rnd - 1])
                if epsilon_schedule is not None
                else float(cfg.epsilon_t)
            )
            z_t = z_for(eps_t)
        else:
            eps_t, z_t = float("inf"), 0.0

        new_states: List[Dict[str, torch.Tensor]] = []
        client_results = []
        sink: Optional[List[StepDiag]] = [] if rnd in capture else None
        # Read-only capture of the exact unclipped per-example gradient norms
        # across ALL clients for this round (used to site the clipping norm C).
        nsink: Optional[List[float]] = [] if rnd in capture_norms else None

        for cid, (X_c, y_c) in enumerate(client_splits):
            st, res = train_client_round(
                X_c, y_c, global_state,
                model_ctor=model_ctor,
                use_dp=cfg.use_dp,
                q=cfg.q, z=z_t, clip_norm=cfg.clip_norm, steps=steps,
                lr=cfg.lr, weight_decay=cfg.weight_decay,
                optimizer_name=cfg.optimizer, momentum=cfg.momentum,
                seed=seed * 1_000_003 + rnd * 1_009 + cid,
                client_id=cid,
                chunk_size=cfg.chunk_size,
                disable_dropout=cfg.disable_dropout,
                backend=cfg.backend,
                clip_enabled=cfg.clip_enabled,
                collect_step_diag=(sink is not None and cid == 0),
                step_diag_sink=sink if cid == 0 else None,
                norm_sink=nsink,
            )
            new_states.append(st)
            client_results.append(res)

        prev = global_state
        global_state = weighted_fedavg(new_states, sizes)
        delta_l2 = math.sqrt(
            sum(
                float((global_state[k].float() - prev[k].float()).norm(2).item()) ** 2
                for k in prev
            )
        )

        if accountant is not None:
            accountant.add_round(cfg.q, z_t, steps)
            cum_eps = accountant.epsilon()
        else:
            cum_eps = 0.0

        ev = evaluate(
            global_state, X_test, y_test, class_names, cfg.input_dim, cfg.n_classes
        )

        rec: Dict[str, Any] = {
            "round": rnd,
            "epsilon_t": None if math.isinf(eps_t) else eps_t,
            "noise_multiplier_z": z_t,
            "sigma_abs": z_t * cfg.clip_norm,
            "steps_per_client": steps,
            "q": cfg.q,
            "cumulative_epsilon": cum_eps,
            "realised_round_epsilon": (
                round_epsilon(cfg.q, z_t, steps, cfg.delta) if cfg.use_dp else 0.0
            ),
            "global_update_l2": delta_l2,
            "mean_frac_clipped": float(
                np.mean([r.frac_clipped for r in client_results])
            ),
            "mean_per_example_grad_norm": float(
                np.mean([r.mean_per_example_norm for r in client_results])
            ),
            "mean_noise_to_signal": float(
                np.mean([r.mean_noise_to_signal for r in client_results])
            ),
            "mean_batch": float(np.mean([r.mean_batch for r in client_results])),
            # Guarded rather than np.nanmean: when a run has diverged to NaN
            # weights EVERY client's loss is NaN, and np.nanmean over an
            # all-NaN slice emits "RuntimeWarning: Mean of empty slice" once
            # per round per run. The value is identical (NaN) either way, but
            # the warning buried the divergence signal under hundreds of lines.
            # Divergence itself is recorded by global_update_l2 being non-finite.
            "mean_client_loss": _mean_or_nan(
                [r.avg_loss for r in client_results]
            ),
            "per_client": [asdict(r) for r in client_results],
        }
        rec.update(ev)

        if X_eval2 is not None and y_eval2 is not None:
            rec[eval2_label] = evaluate(
                global_state, X_eval2, y_eval2, class_names,
                cfg.input_dim, cfg.n_classes,
            )

        per_round.append(rec)

        if sink is not None:
            step_diags[rnd] = [asdict(s) for s in sink]

        if rnd in probe_at and probe_X is not None and probe_y is not None:
            probe_norms[rnd] = _probe(global_state)

        if nsink:
            arr = np.asarray(nsink, dtype=np.float64)
            qs = [1, 5, 10, 25, 50, 75, 90, 95, 99]
            norm_stats[rnd] = {
                "n_examples": int(arr.size),
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "min": float(arr.min()),
                "max": float(arr.max()),
                "percentiles": {
                    f"p{p}": float(np.percentile(arr, p)) for p in qs
                },
                # fraction that WOULD be clipped at a range of candidate norms
                "frac_above": {
                    f"C{c}": float((arr > c).mean())
                    for c in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
                },
            }

        if rnd % max(1, progress_every) == 0 or rnd == cfg.n_rounds:
            log.info(
                "[%s seed=%d] r%02d/%d eps_t=%s z=%.4f acc=%.4f mF1=%.4f "
                "cumEps=%.3f clip%%=%.2f n/s=%.2f dL2=%.4f loss=%.4f",
                cfg.name, seed, rnd, cfg.n_rounds,
                "inf" if math.isinf(eps_t) else f"{eps_t:g}",
                z_t, ev["accuracy"], ev["macro_f1"], cum_eps,
                rec["mean_frac_clipped"], rec["mean_noise_to_signal"],
                delta_l2, rec["mean_client_loss"],
            )

    wall = time.perf_counter() - t_start
    accs = [r["accuracy"] for r in per_round]
    out: Dict[str, Any] = {
        "seed": seed,
        "config": asdict(cfg),
        "steps_per_round": steps,
        "class_names": class_names,
        "per_round": per_round,
        "final": per_round[-1] if per_round else None,
        "best_accuracy": max(accs) if accs else None,
        "best_accuracy_round": (int(np.argmax(accs)) + 1) if accs else None,
        "final_cumulative_epsilon": per_round[-1]["cumulative_epsilon"] if per_round else None,
        "distinct_accuracy_values": len(set(round(a, 10) for a in accs)),
        "step_diagnostics": step_diags,
        "grad_norm_stats": norm_stats,
        "probe_norms": probe_norms,
        "accountant_history": accountant.history if accountant else [],
        "accountant_rdp_vector": accountant.rdp_vector() if accountant else [],
        "wallclock_seconds": wall,
        "wallclock_hms": time.strftime("%H:%M:%S", time.gmtime(wall)),
    }
    if integrity is not None:
        out["integrity"] = integrity
    return out


def save_json(obj: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=default)
