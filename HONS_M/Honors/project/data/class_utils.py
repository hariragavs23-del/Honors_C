"""
Canonical class-name loader for Edge-IIoTset. Reads directly from the fitted
LabelEncoder pickle. Any code that reports per-class metrics MUST route through
here so that class-name-to-index mapping cannot drift between pipelines.

Rationale: `evaluation/metrics.py` previously hardcoded
    CLASS_NAMES = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
but the fitted encoder maps alphabetically
    ['DDoS', 'MITM', 'Malware', 'Normal', 'Reconnaissance'],
which silently swapped every per-class F1 across pipelines (see
`docs/audits/phase_0b_static_baseline_audit.md` sections 3 and 4.3).
There is now exactly one source of truth: the encoder file.
"""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ENCODER_PATH = _PROJECT_ROOT / "results" / "models" / "label_encoder.pkl"


@lru_cache(maxsize=4)
def load_class_names(encoder_path: Optional[str] = None) -> List[str]:
    """Return class names in encoder index order.

    Cached so repeated calls in the same process do not re-read the pickle.
    """
    path = Path(encoder_path) if encoder_path is not None else _DEFAULT_ENCODER_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Label encoder not found at {path}. Run data/preprocess.py first."
        )
    with open(path, "rb") as handle:
        encoder = pickle.load(handle)
    if not hasattr(encoder, "classes_"):
        raise TypeError(f"Object at {path} is not a fitted LabelEncoder.")
    return [str(name) for name in encoder.classes_]


def class_distribution(y: np.ndarray) -> Dict[str, int]:
    """Return {class_name: count} for a label vector, using encoder mapping."""
    class_names = load_class_names()
    unique, counts = np.unique(y, return_counts=True)
    dist: Dict[str, int] = {name: 0 for name in class_names}
    for idx, count in zip(unique, counts):
        idx = int(idx)
        if idx < 0 or idx >= len(class_names):
            raise ValueError(
                f"Label {idx} in y is outside encoder's class index range "
                f"[0, {len(class_names) - 1}]"
            )
        dist[class_names[idx]] = int(count)
    return dist


def assert_matches_expected_distribution(
    y: np.ndarray,
    expected: Dict[str, int],
    tolerance_frac: float = 0.0,
    label: str = "y",
) -> Dict[str, int]:
    """Fail loudly if the observed class distribution disagrees with expected.

    Parameters
    ----------
    y : ndarray of int class labels
    expected : dict mapping class_name -> expected count. Must include every
        class the encoder knows about.
    tolerance_frac : maximum fractional deviation permitted per class. 0 means
        exact match required.
    label : identifier used in the assertion message.
    """
    class_names = load_class_names()
    missing = set(class_names) - set(expected.keys())
    if missing:
        raise AssertionError(
            f"expected distribution missing classes {sorted(missing)}; "
            f"encoder knows {class_names}"
        )
    observed = class_distribution(y)
    for name, exp in expected.items():
        obs = observed.get(name, 0)
        if tolerance_frac <= 0:
            if obs != exp:
                raise AssertionError(
                    f"[{label}] class '{name}' count mismatch: expected {exp}, "
                    f"observed {obs}. Full observed = {observed}"
                )
        else:
            if exp == 0:
                if obs != 0:
                    raise AssertionError(
                        f"[{label}] class '{name}' expected 0, got {obs}"
                    )
            else:
                dev = abs(obs - exp) / exp
                if dev > tolerance_frac:
                    raise AssertionError(
                        f"[{label}] class '{name}' deviates by {dev:.4f} "
                        f"(> {tolerance_frac}): expected {exp}, observed {obs}"
                    )
    return observed
