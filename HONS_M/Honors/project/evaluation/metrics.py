"""Classification metrics that always use the encoder-derived class mapping.

The previous version of this file hardcoded
    CLASS_NAMES = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
which disagreed with the fitted LabelEncoder (which is alphabetical:
    ['DDoS', 'MITM', 'Malware', 'Normal', 'Reconnaissance']).
Any consumer that passed `class_names=None` therefore mislabeled every per-class
F1. That constant has been removed. Callers must either pass `class_names`
explicitly or let this module fetch it from the encoder via
`data.class_utils.load_class_names`.
"""

from __future__ import annotations

import json
from typing import List, Optional, Sequence

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from data.class_utils import load_class_names


def _resolve_class_names(class_names: Optional[Sequence[str]]) -> List[str]:
    if class_names is None:
        return list(load_class_names())
    return [str(name) for name in class_names]


def compute_full_metrics(
    y_true,
    y_pred,
    run_id=None,
    save_path: Optional[str] = None,
    class_names: Optional[Sequence[str]] = None,
):
    """Compute accuracy, macro-F1, weighted-F1, and per-class report.

    `class_names` MUST match the label indexing in `y_true` / `y_pred`. If not
    supplied, the fitted LabelEncoder at `results/models/label_encoder.pkl` is
    used as the single source of truth (see `data/class_utils.py`).
    """
    target_names = _resolve_class_names(class_names)
    labels = list(range(len(target_names)))

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "run_id": run_id,
        "class_names": target_names,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class": report,
        "confusion_matrix": cm.tolist(),
    }

    if save_path:
        with open(save_path, "w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)

    print(
        classification_report(
            y_true, y_pred, labels=labels, target_names=target_names, zero_division=0
        )
    )
    return metrics
