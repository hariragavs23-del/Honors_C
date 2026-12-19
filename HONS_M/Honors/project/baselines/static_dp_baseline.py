import json
import os
import pickle
import random
from typing import Dict, List

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_gaussian_dp_noise(
    params: np.ndarray,
    epsilon: float,
    delta: float = 1e-5,
    clip_norm: float = 1.0,
    sensitivity: float = 1.0,
) -> np.ndarray:
    if np.isinf(epsilon):
        return params
    if epsilon <= 0:
        return params
    sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
    norm = np.linalg.norm(params)
    if norm > clip_norm:
        params = params * (clip_norm / norm)
    noise = np.random.normal(0, sigma, params.shape)
    return params + noise


def _majority_vote(stacked_predictions: np.ndarray) -> np.ndarray:
    return np.apply_along_axis(
        lambda column: np.bincount(column).argmax(),
        axis=0,
        arr=stacked_predictions,
    )


def _perturb_predictions(
    predictions: np.ndarray,
    epsilon: float,
    num_classes: int,
    delta: float,
) -> np.ndarray:
    if np.isinf(epsilon) or epsilon <= 0:
        return predictions

    sigma = np.sqrt(2 * np.log(1.25 / delta)) / epsilon
    flip_probability = min(0.49, sigma / (sigma + 3.0))
    if flip_probability <= 0:
        return predictions

    perturbed = predictions.copy()
    flips = np.random.rand(len(predictions)) < flip_probability
    if np.any(flips):
        random_labels = np.random.randint(0, num_classes, size=int(np.sum(flips)))
        perturbed[flips] = random_labels
    return perturbed


def _load_edge_class_names() -> List[str]:
    encoder_path = os.path.join("results", "models", "label_encoder.pkl")
    if os.path.exists(encoder_path):
        with open(encoder_path, "rb") as file:
            encoder = pickle.load(file)
        return list(encoder.classes_)
    return ["Normal", "DDoS", "MITM", "Malware", "Reconnaissance"]


def run_static_dp_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    fixed_epsilon: float,
    n_clients: int = 10,
    n_rounds: int = 20,
    seed: int = 42,
    delta: float = 1e-5,
) -> Dict:
    set_seed(seed)

    indices = np.arange(len(X_train))
    np.random.shuffle(indices)
    client_indices = np.array_split(indices, n_clients)

    class_names = _load_edge_class_names()
    labels = list(range(len(class_names)))

    total_epsilon_used = 0.0 if np.isinf(fixed_epsilon) else float(fixed_epsilon)
    round_accuracies: List[float] = []
    round_f1s: List[float] = []
    round_weighted_f1s: List[float] = []
    round_rewards: List[float] = []

    final_preds = np.zeros(len(y_test), dtype=int)

    for round_num in range(n_rounds):
        client_predictions: List[np.ndarray] = []

        for client_id in range(n_clients):
            idx = client_indices[client_id]
            if len(idx) == 0:
                continue

            X_client = X_train[idx]
            y_client = y_train[idx]

            if len(np.unique(y_client)) < 2:
                continue

            local_model = RandomForestClassifier(
                n_estimators=20,
                random_state=seed + client_id + round_num,
                n_jobs=1,
            )
            local_model.fit(X_client, y_client)

            leaf_values = []
            for tree in local_model.estimators_:
                leaf_values.extend(tree.tree_.value.flatten().tolist())
            params = np.array(leaf_values[:500], dtype=np.float32)
            _ = add_gaussian_dp_noise(params, fixed_epsilon, delta)

            predictions = local_model.predict(X_test)
            predictions = _perturb_predictions(
                predictions=predictions,
                epsilon=fixed_epsilon,
                num_classes=len(class_names),
                delta=delta,
            )
            client_predictions.append(predictions)

        if client_predictions:
            stacked = np.stack(client_predictions, axis=0)
            ensemble_preds = _majority_vote(stacked)
        else:
            ensemble_preds = np.zeros(len(y_test), dtype=int)

        final_preds = ensemble_preds
        accuracy = accuracy_score(y_test, ensemble_preds)
        macro_f1 = f1_score(
            y_test,
            ensemble_preds,
            average="macro",
            zero_division=0,
            labels=labels,
        )
        weighted_f1 = f1_score(
            y_test,
            ensemble_preds,
            average="weighted",
            zero_division=0,
            labels=labels,
        )
        reward = 100.0 * macro_f1 + 50.0 * accuracy - fixed_epsilon

        round_accuracies.append(float(accuracy))
        round_f1s.append(float(macro_f1))
        round_weighted_f1s.append(float(weighted_f1))
        round_rewards.append(float(reward))
    report = classification_report(
        y_test,
        final_preds,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    per_class_f1 = {
        class_name: float(report[class_name]["f1-score"])
        for class_name in class_names
        if class_name in report
    }

    return {
        "fixed_epsilon": float(fixed_epsilon),
        "seed": int(seed),
        "final_accuracy": float(round_accuracies[-1]),
        "final_macro_f1": float(round_f1s[-1]),
        "final_weighted_f1": float(round_weighted_f1s[-1]),
        "avg_round_reward": float(np.mean(round_rewards)),
        "total_epsilon_used": float(total_epsilon_used),
        "n_rounds": int(n_rounds),
        "round_accuracies": round_accuracies,
        "round_f1s": round_f1s,
        "round_rewards": round_rewards,
        "per_class_f1": per_class_f1,
    }
