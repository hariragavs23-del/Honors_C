import copy
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, TensorDataset

# NOTE: the previous module-level CLASS_NAMES constant (['Normal','DDoS','MITM',
# 'Malware','Reconnaissance']) was WRONG relative to the fitted LabelEncoder
# (alphabetical: ['DDoS','MITM','Malware','Normal','Reconnaissance']). It has
# been removed. `evaluate_model` now resolves class names via
# `data.class_utils.load_class_names` (encoder is single source of truth) unless
# the caller supplies them explicitly.
N_CLASSES = 5


class IIoTClassifier(nn.Module):
    """
    Small MLP for IIoT intrusion detection.
    Input: 42 features
    Hidden: 256 -> 128 -> 64
    Output: 5 classes
    """

    def __init__(self, input_dim=42, n_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def epsilon_to_sigma(epsilon, delta=1e-5, clip_norm=1.0):
    """
    Convert epsilon to Gaussian noise sigma.

    epsilon=0.1  -> sigma=46.0
    epsilon=0.5  -> sigma=9.2
    epsilon=1.0  -> sigma=4.6
    epsilon=2.0  -> sigma=2.3
    epsilon=5.0  -> sigma=0.92
    epsilon=10.0 -> sigma=0.46
    """
    if epsilon >= 100:
        return 0.001
    sigma = clip_norm * np.sqrt(2.0 * np.log(1.25 / delta)) / epsilon
    return float(sigma)


def train_client_dpsgd(
    X_local,
    y_local,
    global_weights,
    epsilon,
    n_epochs=5,
    batch_size=128,
    lr=0.001,
    clip_norm=1.0,
    delta=1e-5,
    input_dim=42,
    seed=42,
):
    """
    Train one client for one federated round using DP-SGD.
    Returns updated model weights (state_dict).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    if len(X_local) < batch_size:
        return global_weights, 0.0

    if len(np.unique(y_local)) < 2:
        return global_weights, 0.0

    model = IIoTClassifier(input_dim, N_CLASSES)
    if global_weights is not None:
        model.load_state_dict(copy.deepcopy(global_weights))
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    sigma = epsilon_to_sigma(epsilon, delta, clip_norm)

    X_t = torch.FloatTensor(X_local)
    y_t = torch.LongTensor(y_local)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    total_loss = 0.0
    steps = 0

    for _ in range(n_epochs):
        for X_b, y_b in loader:
            optimizer.zero_grad()
            out = model(X_b)
            loss = criterion(out, y_b)
            loss.backward()

            total_norm = 0.0
            for param in model.parameters():
                if param.grad is not None:
                    total_norm += param.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5

            clip_coef = min(1.0, clip_norm / (total_norm + 1e-6))
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)

            if sigma > 0:
                for param in model.parameters():
                    if param.grad is not None:
                        noise = torch.normal(mean=0.0, std=sigma, size=param.grad.shape)
                        param.grad.data.add_(noise)

            optimizer.step()
            total_loss += loss.item()
            steps += 1

    avg_loss = total_loss / max(steps, 1)
    return model.state_dict(), avg_loss


def fedavg_aggregate(client_weights_list, input_dim=42):
    """
    Real FedAvg: average neural network weights from all clients.
    """
    if not client_weights_list:
        model = IIoTClassifier(input_dim, N_CLASSES)
        return model.state_dict()

    avg_weights = copy.deepcopy(client_weights_list[0])
    n_clients = len(client_weights_list)

    for key in avg_weights.keys():
        for idx in range(1, n_clients):
            avg_weights[key] = avg_weights[key].float() + client_weights_list[idx][key].float()
        avg_weights[key] = avg_weights[key].float() / n_clients

    return avg_weights


def evaluate_model(
    global_weights,
    X_test,
    y_test,
    input_dim: int = 42,
    class_names: Optional[Sequence[str]] = None,
):
    """Evaluate global model on the fixed test set.

    `class_names` MUST index-align with `y_test`. If None, uses the encoder-
    derived mapping via `data.class_utils.load_class_names`.
    """
    if class_names is None:
        from data.class_utils import load_class_names as _load
        class_names = _load()
    class_names = list(class_names)
    labels = list(range(len(class_names)))

    model = IIoTClassifier(input_dim, N_CLASSES)
    model.load_state_dict(global_weights)
    model.eval()

    X_t = torch.FloatTensor(X_test)
    with torch.no_grad():
        logits = model(X_t)
        preds = logits.argmax(dim=1).numpy()

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_test, preds, average='weighted', zero_division=0)
    report = classification_report(
        y_test,
        preds,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {c: report[c]['f1-score'] for c in class_names if c in report}

    return acc, macro_f1, weighted_f1, per_class


def run_one_federated_round(
    global_weights,
    client_splits,
    epsilon,
    input_dim=42,
    n_epochs=5,
    batch_size=128,
    clip_norm=1.0,
    delta=1e-5,
    round_seed=42,
):
    """
    Run one complete federated round:
    1. Each client trains locally with DP-SGD at given epsilon
    2. Server aggregates via real FedAvg
    """
    client_weights = []
    for cid, (X_c, y_c) in enumerate(client_splits):
        weights, _ = train_client_dpsgd(
            X_c,
            y_c,
            global_weights=global_weights,
            epsilon=epsilon,
            n_epochs=n_epochs,
            batch_size=batch_size,
            clip_norm=clip_norm,
            delta=delta,
            input_dim=input_dim,
            seed=round_seed + cid * 100,
        )
        client_weights.append(weights)

    new_global = fedavg_aggregate(client_weights, input_dim)
    return new_global
