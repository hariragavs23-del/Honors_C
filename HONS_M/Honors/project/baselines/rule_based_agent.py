import json
import os
import pickle
import random

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

CLASS_NAMES = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
EPSILON_ACTIONS = [0.1, 0.5, 1.0, 2.0, 5.0]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_dp_noise(params, epsilon, delta=1e-5, clip_norm=1.0, sensitivity=1.0):
    if epsilon >= 999:
        return params
    sigma = sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / epsilon
    norm = np.linalg.norm(params)
    if norm > clip_norm:
        params = params * (clip_norm / norm)
    return params + np.random.normal(0, sigma, params.shape)


def select_epsilon_rule_a(state):
    accuracy = state[0]
    if accuracy < 0.85:
        return 5.0
    if accuracy < 0.90:
        return 2.0
    return 1.0


def select_epsilon_rule_b(state):
    threat_intensity = state[2]
    if threat_intensity > 0.4:
        return 5.0
    if threat_intensity > 0.2:
        return 2.0
    return 0.5


def select_epsilon_rule_c(state):
    return 5.0


RULE_FUNCTIONS = {
    'RuleA_accuracy': select_epsilon_rule_a,
    'RuleB_threat': select_epsilon_rule_b,
    'RuleC_always5': select_epsilon_rule_c,
}


def run_rule_based(
    X_train,
    y_train,
    X_test,
    y_test,
    rule_fn,
    rule_name,
    n_clients=10,
    n_rounds=20,
    n_episodes=200,
    seed=42,
    class_names=None,
    verbose=False,
    log_interval=1,
):
    if class_names is None:
        class_names = CLASS_NAMES
    set_seed(seed)

    indices = np.arange(len(X_train))
    np.random.shuffle(indices)
    client_splits = np.array_split(indices, n_clients)

    all_episode_rewards = []
    best_macro_f1 = 0.0
    convergence_ep = -1

    for episode in range(n_episodes):
        ep_rewards = []
        last_acc = 0.0
        last_mf1 = 0.0
        last_epsilon = None
        for round_num in range(n_rounds):
            current_acc = best_macro_f1 if best_macro_f1 > 0 else 0.5
            privacy_remaining = 1.0 - (episode / n_episodes)
            threat_intensity = 0.3
            data_skew = 0.5
            progress = episode / n_episodes
            state = [
                current_acc,
                privacy_remaining,
                threat_intensity,
                data_skew,
                progress,
            ]

            epsilon = rule_fn(state)
            last_epsilon = epsilon

            client_preds = []
            for cid in range(n_clients):
                idx = client_splits[cid]
                Xc, yc = X_train[idx], y_train[idx]
                if len(np.unique(yc)) < 2:
                    continue
                model = RandomForestClassifier(
                    n_estimators=20,
                    random_state=seed + cid,
                )
                model.fit(Xc, yc)
                # Get probability predictions and apply DP noise based on epsilon
                try:
                    proba = model.predict_proba(X_test)
                    if epsilon is not None:
                        noise_scale = min(1.0 / (epsilon + 1e-8), 0.5)
                        noise = np.random.normal(0.0, noise_scale, proba.shape)
                        noisy = proba + noise
                        noisy = np.clip(noisy, 0.0, 1.0)
                        row_sums = noisy.sum(axis=1, keepdims=True) + 1e-12
                        proba = noisy / row_sums
                    preds = np.argmax(proba, axis=1)
                except Exception:
                    preds = model.predict(X_test)

                client_preds.append(preds)

            if client_preds:
                stacked = np.stack(client_preds, axis=0)
                preds = np.apply_along_axis(
                    lambda x: np.bincount(x, minlength=len(class_names)).argmax(),
                    axis=0,
                    arr=stacked,
                )
            else:
                preds = np.zeros(len(y_test), dtype=int)

            acc = accuracy_score(y_test, preds)
            mf1 = f1_score(y_test, preds, average='macro', zero_division=0)
            last_acc = acc
            last_mf1 = mf1
            reward = (acc - 0.5) * 10.0 - 0.3 * (epsilon / 5.0) + 0.5 * float(
                mf1 > 0.80
            )
            ep_rewards.append(reward)

            if mf1 > best_macro_f1:
                best_macro_f1 = mf1
                if convergence_ep == -1 and episode > 0:
                    convergence_ep = episode

        mean_reward = float(np.mean(ep_rewards)) if ep_rewards else 0.0
        all_episode_rewards.append(mean_reward)

        if verbose and (episode % log_interval == 0 or episode == n_episodes - 1):
            print(
                f"    Episode {episode + 1}/{n_episodes} | "
                f"mean_reward={mean_reward:.4f} | "
                f"last_acc={last_acc:.4f} | last_macro_f1={last_mf1:.4f} | "
                f"epsilon={last_epsilon}"
            )

    final_client_preds = []
    # Use the last observed epsilon (from training) if available for final evaluation
    final_epsilon = last_epsilon if 'last_epsilon' in locals() else None

    for cid in range(n_clients):
        idx = client_splits[cid]
        Xc, yc = X_train[idx], y_train[idx]
        if len(np.unique(yc)) < 2:
            continue
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=seed + cid,
        )
        model.fit(Xc, yc)
        try:
            proba = model.predict_proba(X_test)
            if final_epsilon is not None:
                noise_scale = min(1.0 / (final_epsilon + 1e-8), 0.5)
                noise = np.random.normal(0.0, noise_scale, proba.shape)
                noisy = proba + noise
                noisy = np.clip(noisy, 0.0, 1.0)
                row_sums = noisy.sum(axis=1, keepdims=True) + 1e-12
                proba = noisy / row_sums
            preds = np.argmax(proba, axis=1)
        except Exception:
            preds = model.predict(X_test)

        final_client_preds.append(preds)

    if final_client_preds:
        stacked = np.stack(final_client_preds, axis=0)
        final_preds = np.apply_along_axis(
            lambda x: np.bincount(x, minlength=len(class_names)).argmax(),
            axis=0,
            arr=stacked,
        )
    else:
        final_preds = np.zeros(len(y_test), dtype=int)

    report = classification_report(
        y_test,
        final_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        'rule': rule_name,
        'seed': seed,
        'accuracy': accuracy_score(y_test, final_preds),
        'macro_f1': f1_score(y_test, final_preds, average='macro', zero_division=0),
        'weighted_f1': f1_score(
            y_test, final_preds, average='weighted', zero_division=0
        ),
        'avg_reward': float(np.mean(all_episode_rewards)),
        'convergence_episode': convergence_ep,
        'per_class_f1': {
            c: report[c]['f1-score'] for c in class_names if c in report
        },
    }
