import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from reinforcement.dpsgd_rl_env import DPSGDRLEnv, EPSILON_ACTIONS

CLASS_NAMES = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']


def load_preprocessed_training_data():
    processed_dir = 'data/processed'
    client_files = [
        os.path.join(processed_dir, f)
        for f in os.listdir(processed_dir)
        if f.endswith('_preprocessed.pkl')
    ]
    if not client_files:
        raise FileNotFoundError(
            'No preprocessed client files found in data/processed. '
            'Run data preprocessing first.'
        )

    X_train_parts = []
    y_train_parts = []
    for client_file in sorted(client_files):
        with open(client_file, 'rb') as f:
            client_data = pickle.load(f)
        X_train_part, y_train_part = client_data['train']
        X_train_parts.append(X_train_part)
        y_train_parts.append(y_train_part)

    X_train = np.vstack(X_train_parts)
    y_train = np.concatenate(y_train_parts)
    return X_train, y_train


def build_label_mapping():
    with open('results/models/label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    encoder_classes = list(label_encoder.classes_)
    canonical_index = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    mapping = {
        old_idx: canonical_index[name]
        for old_idx, name in enumerate(encoder_classes)
        if name in canonical_index
    }
    return mapping


def remap_labels(y, mapping):
    vectorized = np.vectorize(lambda v: mapping.get(v, v))
    return vectorized(y).astype(int)


def partition_noniid(X, y, n_clients=10, seed=42):
    np.random.seed(seed)
    n_classes = len(np.unique(y))
    client_data = []
    for client_id in range(n_clients):
        primary = client_id % n_classes
        mask_primary = y == primary
        mask_other = ~mask_primary

        n_primary = min(int(mask_primary.sum() * 0.6), int(len(y) * 0.15))
        n_other = min(int(mask_other.sum() * 0.4 / (n_classes - 1)), int(len(y) * 0.08))

        idx_p = np.where(mask_primary)[0]
        idx_o = np.where(mask_other)[0]
        np.random.shuffle(idx_p)
        np.random.shuffle(idx_o)
        idx = np.concatenate([idx_p[:n_primary], idx_o[:n_other]])
        if len(idx) > 0:
            client_data.append((X[idx], y[idx]))
    return client_data


def rule_select_epsilon(state, rule='accuracy'):
    macro_f1, privacy_frac, ddos_f1, improvement, progress = state
    if rule == 'accuracy':
        if macro_f1 < 0.70:
            return 4
        if macro_f1 < 0.80:
            return 3
        if macro_f1 < 0.85:
            return 2
        return 1
    if rule == 'always_high':
        return 3
    if rule == 'ddos_focused':
        if ddos_f1 < 0.60:
            return 4
        if ddos_f1 < 0.75:
            return 3
        return 2
    return 3


def run_rule(rule_name, client_splits, X_test, y_test, seeds, n_episodes=80, n_rounds=15, input_dim=42):
    results = []
    for seed in seeds:
        np.random.seed(seed)
        env = DPSGDRLEnv(client_splits, X_test, y_test, n_rounds=n_rounds, input_dim=input_dim)
        state, _ = env.reset(seed=seed)
        done = False
        final_info = {}
        while not done:
            action = rule_select_epsilon(state, rule_name)
            state, _, done, _, info = env.step(action)
            final_info = info
        results.append(
            {
                'rule': rule_name,
                'seed': seed,
                'macro_f1': final_info.get('macro_f1', 0),
                'ddos_f1': final_info.get('ddos_f1', 0),
                'accuracy': final_info.get('accuracy', 0),
                'epsilon_total': final_info.get('epsilon_total', 0),
            }
        )
    return results


def main():
    X_train, y_train = load_preprocessed_training_data()
    mapping = build_label_mapping()
    y_train = remap_labels(y_train, mapping)

    X_test = np.load('results/test_set_X.npy')
    y_test = np.load('results/test_set_y.npy')
    y_test = remap_labels(y_test, mapping)

    input_dim = X_train.shape[1]
    client_splits = partition_noniid(X_train, y_train, 10, 42)

    seeds = [42, 123, 456, 789, 2024]
    rules = ['accuracy', 'always_high', 'ddos_focused']
    all_results = []
    os.makedirs('results/dpsgd', exist_ok=True)

    for rule in rules:
        print(f"Running rule: {rule}")
        results = run_rule(rule, client_splits, X_test, y_test, seeds, input_dim=input_dim)
        all_results.extend(results)
        mean_f1 = np.mean([x['macro_f1'] for x in results])
        print(f"  Mean macro F1: {mean_f1:.4f}")

    with open('results/dpsgd/rule_dpsgd_results.json', 'w') as f:
        json.dump(all_results, f, indent=2)
    print('Rule-based results saved.')


if __name__ == '__main__':
    main()
