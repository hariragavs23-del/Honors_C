import json
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from reinforcement.dpsgd_rl_env import DPSGDRLEnv
from reinforcement.agent import DQNAgent

CLASS_NAMES = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def run_dpsgd_dqn(
    seed,
    X_train,
    y_train,
    X_test,
    y_test,
    n_episodes=80,
    n_rounds=15,
    n_clients=10,
    input_dim=42,
):
    set_seed(seed)
    print(f"  Partitioning data for {n_clients} clients...")
    client_splits = partition_noniid(X_train, y_train, n_clients, seed)
    print(f"  Client sizes: {[len(X) for X, _ in client_splits]}")

    env = DPSGDRLEnv(client_splits, X_test, y_test, n_rounds=n_rounds, input_dim=input_dim)
    agent = DQNAgent(state_size=5, action_size=5)
    train_frequency = 1
    target_update_freq = 10

    episode_rewards = []
    episode_f1s = []
    best_macro_f1 = 0.0
    convergence_ep = -1
    final_info = {}
    epsilon_history = []

    for ep in range(n_episodes):
        state, _ = env.reset(seed=seed + ep)
        ep_reward = 0.0
        ep_epsilons = []
        done = False

        while not done:
            action = agent.select_action(state, explore=True)
            next_state, reward, done, _, info = env.step(action)
            agent.store_transition(state, action, reward, next_state, done)
            if env.round % train_frequency == 0:
                agent.train()
            state = next_state
            ep_reward += reward
            ep_epsilons.append(info.get('epsilon_this_round', 0))
            final_info = info

        mf1 = final_info.get('macro_f1', 0.0)
        ddos = final_info.get('ddos_f1', 0.0)

        if mf1 > best_macro_f1 + 0.002:
            best_macro_f1 = mf1
            if ep > 0:
                convergence_ep = ep

        agent.decay_epsilon()
        if (ep + 1) % target_update_freq == 0:
            agent.update_target_network()

        episode_rewards.append(ep_reward)
        episode_f1s.append(mf1)
        epsilon_history.append(ep_epsilons)

        if ep % 5 == 0:
            print(
                f"    Ep {ep:3d}/{n_episodes} | "
                f"reward={ep_reward:7.3f} | "
                f"macro_f1={mf1:.4f} | "
                f"ddos_f1={ddos:.4f} | "
                f"eps_used={final_info.get('epsilon_total', 0):.1f}"
            )

    return {
        'seed': seed,
        'accuracy': final_info.get('accuracy', 0),
        'macro_f1': final_info.get('macro_f1', 0),
        'weighted_f1': final_info.get('weighted_f1', 0),
        'per_class_f1': final_info.get('per_class_f1', {}),
        'ddos_f1': final_info.get('ddos_f1', 0),
        'privacy_used': final_info.get('epsilon_total', 0),
        'rdp_epsilon': final_info.get('rdp_epsilon', 0),
        'avg_reward': float(np.mean(episode_rewards)),
        'best_macro_f1': best_macro_f1,
        'convergence_episode': convergence_ep,
        'episode_f1s': episode_f1s,
        'epsilon_history': epsilon_history,
        'n_episodes': n_episodes,
        'n_rounds': n_rounds,
    }


def main():
    print('Loading data and scaler...')
    X_train, y_train = load_preprocessed_training_data()
    input_dim = X_train.shape[1]

    X_test = np.load('results/test_set_X.npy')
    y_test = np.load('results/test_set_y.npy')

    mapping = build_label_mapping()
    y_train = remap_labels(y_train, mapping)
    y_test = remap_labels(y_test, mapping)

    print(f"Train: {X_train.shape}, Test: {X_test.shape}, input_dim={input_dim}")

    seeds = [42, 123, 456, 789, 2024]
    n_episodes = 200
    n_rounds = 20
    n_clients = 10

    os.makedirs('results/tables', exist_ok=True)

    all_results = []
    for seed in seeds:
        print(f"\n{'=' * 50}")
        print(f"SEED {seed}")
        print(f"{'=' * 50}")
        result = run_dpsgd_dqn(
            seed,
            X_train,
            y_train,
            X_test,
            y_test,
            n_episodes=n_episodes,
            n_rounds=n_rounds,
            n_clients=n_clients,
            input_dim=input_dim,
        )
        all_results.append(result)
        print(f"\nSeed {seed} COMPLETE:")
        print(f"  macro_f1 = {result['macro_f1']:.4f}")
        print(f"  ddos_f1  = {result['ddos_f1']:.4f}")
        print(f"  rdp_eps  = {result['rdp_epsilon']:.2f}")

    with open('results/tables/fixed_rf_dp_results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    rows = [
        {
            'seed': r['seed'],
            'accuracy': r['accuracy'],
            'macro_f1': r['macro_f1'],
            'weighted_f1': r['weighted_f1'],
            'ddos_f1': r['ddos_f1'],
            'privacy_used': r['privacy_used'],
            'rdp_epsilon': r['rdp_epsilon'],
            'avg_reward': r['avg_reward'],
            'best_macro_f1': r['best_macro_f1'],
            'convergence_ep': r['convergence_episode'],
        }
        for r in all_results
    ]

    df = pd.DataFrame(rows)
    df.to_csv('results/tables/fixed_rf_dp_results.csv', index=False)

    print(f"\n{'=' * 50}")
    print('FINAL SUMMARY')
    print(f"{'=' * 50}")
    print(df.to_string(index=False))
    print(f"\nMean macro F1: {df.macro_f1.mean():.4f} +/- {df.macro_f1.std():.4f}")
    print(f"Mean DDoS F1:  {df.ddos_f1.mean():.4f}")
    print(f"Mean RDP eps:  {df.rdp_epsilon.mean():.2f}")
    print("\nOLD system (RF):  macro_f1=0.8444, ddos_f1=0.5212")
    print(
        f"NEW system (MLP): macro_f1={df.macro_f1.mean():.4f}, "
        f"ddos_f1={df.ddos_f1.mean():.4f}"
    )

    if df.macro_f1.mean() > 0.8444:
        print('\nIMPROVEMENT: New system beats old RF.')
    else:
        print('\nNo macro F1 improvement over RF.')
        print('Check DDoS F1 — may still be improvement.')


if __name__ == '__main__':
    main()
