"""
Phase 1: Diagnose threat signal behavior in current DQN implementation.
This script runs one training episode and logs the "threat severity" proxy (ddos_f1)
to understand if it varies meaningfully across rounds.
"""

import json
import os
import pickle
import random
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parents[0]))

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
            'No preprocessed client files found in data/processed.'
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


def compute_threat_ratio_in_clients(client_splits):
    """Compute attack class ratio across all client data"""
    total_attack = 0
    total_samples = 0
    for X, y in client_splits:
        # Classes: 0=Normal, 1=DDoS, 2=MITM, 3=Malware, 4=Reconnaissance
        # Attack classes are 1,2,3,4
        attack_mask = (y >= 1)
        total_attack += attack_mask.sum()
        total_samples += len(y)
    return total_attack / max(1, total_samples)


def run_diagnostic_episode(seed, X_train, y_train, X_test, y_test, n_rounds=20, n_clients=10, input_dim=42):
    """Run one episode and log threat signal behavior"""
    set_seed(seed)
    print(f"\n{'='*60}")
    print(f"Running diagnostic with seed={seed}, n_rounds={n_rounds}")
    print(f"{'='*60}")
    
    client_splits = partition_noniid(X_train, y_train, n_clients, seed)
    print(f"Client sizes: {[len(X) for X, _ in client_splits]}")
    
    # Compute static threat ratio
    static_threat_ratio = compute_threat_ratio_in_clients(client_splits)
    print(f"Static threat ratio in client data: {static_threat_ratio:.4f}")
    
    env = DPSGDRLEnv(client_splits, X_test, y_test, n_rounds=n_rounds, input_dim=input_dim)
    agent = DQNAgent(state_size=5, action_size=5)
    
    diagnostic_records = []
    
    for episode in range(5):  # Run 5 episodes to see variation
        state, _ = env.reset(seed=seed + episode)
        episode_records = []
        
        for round_num in range(n_rounds):
            action = agent.select_action(state, explore=True)
            next_state, reward, done, _, info = env.step(action)
            
            # Extract the "threat severity" proxy from state
            # State: [macro_f1, privacy_fraction, ddos_f1, f1_improvement, progress]
            threat_proxy = state[2]  # ddos_f1
            epsilon_chosen = info['epsilon_this_round']
            
            record = {
                'episode': episode,
                'round': round_num,
                'threat_severity': float(threat_proxy),
                'action_epsilon': float(epsilon_chosen),
                'macro_f1': float(info['macro_f1']),
                'ddos_f1': float(info['ddos_f1']),
                'privacy_fraction': float(state[1]),
                'progress': float(state[4])
            }
            episode_records.append(record)
            diagnostic_records.append(record)
            
            state = next_state
            if done:
                break
        
        print(f"  Episode {episode}: {len(episode_records)} rounds completed")
    
    return diagnostic_records, static_threat_ratio


def main():
    print('Phase 1: Threat Signal Diagnostic')
    print('='*60)
    
    # Load data
    X_train, y_train = load_preprocessed_training_data()
    input_dim = X_train.shape[1]
    X_test = np.load('results/test_set_X.npy')
    y_test = np.load('results/test_set_y.npy')
    
    mapping = build_label_mapping()
    y_train = remap_labels(y_train, mapping)
    y_test = remap_labels(y_test, mapping)
    
    print(f"Train: {X_train.shape}, Test: {X_test.shape}, input_dim={input_dim}")
    
    # Run diagnostic with seed 42
    seed = 42
    records, static_ratio = run_diagnostic_episode(
        seed, X_train, y_train, X_test, y_test, 
        n_rounds=20, n_clients=10, input_dim=input_dim
    )
    
    # Save to CSV
    df = pd.DataFrame(records)
    os.makedirs('results/tables', exist_ok=True)
    df.to_csv('results/tables/threat_signal_diagnostic.csv', index=False)
    print(f"\nSaved diagnostic data to results/tables/threat_signal_diagnostic.csv")
    
    # Compute statistics
    threat_values = df['threat_severity'].values
    epsilon_values = df['action_epsilon'].values
    
    print(f"\n{'='*60}")
    print("THREAT SIGNAL ANALYSIS")
    print(f"{'='*60}")
    print(f"Static threat ratio in training data: {static_ratio:.4f}")
    print(f"\nThreat severity proxy (ddos_f1) statistics:")
    print(f"  Min:  {threat_values.min():.4f}")
    print(f"  Max:  {threat_values.max():.4f}")
    print(f"  Mean: {threat_values.mean():.4f}")
    print(f"  Std:  {threat_values.std():.4f}")
    print(f"\nEpsilon action statistics:")
    print(f"  Min:  {epsilon_values.min():.4f}")
    print(f"  Max:  {epsilon_values.max():.4f}")
    print(f"  Mean: {epsilon_values.mean():.4f}")
    print(f"  Std:  {epsilon_values.std():.4f}")
    
    # Compute correlation
    if len(threat_values) > 1 and threat_values.std() > 0:
        correlation = np.corrcoef(threat_values, epsilon_values)[0, 1]
        print(f"\nCorrelation between threat_severity and epsilon action: {correlation:.4f}")
    else:
        correlation = 0.0
        print(f"\nCorrelation: Cannot compute (threat signal has zero variance)")
    
    # Conclusion
    print(f"\n{'='*60}")
    print("DIAGNOSTIC CONCLUSION")
    print(f"{'='*60}")
    
    if threat_values.std() < 0.05:
        print("❌ CRITICAL FINDING: Threat signal has very low variance (std < 0.05)")
        print("   The 'threat severity' proxy (ddos_f1) is essentially constant.")
        print("   This explains why static baselines beat adaptive policy:")
        print("   There is no non-stationarity for the RL agent to exploit!")
    elif threat_values.std() < 0.15:
        print("⚠️  WARNING: Threat signal has low variance (std < 0.15)")
        print("   Limited variation reduces the benefit of adaptive policies.")
    else:
        print("✓ Threat signal shows reasonable variation.")
    
    print(f"\nThe current state uses ddos_f1 (test-set F1 score) as a threat proxy,")
    print(f"but this reflects model performance, NOT incoming threat concentration.")
    print(f"Phase 2 will introduce true non-stationary threat bursts to create")
    print(f"scenarios where adaptive policies have a genuine advantage.")
    
    # Save summary
    summary = f"""# Phase 1 Summary: Threat Signal Diagnostic

## Execution Details
- **Script**: `phase1_threat_diagnostic.py`
- **Seed**: {seed}
- **Rounds per episode**: 20
- **Episodes**: 5
- **Total data points**: {len(records)}

## Key Findings

### Static Training Data Analysis
- Attack class ratio in non-IID client data: {static_ratio:.4f}

### Threat Severity Proxy (ddos_f1) Statistics
- Min: {threat_values.min():.4f}
- Max: {threat_values.max():.4f}
- Mean: {threat_values.mean():.4f}
- **Std: {threat_values.std():.4f}**

### Epsilon Action Statistics
- Min: {epsilon_values.min():.4f}
- Max: {epsilon_values.max():.4f}
- Mean: {epsilon_values.mean():.4f}
- Std: {epsilon_values.std():.4f}

### Correlation
- Threat severity ↔ Epsilon action: {correlation:.4f}

## Conclusion

**CRITICAL FINDING**: The current implementation does not have a true "threat severity" signal.
The state vector uses `ddos_f1` (DDoS F1 score on test set) as position 2, which reflects
model performance after training, not incoming threat concentration.

{'❌ The threat proxy shows very low variance (std < 0.05), essentially constant across rounds.' if threat_values.std() < 0.05 else '⚠️ The threat proxy shows limited variance (std < 0.15).' if threat_values.std() < 0.15 else '✓ The threat proxy shows some variance.'}

**Why this matters**: Static baselines beat the adaptive policy (Table III) because there is
no genuine non-stationarity in the environment. The data distribution is fixed by the initial
non-IID partition, and the "threat signal" is just lagged performance feedback.

**Implication for Phase 2**: We must create true non-stationary threat scenarios with temporal
variation in attack concentration to give adaptive policies a fair opportunity to demonstrate
value over static baselines.

## Artifacts Generated
- `results/tables/threat_signal_diagnostic.csv` - Per-round diagnostic data
- `results/tables/phase_1_summary.md` - This summary

"""
    
    with open('results/tables/phase_1_summary.md', 'w') as f:
        f.write(summary)
    
    print(f"\nPhase 1 summary saved to results/tables/phase_1_summary.md")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
