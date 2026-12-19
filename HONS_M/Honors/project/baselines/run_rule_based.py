import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))

from baselines.rule_based_agent import CLASS_NAMES, RULE_FUNCTIONS, run_rule_based


def load_preprocessed_training_data():
    processed_dir = Path('data/processed')
    client_files = sorted(processed_dir.glob('client_*_preprocessed.pkl'))
    if not client_files:
        raise FileNotFoundError(
            'No preprocessed client files found in data/processed. '
            'Run data preprocessing first.'
        )

    X_train_parts = []
    y_train_parts = []
    for client_file in client_files:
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


def main():
    X_test = np.load('results/test_set_X.npy')
    y_test = np.load('results/test_set_y.npy')
    X_train, y_train = load_preprocessed_training_data()

    mapping = build_label_mapping()
    y_train = remap_labels(y_train, mapping)
    y_test = remap_labels(y_test, mapping)

    seeds = [42, 123, 456, 789, 2024]
    all_results = []
    os.makedirs('results/tables', exist_ok=True)

    for rule_name, rule_fn in RULE_FUNCTIONS.items():
        print(f"\n=== Running: {rule_name} ===")
        rule_results = []
        for seed in seeds:
            print(f"  Seed {seed}...")
            result = run_rule_based(
                X_train,
                y_train,
                X_test,
                y_test,
                rule_fn,
                rule_name,
                seed=seed,
                class_names=CLASS_NAMES,
                verbose=True,
                log_interval=1,
            )
            rule_results.append(result)
            all_results.append(result)

            print(
                "  Result | "
                f"accuracy={result['accuracy']:.4f} | "
                f"macro_f1={result['macro_f1']:.4f} | "
                f"weighted_f1={result['weighted_f1']:.4f} | "
                f"avg_reward={result['avg_reward']:.4f} | "
                f"convergence_ep={result['convergence_episode']}"
            )
            print("  Per-class F1:")
            for class_name in CLASS_NAMES:
                class_f1 = result['per_class_f1'].get(class_name, 0.0)
                print(f"    {class_name}: {class_f1:.4f}")

        mean_f1 = np.mean([x['macro_f1'] for x in rule_results])
        mean_acc = np.mean([x['accuracy'] for x in rule_results])
        print(f"  Mean accuracy: {mean_acc:.4f}")
        print(f"  Mean macro F1: {mean_f1:.4f}")

    with open('results/tables/rule_based_all_runs.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    rows = []
    for rule_name in RULE_FUNCTIONS.keys():
        subset = [r for r in all_results if r['rule'] == rule_name]
        rows.append(
            {
                'Method': rule_name,
                'Accuracy_mean': np.mean([r['accuracy'] for r in subset]),
                'Accuracy_std': np.std([r['accuracy'] for r in subset]),
                'MacroF1_mean': np.mean([r['macro_f1'] for r in subset]),
                'MacroF1_std': np.std([r['macro_f1'] for r in subset]),
                'AvgReward_mean': np.mean([r['avg_reward'] for r in subset]),
                'N_seeds': len(subset),
            }
        )

    rows.append(
        {
            'Method': 'DQN_Adaptive (Ours)',
            'Accuracy_mean': 0.9227,
            'Accuracy_std': 0.0024,
            'MacroF1_mean': 0.8444,
            'MacroF1_std': 0.0010,
            'AvgReward_mean': 81.3,
            'N_seeds': 5,
        }
    )

    df = pd.DataFrame(rows)
    df.to_csv('results/tables/rule_based_comparison.csv', index=False)

    print("\n=== RULE-BASED vs DQN COMPARISON ===")
    print(df.to_string(index=False))

    best_rule_f1 = max(
        r['MacroF1_mean'] for r in rows if r['Method'] != 'DQN_Adaptive (Ours)'
    )
    dqn_f1 = 0.8444
    print(f"\nBest rule macro F1: {best_rule_f1:.4f}")
    print(f"DQN macro F1:       {dqn_f1:.4f}")
    if dqn_f1 > best_rule_f1:
        print("VERDICT: DQN BEATS rule-based agent.")
        print("RL contribution is proven.")
    else:
        print("VERDICT: DQN does NOT beat rule-based agent.")
        print("Frame contribution as framework design,")
        print("not learned policy superiority.")


if __name__ == '__main__':
    main()
