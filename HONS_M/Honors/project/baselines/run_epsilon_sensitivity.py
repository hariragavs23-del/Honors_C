import os
import pickle
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from baselines.static_dp_baseline import run_static_dp_baseline


def _load_fixed_sets() -> Dict[str, np.ndarray]:
    x_test_path = os.path.join('results', 'test_set_X.npy')
    y_test_path = os.path.join('results', 'test_set_y.npy')
    if not (os.path.exists(x_test_path) and os.path.exists(y_test_path)):
        raise FileNotFoundError('Missing fixed test set arrays in results/.')

    X_test = np.load(x_test_path)
    y_test = np.load(y_test_path)

    all_X_train = []
    all_y_train = []
    for client_id in range(10):
        client_file = os.path.join('data', 'processed', f'client_{client_id}_preprocessed.pkl')
        if not os.path.exists(client_file):
            continue
        with open(client_file, 'rb') as file:
            client_data = pickle.load(file)
        X_train_client, y_train_client = client_data['train']
        all_X_train.append(np.asarray(X_train_client))
        all_y_train.append(np.asarray(y_train_client))

    if not all_X_train:
        raise FileNotFoundError('No processed client training data found in data/processed/.')

    return {
        'X_train': np.vstack(all_X_train),
        'y_train': np.concatenate(all_y_train),
        'X_test': X_test,
        'y_test': y_test,
    }


def main() -> None:
    data_bundle = _load_fixed_sets()
    X_train = data_bundle['X_train']
    y_train = data_bundle['y_train']
    X_test = data_bundle['X_test']
    y_test = data_bundle['y_test']

    epsilons = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    seeds = [42, 123, 456]

    rows: List[Dict] = []
    for epsilon in epsilons:
        run_results = []
        for seed in seeds:
            result = run_static_dp_baseline(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                fixed_epsilon=float(epsilon),
                n_clients=10,
                n_rounds=20,
                seed=seed,
            )
            run_results.append(result)

        rows.append(
            {
                'epsilon': float(epsilon),
                'mean_accuracy': float(np.mean([r['final_accuracy'] for r in run_results])),
                'std_accuracy': float(np.std([r['final_accuracy'] for r in run_results])),
                'mean_macro_f1': float(np.mean([r['final_macro_f1'] for r in run_results])),
                'std_macro_f1': float(np.std([r['final_macro_f1'] for r in run_results])),
            }
        )

    df = pd.DataFrame(
        rows,
        columns=['epsilon', 'mean_accuracy', 'std_accuracy', 'mean_macro_f1', 'std_macro_f1'],
    )
    out_path = os.path.join('results', 'tables', 'epsilon_sensitivity.csv')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(df.to_string(index=False))
    print(f"Saved epsilon sensitivity results to {out_path}")


if __name__ == '__main__':
    main()
