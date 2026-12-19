import json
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
    x_test_path = os.path.join("results", "test_set_X.npy")
    y_test_path = os.path.join("results", "test_set_y.npy")
    if not (os.path.exists(x_test_path) and os.path.exists(y_test_path)):
        raise FileNotFoundError(
            "Missing fixed test set. Expected results/test_set_X.npy and results/test_set_y.npy"
        )

    X_test = np.load(x_test_path)
    y_test = np.load(y_test_path)

    all_X_train = []
    all_y_train = []
    for client_id in range(10):
        client_file = os.path.join("data", "processed", f"client_{client_id}_preprocessed.pkl")
        if not os.path.exists(client_file):
            continue
        with open(client_file, "rb") as file:
            client_data = pickle.load(file)
        X_train_client, y_train_client = client_data["train"]
        all_X_train.append(np.asarray(X_train_client))
        all_y_train.append(np.asarray(y_train_client))

    if not all_X_train:
        raise FileNotFoundError(
            "No preprocessed client data found under data/processed/client_*_preprocessed.pkl"
        )

    X_train = np.vstack(all_X_train)
    y_train = np.concatenate(all_y_train)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
    }


def _compute_summary(all_results: List[Dict], method_name: str) -> Dict:
    subset = [result for result in all_results if result["Method"] == method_name]
    return {
        "Method": method_name,
        "Accuracy_mean": float(np.mean([result["final_accuracy"] for result in subset])),
        "Accuracy_std": float(np.std([result["final_accuracy"] for result in subset])),
        "MacroF1_mean": float(np.mean([result["final_macro_f1"] for result in subset])),
        "MacroF1_std": float(np.std([result["final_macro_f1"] for result in subset])),
        "WeightedF1_mean": float(np.mean([result["final_weighted_f1"] for result in subset])),
        "TotalEps_mean": float(np.mean([result["total_epsilon_used"] for result in subset])),
        "N_seeds": int(len(subset)),
    }


def main() -> None:
    data_bundle = _load_fixed_sets()
    X_train = data_bundle["X_train"]
    y_train = data_bundle["y_train"]
    X_test = data_bundle["X_test"]
    y_test = data_bundle["y_test"]

    epsilons = [1.0, 5.0, 9.68, float("inf")]
    seeds = [42, 123, 456, 789, 2024]
    n_rounds = 20

    all_results: List[Dict] = []
    os.makedirs(os.path.join("results", "tables"), exist_ok=True)

    for epsilon in epsilons:
        method = "NoDP" if epsilon == float("inf") else f"Static_eps_{epsilon}"
        print(f"\n=== Running baseline: {method} ===")

        for seed in seeds:
            print(f"  Seed {seed}...")
            epsilon_for_run = float("inf") if epsilon == float("inf") else epsilon
            result = run_static_dp_baseline(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                fixed_epsilon=epsilon_for_run,
                n_clients=10,
                n_rounds=n_rounds,
                seed=seed,
            )
            result["Method"] = method
            result["epsilon_config"] = "inf" if epsilon == float("inf") else float(epsilon)
            all_results.append(result)

        method_subset = [row for row in all_results if row["Method"] == method]
        print(f"  Mean accuracy: {np.mean([row['final_accuracy'] for row in method_subset]):.4f}")
        print(f"  Mean macro F1: {np.mean([row['final_macro_f1'] for row in method_subset]):.4f}")
        print(f"  Mean ε used:   {np.mean([row['total_epsilon_used'] for row in method_subset]):.2f}")

    with open(os.path.join("results", "tables", "baseline_all_runs.json"), "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=2)

    rows = []
    for epsilon in epsilons:
        method = "NoDP" if epsilon == float("inf") else f"Static_eps_{epsilon}"
        rows.append(_compute_summary(all_results, method))

    rows.append(
        {
            "Method": "DQN_Adaptive (Ours)",
            "Accuracy_mean": 0.9227,
            "Accuracy_std": 0.0024,
            "MacroF1_mean": 0.8444,
            "MacroF1_std": 0.0010,
            "WeightedF1_mean": 0.9215,
            "TotalEps_mean": 9.687,
            "N_seeds": 5,
        }
    )

    comparison_df = pd.DataFrame(
        rows,
        columns=[
            "Method",
            "Accuracy_mean",
            "Accuracy_std",
            "MacroF1_mean",
            "MacroF1_std",
            "WeightedF1_mean",
            "TotalEps_mean",
            "N_seeds",
        ],
    )
    comparison_path = os.path.join("results", "tables", "method_comparison_table.csv")
    comparison_df.to_csv(comparison_path, index=False)

    print("\n=== FINAL COMPARISON TABLE ===")
    print(comparison_df.to_string(index=False))
    print(f"\nSaved to {comparison_path}")


if __name__ == "__main__":
    main()
