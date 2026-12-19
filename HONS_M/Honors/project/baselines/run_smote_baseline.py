import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

sys.path.append(str(Path(__file__).resolve().parents[1]))

from data.smote_preprocess import prepare_smote_training_data

CLASS_NAMES = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
SEEDS = [42, 123, 456, 789, 2024]


def run_smote_federated(
    X_train,
    y_train,
    X_test,
    y_test,
    n_clients=10,
    seed=42,
    class_names=None,
):
    if class_names is None:
        class_names = CLASS_NAMES
    np.random.seed(seed)
    indices = np.arange(len(X_train))
    np.random.shuffle(indices)
    client_splits = np.array_split(indices, n_clients)

    client_preds = []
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
        client_preds.append(model.predict(X_test))

    if client_preds:
        stacked = np.stack(client_preds, axis=0)
        preds = np.apply_along_axis(
            lambda x: np.bincount(x, minlength=len(class_names)).argmax(),
            axis=0,
            arr=stacked,
        )
    else:
        preds = np.zeros(len(y_test), dtype=int)

    report = classification_report(
        y_test,
        preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        'seed': seed,
        'accuracy': accuracy_score(y_test, preds),
        'macro_f1': f1_score(y_test, preds, average='macro', zero_division=0),
        'weighted_f1': f1_score(y_test, preds, average='weighted', zero_division=0),
        'per_class_f1': {c: report[c]['f1-score'] for c in class_names if c in report},
        'ddos_f1': report.get('DDoS', {}).get('f1-score', 0.0),
        'ddos_recall': report.get('DDoS', {}).get('recall', 0.0),
    }


def main():
    print("Preparing SMOTE training data...")
    X_train, y_train, X_test, y_test = prepare_smote_training_data()

    X_test_fixed = np.load('results/test_set_X.npy')
    assert X_test.shape == X_test_fixed.shape, "Test set mismatch! Check split."
    print("Test set shape verified.")

    all_results = []
    os.makedirs('results/tables', exist_ok=True)

    for seed in SEEDS:
        print(f"Running seed {seed}...")
        result = run_smote_federated(
            X_train,
            y_train,
            X_test,
            y_test,
            seed=seed,
            class_names=CLASS_NAMES,
        )
        all_results.append(result)
        print(
            f"  DDoS F1: {result['ddos_f1']:.4f} "
            f"(recall: {result['ddos_recall']:.4f})"
        )
        print(f"  Macro F1: {result['macro_f1']:.4f}")

    with open('results/tables/smote_all_runs.json', 'w') as f:
        json.dump(all_results, f, indent=2)

    mean_macro = np.mean([r['macro_f1'] for r in all_results])
    mean_ddos = np.mean([r['ddos_f1'] for r in all_results])
    std_macro = np.std([r['macro_f1'] for r in all_results])

    summary = {
        'method': 'SMOTE_Federated',
        'mean_accuracy': np.mean([r['accuracy'] for r in all_results]),
        'mean_macro_f1': mean_macro,
        'std_macro_f1': std_macro,
        'mean_ddos_f1': mean_ddos,
        'original_ddos_f1': 0.5212,
        'ddos_improvement': mean_ddos - 0.5212,
        'seeds': SEEDS,
    }
    with open('results/tables/smote_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n=== SMOTE RESULTS ===")
    print(f"Mean macro F1: {mean_macro:.4f} +/- {std_macro:.4f}")
    print(f"Mean DDoS F1:  {mean_ddos:.4f}")
    print("Original DDoS F1: 0.5212")
    print(f"Improvement: {mean_ddos - 0.5212:+.4f}")

    if mean_ddos >= 0.70:
        print("SUCCESS: DDoS F1 improved above 0.70 threshold.")
        print("Include SMOTE results in paper as ablation.")
    elif mean_ddos > 0.5212:
        print("PARTIAL: DDoS F1 improved but below 0.70.")
        print("Report improvement as limitation mitigation.")
    else:
        print("NO IMPROVEMENT: SMOTE did not help DDoS F1.")
        print("Keep original results. Acknowledge limitation.")


if __name__ == '__main__':
    main()
