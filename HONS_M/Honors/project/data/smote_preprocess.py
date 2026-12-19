import os
import pickle
from pathlib import Path

import numpy as np
from imblearn.over_sampling import SMOTE

CLASS_NAMES = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']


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


def prepare_smote_training_data(target_ddos_count=2000, random_state=42):
    """
    Load Edge-IIoTset, split train/test with fixed seed,
    apply SMOTE to training set only for DDoS class,
    return resampled training data and original test data.
    """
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

    X_train_scaled = np.vstack(X_train_parts)
    y_train = np.concatenate(y_train_parts)

    X_test_scaled = np.load('results/test_set_X.npy')
    y_test = np.load('results/test_set_y.npy')

    mapping = build_label_mapping()
    y_train = remap_labels(y_train, mapping)
    y_test = remap_labels(y_test, mapping)

    unique, counts = np.unique(y_train, return_counts=True)
    print("Training class distribution BEFORE SMOTE:")
    for u, c in zip(unique, counts):
        print(f"  {CLASS_NAMES[u]}: {c}")

    ddos_idx = list(CLASS_NAMES).index('DDoS')
    current_counts = dict(zip(unique, counts))
    sampling_strategy = {
        ddos_idx: max(target_ddos_count, current_counts.get(ddos_idx, 0))
    }

    k_neighbors = max(1, min(5, current_counts.get(ddos_idx, 5) - 1))
    smote = SMOTE(
        sampling_strategy=sampling_strategy,
        random_state=random_state,
        k_neighbors=k_neighbors,
    )
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

    unique2, counts2 = np.unique(y_train_smote, return_counts=True)
    print("\nTraining class distribution AFTER SMOTE:")
    for u, c in zip(unique2, counts2):
        print(f"  {CLASS_NAMES[u]}: {c}")

    os.makedirs('results', exist_ok=True)
    np.save('results/smote_train_X.npy', X_train_smote)
    np.save('results/smote_train_y.npy', y_train_smote)
    print("\nSMOTE training data saved.")
    print(f"Train size: {X_train_smote.shape}")
    print(f"Test size (unchanged): {X_test_scaled.shape}")

    return X_train_smote, y_train_smote, X_test_scaled, y_test


if __name__ == '__main__':
    prepare_smote_training_data()
