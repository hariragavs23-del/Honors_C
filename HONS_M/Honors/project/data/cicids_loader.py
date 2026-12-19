"""
CICIDS-2017 data loading and preprocessing utilities.
"""

import glob
import os
import pickle
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


CICIDS_LABEL_MAP = {
     'benign': 'Normal',
     'dos hulk': 'DDoS',
     'dos goldeneye': 'DDoS',
     'dos slowloris': 'DDoS',
     'dos slowhttptest': 'DDoS',
     'ddos': 'DDoS',
     'portscan': 'Reconnaissance',
     'ftp patator': 'Malware',
     'ssh patator': 'Malware',
     'bot': 'Malware',
     'infiltration': 'Malware',
     'web attack brute force': 'WebAttack',
     'web attack xss': 'WebAttack',
     'web attack sql injection': 'WebAttack',
     'heartbleed': 'Malware'
}

TARGET_CLASSES = ['Normal', 'DDoS', 'WebAttack', 'Malware', 'Reconnaissance']


def _normalize_label(label: str) -> str:
    sanitized = ''.join(character if character.isalnum() else ' ' for character in str(label))
    return ' '.join(sanitized.lower().split())


def load_cicids2017(
    data_dir: str,
    max_samples: int = 600000,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    csv_files = sorted(glob.glob(os.path.join(data_dir, '**', '*.csv'), recursive=True))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    print(f"Found {len(csv_files)} CSV files")
    dataframes = []
    for file_path in csv_files:
        print(f"  Loading: {os.path.basename(file_path)}")
        dataframe = pd.read_csv(file_path, encoding='utf-8', low_memory=False)
        dataframe.columns = dataframe.columns.str.strip()
        dataframes.append(dataframe)

    data = pd.concat(dataframes, ignore_index=True)
    print(f"Total records before cleaning: {len(data)}")

    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data.dropna(inplace=True)
    print(f"Records after cleaning: {len(data)}")

    if 'Label' not in data.columns:
        raise ValueError(f"Label column not found. Columns: {list(data.columns)}")

    data['MappedLabel'] = data['Label'].map(lambda value: CICIDS_LABEL_MAP.get(_normalize_label(value)))
    data.dropna(subset=['MappedLabel'], inplace=True)
    print(f"Records after label mapping: {len(data)}")
    print(f"Class distribution:\n{data['MappedLabel'].value_counts()}")

    if len(data) > max_samples:
        data = data.sample(n=max_samples, random_state=random_state)

    feature_cols = [column for column in data.columns if column not in ['Label', 'MappedLabel']]
    X = data[feature_cols].values.astype(np.float32)
    y = data['MappedLabel'].values

    return X, y, feature_cols


def prepare_cicids_splits(
    data_dir: str,
    save_artifacts: bool = True,
    artifacts_dir: str = 'results/models'
):
    X, y, feature_cols = load_cicids2017(data_dir)

    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(TARGET_CLASSES)
    y_encoded = label_encoder.transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if save_artifacts:
        os.makedirs(artifacts_dir, exist_ok=True)
        os.makedirs('results', exist_ok=True)
        np.save('results/cicids_test_X.npy', X_test)
        np.save('results/cicids_test_y.npy', y_test)
        np.save('results/cicids_train_X.npy', X_train)
        np.save('results/cicids_train_y.npy', y_train)

        with open(f'{artifacts_dir}/cicids_scaler.pkl', 'wb') as scaler_file:
            pickle.dump(scaler, scaler_file)

        with open(f'{artifacts_dir}/cicids_label_encoder.pkl', 'wb') as encoder_file:
            pickle.dump(label_encoder, encoder_file)

        with open('results/cicids_feature_cols.pkl', 'wb') as feature_file:
            pickle.dump(feature_cols, feature_file)

        print("Artifacts saved.")

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Classes: {label_encoder.classes_}")
    return X_train, X_test, y_train, y_test, label_encoder, scaler, feature_cols
