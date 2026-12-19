"""
Data loading module for IIoT Federated Learning System.
Loads Edge-IIoTset or TON-IoT dataset and distributes it across federated clients.
"""

import os
import logging
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.model_selection import train_test_split
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)


class DatasetLoader:
    """Loads and distributes IIoT dataset across federated clients."""
    
    def __init__(
        self, 
        dataset_name: str = "edge-iiotset",
        data_path: str = "data/raw/",
        num_clients: int = 10,
        split_ratio: float = 0.8,
        partition_seed: int = 42
    ):
        """
        Initialize dataset loader.
        
        Args:
            dataset_name: Name of the dataset (edge-iiotset or ton-iot)
            data_path: Path to raw data directory
            num_clients: Number of federated clients
            split_ratio: Train/test split ratio
            partition_seed: Random seed used for client non-IID partitioning
        """
        self.dataset_name = dataset_name
        self.data_path = Path(data_path)
        self.num_clients = num_clients
        self.split_ratio = split_ratio
        self.partition_seed = partition_seed
        self.processed_path = Path("data/processed/")
        self.processed_path.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(self.partition_seed)
        
    def load_raw_data(self) -> pd.DataFrame:
        """
        Load raw IIoT dataset from CSV files.
        
        Returns:
            DataFrame containing the complete dataset
        """
        logger.info(f"Loading {self.dataset_name} dataset from {self.data_path}")
        
        try:
            # Try to load existing CSV file
            csv_files = list(self.data_path.glob("*.csv"))
            
            if not csv_files:
                logger.warning("No CSV files found. Generating synthetic IIoT dataset...")
                return self._generate_synthetic_dataset()
            
            # Load Edge-IIoTset dataset
            logger.info(f"Found {len(csv_files)} CSV file(s)")
            df = pd.read_csv(csv_files[0], low_memory=False)
            
            logger.info(f"Loaded dataset with {len(df)} samples and {len(df.columns)} features")
            
            # Map Edge-IIoTset attack types to our 5 categories
            if 'Attack_type' in df.columns:
                logger.info("Processing Edge-IIoTset attack types...")
                
                # Attack type mapping
                attack_mapping = {
                    'Normal': 'Normal',
                    'DDoS_UDP': 'DDoS',
                    'DDoS_ICMP': 'DDoS',
                    'DDoS_HTTP': 'DDoS',
                    'DDoS_TCP': 'DDoS',
                    'MITM': 'MITM',
                    'SQL_injection': 'Malware',
                    'Password': 'Reconnaissance',
                    'Vulnerability_scanner': 'Reconnaissance',
                    'Port_Scanning': 'Reconnaissance',
                    'Backdoor': 'Malware',
                    'Uploading': 'Malware',
                    'Ransomware': 'Malware',
                    'XSS': 'Malware',
                    'Fingerprinting': 'Reconnaissance'
                }
                
                # Map attack types
                df['label'] = df['Attack_type'].map(
                    lambda x: attack_mapping.get(x, 'Normal')
                )
                
                # Drop original attack columns
                df = df.drop(['Attack_label', 'Attack_type'], axis=1, errors='ignore')
                
                logger.info(f"Attack type distribution:\n{df['label'].value_counts()}")
            else:
                logger.warning("No 'Attack_type' column found, using 'label' column")
                if 'label' not in df.columns:
                    raise ValueError("Dataset must have 'Attack_type' or 'label' column")
            
            # Handle missing values
            logger.info("Handling missing values...")
            df = df.fillna(0)
            
            # Remove non-numeric columns except label
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if 'label' in df.columns:
                df = df[numeric_cols + ['label']]
            
            logger.info(f"Final dataset: {len(df)} samples, {len(df.columns)-1} features")
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            logger.info("Generating synthetic dataset as fallback...")
            return self._generate_synthetic_dataset()
    
    def _generate_synthetic_dataset(self) -> pd.DataFrame:
        """
        Generate synthetic IIoT dataset for testing purposes.
        
        Returns:
            DataFrame with synthetic IIoT traffic data
        """
        logger.info("Generating synthetic IIoT dataset with 100,000 samples...")
        
        n_samples = 100000
        
        # Generate synthetic features
        data = {
            'packet_size': np.random.randint(64, 1500, n_samples),
            'protocol_type': np.random.choice([0, 1, 2], n_samples),  # 0=TCP, 1=UDP, 2=ICMP
            'flow_duration': np.random.exponential(5.0, n_samples),
            'src_bytes': np.random.randint(0, 10000, n_samples),
            'dst_bytes': np.random.randint(0, 10000, n_samples),
            'src_port': np.random.randint(1024, 65535, n_samples),
            'dst_port': np.random.randint(1, 1024, n_samples),
            'packet_rate': np.random.uniform(1, 1000, n_samples),
            'byte_rate': np.random.uniform(100, 50000, n_samples),
            'flag_count': np.random.randint(0, 10, n_samples),
        }
        
        # Add additional features
        for i in range(10):
            data[f'feature_{i}'] = np.random.randn(n_samples)
        
        df = pd.DataFrame(data)
        
        # Generate labels with realistic distribution
        # 70% Normal, 10% DDoS, 8% MITM, 7% Malware, 5% Reconnaissance
        label_probs = [0.70, 0.10, 0.08, 0.07, 0.05]
        labels = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
        df['label'] = np.random.choice(labels, n_samples, p=label_probs)
        
        logger.info(f"Label distribution:\n{df['label'].value_counts()}")
        
        return df
    
    def create_non_iid_split(self, df: pd.DataFrame) -> List[pd.DataFrame]:
        """
        Create non-IID data distribution across clients.
        Each client has different attack pattern distributions.
        
        Args:
            df: Complete dataset
            
        Returns:
            List of DataFrames, one per client
        """
        logger.info(f"Creating non-IID split for {self.num_clients} clients...")
        
        # Get unique labels
        labels = df['label'].unique()
        client_data = [pd.DataFrame() for _ in range(self.num_clients)]
        
        # Assign different label preferences to each client
        for label in labels:
            label_data = df[df['label'] == label].copy()
            
            # Create biased distribution (some clients get more of certain attack types)
            # Use Dirichlet distribution for realistic non-IID split
            proportions = self.rng.dirichlet(np.repeat(0.5, self.num_clients))
            
            # Split label data according to proportions
            start_idx = 0
            for client_idx, prop in enumerate(proportions):
                n_samples = int(len(label_data) * prop)
                end_idx = start_idx + n_samples
                
                if client_idx == self.num_clients - 1:
                    # Last client gets remaining samples
                    client_data[client_idx] = pd.concat([
                        client_data[client_idx], 
                        label_data.iloc[start_idx:]
                    ])
                else:
                    client_data[client_idx] = pd.concat([
                        client_data[client_idx],
                        label_data.iloc[start_idx:end_idx]
                    ])
                
                start_idx = end_idx
        
        # Shuffle each client's data
        for i in range(self.num_clients):
            client_data[i] = client_data[i].sample(
                frac=1,
                random_state=self.partition_seed + i
            ).reset_index(drop=True)
            logger.info(f"Client {i}: {len(client_data[i])} samples, "
                       f"Label dist: {dict(client_data[i]['label'].value_counts())}")
        
        return client_data
    
    def split_train_test(
        self, 
        client_data: List[pd.DataFrame]
    ) -> List[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]]:
        """
        Create train/test splits for each client.
        
        Args:
            client_data: List of client DataFrames
            
        Returns:
            List of dictionaries containing train/test splits
        """
        logger.info(f"Creating {self.split_ratio:.0%}/{1-self.split_ratio:.0%} train/test splits...")
        
        splits = []
        
        for client_idx, data in enumerate(client_data):
            X = data.drop('label', axis=1)
            y = data['label']
            
            # Check if stratification is possible
            # Need at least 2 samples per class for stratified split
            label_counts = y.value_counts()
            can_stratify = all(label_counts >= 2)
            
            if can_stratify:
                try:
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, 
                        train_size=self.split_ratio,
                        random_state=42,
                        stratify=y
                    )
                except ValueError as e:
                    logger.warning(f"Client {client_idx}: Stratification failed, using random split. Error: {e}")
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, 
                        train_size=self.split_ratio,
                        random_state=42
                    )
            else:
                logger.warning(f"Client {client_idx}: Insufficient samples for stratification (min: {label_counts.min()}), using random split")
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, 
                    train_size=self.split_ratio,
                    random_state=42
                )
            
            splits.append({
                'train': (X_train, y_train),
                'test': (X_test, y_test)
            })
            
            logger.info(f"Client {client_idx}: Train={len(X_train)}, Test={len(X_test)}")
        
        return splits
    
    def save_client_data(
        self, 
        splits: List[Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]]
    ) -> None:
        """
        Save processed client data to disk.
        
        Args:
            splits: List of train/test splits for each client
        """
        logger.info(f"Saving client data to {self.processed_path}...")
        
        for client_idx, split in enumerate(splits):
            client_file = self.processed_path / f"client_{client_idx}.pkl"
            
            with open(client_file, 'wb') as f:
                pickle.dump(split, f)
            
            logger.info(f"Saved {client_file}")
        
        # Save metadata
        metadata = {
            'num_clients': self.num_clients,
            'dataset_name': self.dataset_name,
            'split_ratio': self.split_ratio,
            'total_samples': sum(len(s['train'][0]) + len(s['test'][0]) for s in splits)
        }
        
        metadata_file = self.processed_path / "metadata.pkl"
        with open(metadata_file, 'wb') as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Saved metadata to {metadata_file}")
    
    def load_client_data(self, client_id: int) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Load processed data for a specific client.
        
        Args:
            client_id: ID of the client (0 to num_clients-1)
            
        Returns:
            Dictionary with train/test splits
        """
        client_file = self.processed_path / f"client_{client_id}.pkl"
        
        if not client_file.exists():
            raise FileNotFoundError(f"Client data not found: {client_file}")
        
        with open(client_file, 'rb') as f:
            data = pickle.load(f)
        
        logger.info(f"Loaded data for client {client_id}")
        return data
    
    def process_and_save(self) -> None:
        """
        Complete pipeline: load, split, and save data.
        """
        logger.info("="*60)
        logger.info("Starting data processing pipeline...")
        logger.info("="*60)
        
        # Load raw data
        df = self.load_raw_data()
        
        # Create non-IID splits
        client_data = self.create_non_iid_split(df)
        
        # Create train/test splits
        splits = self.split_train_test(client_data)
        
        # Save to disk
        self.save_client_data(splits)
        
        logger.info("="*60)
        logger.info("Data processing complete!")
        logger.info(f"Processed data saved to: {self.processed_path}")
        logger.info("="*60)


def load_edge_iiotset() -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Load Edge-IIoTset and return preprocessed features with encoded labels.

    Returns:
        Tuple of (X_full_df, y_encoded)
    """
    loader = DatasetLoader(
        dataset_name="edge-iiotset",
        data_path="data/raw/",
        num_clients=10,
        split_ratio=0.8,
    )

    df = loader.load_raw_data()

    if 'label' not in df.columns:
        raise ValueError("Expected 'label' column in Edge-IIoTset data.")

    from data.preprocess import IIoTPreprocessor

    preprocessor = IIoTPreprocessor()
    X = df.drop('label', axis=1)
    y = df['label']

    X = preprocessor.extract_features(X)
    X = preprocessor.handle_missing_values(X)
    X = preprocessor.encode_categorical(X)

    class_names = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
    label_to_index = {name: idx for idx, name in enumerate(class_names)}
    y_encoded = np.array([label_to_index.get(label, 0) for label in y])

    return X, y_encoded


def main():
    """Main function to run data loading pipeline."""
    loader = DatasetLoader(
        dataset_name="edge-iiotset",
        data_path="data/raw/",
        num_clients=10,
        split_ratio=0.8
    )
    
    loader.process_and_save()
    
    # Verify by loading one client's data
    client_0_data = loader.load_client_data(0)
    X_train, y_train = client_0_data['train']
    X_test, y_test = client_0_data['test']
    
    logger.info("\nVerification - Client 0:")
    logger.info(f"Training samples: {len(X_train)}")
    logger.info(f"Testing samples: {len(X_test)}")
    logger.info(f"Features: {list(X_train.columns)}")
    logger.info(f"Label distribution (train): {dict(y_train.value_counts())}")


if __name__ == "__main__":
    main()
