"""
Data preprocessing module for IIoT Federated Learning System.
Handles feature extraction, normalization, and encoding.
"""

import logging
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)


class IIoTPreprocessor:
    """Preprocessor for IIoT threat detection data."""
    
    def __init__(self):
        """Initialize preprocessor with scalers and encoders."""
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.label_names = None
        self.is_fitted = False
    
    def extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract and engineer IIoT-specific features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with extracted features
        """
        logger.info("Extracting IIoT-specific features...")
        
        df = df.copy()
        
        # Derive additional features if base features exist
        if 'src_bytes' in df.columns and 'dst_bytes' in df.columns:
            df['total_bytes'] = df['src_bytes'] + df['dst_bytes']
            df['byte_ratio'] = df['src_bytes'] / (df['dst_bytes'] + 1)
        
        if 'flow_duration' in df.columns and 'total_bytes' in df.columns:
            df['bytes_per_second'] = df['total_bytes'] / (df['flow_duration'] + 0.001)
        
        if 'packet_rate' in df.columns and 'byte_rate' in df.columns:
            df['avg_packet_size'] = df['byte_rate'] / (df['packet_rate'] + 0.001)
        
        # Statistical features
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in ['packet_size', 'flow_duration']:
            if col in numeric_cols:
                df[f'{col}_log'] = np.log1p(df[col])
        
        logger.info(f"Extracted features. Total features: {len(df.columns)}")
        
        return df
    
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with missing values handled
        """
        logger.info("Handling missing values...")
        
        df = df.copy()
        
        # Check for missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            logger.info(f"Missing values found:\n{missing_counts[missing_counts > 0]}")
            
            # Fill numeric columns with median
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                if df[col].isnull().any():
                    df[col].fillna(df[col].median(), inplace=True)
            
            # Fill categorical columns with mode
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                if df[col].isnull().any():
                    df[col].fillna(df[col].mode()[0], inplace=True)
        
        logger.info("Missing values handled")
        
        return df
    
    def encode_categorical(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical variables.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with encoded categorical variables
        """
        logger.info("Encoding categorical variables...")
        
        df = df.copy()
        
        # One-hot encode protocol_type if exists
        if 'protocol_type' in df.columns:
            protocol_dummies = pd.get_dummies(
                df['protocol_type'], 
                prefix='protocol',
                drop_first=True
            )
            df = pd.concat([df, protocol_dummies], axis=1)
            df.drop('protocol_type', axis=1, inplace=True)
        
        # Encode any remaining categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != 'label':  # Don't encode the target variable here
                df[col] = df[col].astype('category').cat.codes
        
        logger.info(f"Categorical encoding complete. Total features: {len(df.columns)}")
        
        return df
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'IIoTPreprocessor':
        """
        Fit preprocessor on training data.
        
        Args:
            X: Training features
            y: Training labels
            
        Returns:
            Self
        """
        logger.info("Fitting preprocessor on training data...")
        
        # Store feature names
        self.feature_names = list(X.columns)
        
        # Fit scaler
        self.scaler.fit(X)
        
        # Fit label encoder
        self.label_encoder.fit(y)
        self.label_names = list(self.label_encoder.classes_)
        
        self.is_fitted = True
        
        logger.info(f"Preprocessor fitted. Features: {len(self.feature_names)}, "
                   f"Labels: {self.label_names}")
        
        return self
    
    def transform(
        self, 
        X: pd.DataFrame, 
        y: Optional[pd.Series] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Transform features and labels.
        
        Args:
            X: Features to transform
            y: Labels to transform (optional)
            
        Returns:
            Tuple of (transformed_X, transformed_y)
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        # Ensure columns match training data
        if list(X.columns) != self.feature_names:
            logger.warning("Feature mismatch. Reordering columns...")
            X = X[self.feature_names]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Encode labels if provided
        y_encoded = None
        if y is not None:
            y_encoded = self.label_encoder.transform(y)
        
        return X_scaled, y_encoded
    
    def fit_transform(
        self, 
        X: pd.DataFrame, 
        y: pd.Series
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit and transform in one step.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Tuple of (transformed_X, transformed_y)
        """
        self.fit(X, y)
        return self.transform(X, y)
    
    def inverse_transform_labels(self, y_encoded: np.ndarray) -> np.ndarray:
        """
        Convert encoded labels back to original format.
        
        Args:
            y_encoded: Encoded labels
            
        Returns:
            Original labels
        """
        return self.label_encoder.inverse_transform(y_encoded)
    
    def preprocess_client_data(
        self, 
        client_data: Dict[str, Tuple[pd.DataFrame, pd.DataFrame]],
        fit_on_train: bool = True
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Complete preprocessing pipeline for client data.
        
        Args:
            client_data: Dictionary with 'train' and 'test' splits
            fit_on_train: Whether to fit preprocessor on training data
            
        Returns:
            Dictionary with preprocessed train/test data
        """
        logger.info("Preprocessing client data...")
        
        X_train, y_train = client_data['train']
        X_test, y_test = client_data['test']
        
        # Extract features
        X_train = self.extract_features(X_train)
        X_test = self.extract_features(X_test)
        
        # Handle missing values
        X_train = self.handle_missing_values(X_train)
        X_test = self.handle_missing_values(X_test)
        
        # Encode categorical variables
        X_train = self.encode_categorical(X_train)
        X_test = self.encode_categorical(X_test)
        
        # Fit and transform
        if fit_on_train:
            X_train_scaled, y_train_encoded = self.fit_transform(X_train, y_train)
        else:
            X_train_scaled, y_train_encoded = self.transform(X_train, y_train)
        
        X_test_scaled, y_test_encoded = self.transform(X_test, y_test)
        
        logger.info(f"Preprocessing complete. "
                   f"Train shape: {X_train_scaled.shape}, "
                   f"Test shape: {X_test_scaled.shape}")
        
        return {
            'train': (X_train_scaled, y_train_encoded),
            'test': (X_test_scaled, y_test_encoded)
        }
    
    def save(self, filepath: str) -> None:
        """
        Save preprocessor to disk.
        
        Args:
            filepath: Path to save file
        """
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f"Preprocessor saved to {filepath}")
    
    @staticmethod
    def load(filepath: str) -> 'IIoTPreprocessor':
        """
        Load preprocessor from disk.
        
        Args:
            filepath: Path to saved preprocessor
            
        Returns:
            Loaded preprocessor
        """
        with open(filepath, 'rb') as f:
            preprocessor = pickle.load(f)
        logger.info(f"Preprocessor loaded from {filepath}")
        return preprocessor


def preprocess_all_clients(
    num_clients: int = 10,
    data_path: str = "data/processed/",
    save_preprocessed: bool = True
) -> None:
    """
    Preprocess data for all clients.
    
    Args:
        num_clients: Number of clients
        data_path: Path to processed data directory
        save_preprocessed: Whether to save preprocessed data
    """
    logger.info("="*60)
    logger.info("Starting preprocessing for all clients...")
    logger.info("="*60)
    
    data_path = Path(data_path)
    
    # Create global preprocessor fitted on all training data
    logger.info("Creating global preprocessor...")
    global_preprocessor = IIoTPreprocessor()
    
    # Collect all training data to fit global preprocessor
    all_X_train = []
    all_y_train = []
    
    for client_id in range(num_clients):
        client_file = data_path / f"client_{client_id}.pkl"
        with open(client_file, 'rb') as f:
            client_data = pickle.load(f)
        
        X_train, y_train = client_data['train']
        
        # Preprocess features
        X_train = global_preprocessor.extract_features(X_train)
        X_train = global_preprocessor.handle_missing_values(X_train)
        X_train = global_preprocessor.encode_categorical(X_train)
        
        all_X_train.append(X_train)
        all_y_train.append(y_train)
    
    # Combine and fit global preprocessor
    X_all = pd.concat(all_X_train, ignore_index=True)
    y_all = pd.concat(all_y_train, ignore_index=True)
    global_preprocessor.fit(X_all, y_all)
    
    # Save global preprocessor
    if save_preprocessed:
        global_preprocessor.save(str(data_path / "global_preprocessor.pkl"))
        results_models_path = Path("results/models")
        results_models_path.mkdir(parents=True, exist_ok=True)

        scaler_path = results_models_path / "scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(global_preprocessor.scaler, f)
        logger.info(f"Saved fitted scaler to {scaler_path}")

        label_encoder_path = results_models_path / "label_encoder.pkl"
        with open(label_encoder_path, 'wb') as f:
            pickle.dump(global_preprocessor.label_encoder, f)
        logger.info(f"Saved fitted label encoder to {label_encoder_path}")

    global_X_test = []
    global_y_test = []
    
    # Preprocess each client's data
    for client_id in range(num_clients):
        logger.info(f"\nProcessing client {client_id}...")
        
        client_file = data_path / f"client_{client_id}.pkl"
        with open(client_file, 'rb') as f:
            client_data = pickle.load(f)
        
        # Preprocess using global preprocessor
        preprocessed_data = global_preprocessor.preprocess_client_data(
            client_data, 
            fit_on_train=False
        )
        
        # Save preprocessed data
        if save_preprocessed:
            preprocessed_file = data_path / f"client_{client_id}_preprocessed.pkl"
            with open(preprocessed_file, 'wb') as f:
                pickle.dump(preprocessed_data, f)
            logger.info(f"Saved preprocessed data to {preprocessed_file}")

        X_test_client, y_test_client = preprocessed_data['test']
        global_X_test.append(X_test_client)
        global_y_test.append(y_test_client)

    if global_X_test and global_y_test:
        results_path = Path("results")
        results_path.mkdir(parents=True, exist_ok=True)

        fixed_X_test = np.vstack(global_X_test)
        fixed_y_test = np.concatenate(global_y_test)

        np.save(results_path / "test_set_X.npy", fixed_X_test)
        np.save(results_path / "test_set_y.npy", fixed_y_test)

        logger.info(
            f"Saved fixed global held-out test set: X={fixed_X_test.shape}, y={fixed_y_test.shape}"
        )
    
    logger.info("="*60)
    logger.info("Preprocessing complete for all clients!")
    logger.info("="*60)


def main():
    """Main function for preprocessing pipeline."""
    preprocess_all_clients(num_clients=10)
    
    # Verify preprocessing
    logger.info("\nVerifying preprocessed data...")
    data_path = Path("data/processed/")
    
    # Load global preprocessor
    preprocessor = IIoTPreprocessor.load(str(data_path / "global_preprocessor.pkl"))
    
    # Load one client's preprocessed data
    with open(data_path / "client_0_preprocessed.pkl", 'rb') as f:
        client_0_data = pickle.load(f)
    
    X_train, y_train = client_0_data['train']
    X_test, y_test = client_0_data['test']
    
    logger.info(f"\nClient 0 preprocessed data:")
    logger.info(f"Training: X shape={X_train.shape}, y shape={y_train.shape}")
    logger.info(f"Testing: X shape={X_test.shape}, y shape={y_test.shape}")
    logger.info(f"Feature names: {preprocessor.feature_names[:5]}... (showing first 5)")
    logger.info(f"Label classes: {preprocessor.label_names}")
    logger.info(f"Label distribution (train): {np.bincount(y_train)}")


if __name__ == "__main__":
    main()
