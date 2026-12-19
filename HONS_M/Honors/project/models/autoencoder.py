"""
Autoencoder model for anomaly detection in IIoT systems.
Uses deep autoencoder architecture with reconstruction error as anomaly score.
"""

import logging
import numpy as np
import pickle
from typing import Tuple, Optional, Dict
import warnings
warnings.filterwarnings('ignore')

# TensorFlow imports
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("TensorFlow not available. Install with: pip install tensorflow")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)
if TENSORFLOW_AVAILABLE:
    tf.random.set_seed(42)


class Autoencoder:
    """Deep autoencoder for anomaly detection."""
    
    def __init__(
        self,
        input_dim: int,
        encoding_dims: Tuple[int, ...] = (64, 32, 16),
        activation: str = 'relu',
        learning_rate: float = 0.001
    ):
        """
        Initialize autoencoder.
        
        Args:
            input_dim: Dimension of input features
            encoding_dims: Tuple of encoding layer dimensions
            activation: Activation function
            learning_rate: Learning rate for optimizer
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for Autoencoder")
        
        self.input_dim = input_dim
        self.encoding_dims = encoding_dims
        self.activation = activation
        self.learning_rate = learning_rate
        
        self.model = None
        self.encoder = None
        self.decoder = None
        self.history = None
        self.threshold = None
        
        self._build_model()
    
    def _build_model(self) -> None:
        """Build the autoencoder architecture."""
        logger.info(f"Building autoencoder: {self.input_dim} -> {self.encoding_dims} -> {self.input_dim}")
        
        # Encoder
        encoder_input = layers.Input(shape=(self.input_dim,), name='encoder_input')
        x = encoder_input
        
        for i, dim in enumerate(self.encoding_dims):
            x = layers.Dense(
                dim,
                activation=self.activation,
                name=f'encoder_dense_{i}'
            )(x)
            x = layers.BatchNormalization(name=f'encoder_bn_{i}')(x)
            x = layers.Dropout(0.2, name=f'encoder_dropout_{i}')(x)
        
        encoder_output = x
        self.encoder = models.Model(encoder_input, encoder_output, name='encoder')
        
        # Decoder
        decoder_input = layers.Input(shape=(self.encoding_dims[-1],), name='decoder_input')
        x = decoder_input
        
        for i, dim in enumerate(reversed(self.encoding_dims[:-1])):
            x = layers.Dense(
                dim,
                activation=self.activation,
                name=f'decoder_dense_{i}'
            )(x)
            x = layers.BatchNormalization(name=f'decoder_bn_{i}')(x)
            x = layers.Dropout(0.2, name=f'decoder_dropout_{i}')(x)
        
        decoder_output = layers.Dense(
            self.input_dim,
            activation='linear',
            name='decoder_output'
        )(x)
        
        self.decoder = models.Model(decoder_input, decoder_output, name='decoder')
        
        # Complete autoencoder
        autoencoder_input = layers.Input(shape=(self.input_dim,))
        encoded = self.encoder(autoencoder_input)
        decoded = self.decoder(encoded)
        
        self.model = models.Model(autoencoder_input, decoded, name='autoencoder')
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae']
        )
        
        logger.info(f"Autoencoder built successfully")
        self.model.summary(print_fn=logger.info)
    
    def train(
        self,
        X_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        verbose: int = 1
    ) -> Dict[str, float]:
        """
        Train the autoencoder.
        
        Args:
            X_train: Training data
            X_val: Validation data (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Training metrics
        """
        logger.info(f"Training autoencoder on {len(X_train)} samples...")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                verbose=1
            )
        ]
        
        # Train model
        validation_data = (X_val, X_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train, X_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        # Calculate reconstruction threshold on training data
        train_reconstructions = self.model.predict(X_train, verbose=0)
        train_errors = np.mean(np.square(X_train - train_reconstructions), axis=1)
        
        # Set threshold at 95th percentile of training errors
        self.threshold = np.percentile(train_errors, 95)
        
        logger.info(f"Training complete. Reconstruction threshold: {self.threshold:.6f}")
        
        return {
            'final_loss': self.history.history['loss'][-1],
            'final_mae': self.history.history['mae'][-1],
            'threshold': self.threshold
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Reconstruct input data.
        
        Args:
            X: Input data
            
        Returns:
            Reconstructed data
        """
        return self.model.predict(X, verbose=0)
    
    def encode(self, X: np.ndarray) -> np.ndarray:
        """
        Encode input data to latent representation.
        
        Args:
            X: Input data
            
        Returns:
            Encoded representation
        """
        return self.encoder.predict(X, verbose=0)
    
    def decode(self, Z: np.ndarray) -> np.ndarray:
        """
        Decode latent representation to original space.
        
        Args:
            Z: Latent representation
            
        Returns:
            Decoded data
        """
        return self.decoder.predict(Z, verbose=0)
    
    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """
        Calculate reconstruction error for input data.
        
        Args:
            X: Input data
            
        Returns:
            Reconstruction errors (MSE)
        """
        reconstructions = self.predict(X)
        errors = np.mean(np.square(X - reconstructions), axis=1)
        return errors
    
    def detect_anomalies(
        self,
        X: np.ndarray,
        threshold: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect anomalies based on reconstruction error.
        
        Args:
            X: Input data
            threshold: Custom threshold (uses trained threshold if None)
            
        Returns:
            Tuple of (anomaly_flags, reconstruction_errors)
        """
        errors = self.reconstruction_error(X)
        
        if threshold is None:
            threshold = self.threshold
        
        if threshold is None:
            raise ValueError("No threshold set. Train the model first or provide threshold.")
        
        anomalies = errors > threshold
        
        logger.info(f"Detected {np.sum(anomalies)} anomalies out of {len(X)} samples "
                   f"({100*np.mean(anomalies):.2f}%)")
        
        return anomalies, errors
    
    def evaluate(self, X_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate autoencoder on test data.
        
        Args:
            X_test: Test data
            
        Returns:
            Evaluation metrics
        """
        logger.info(f"Evaluating autoencoder on {len(X_test)} samples...")
        
        loss, mae = self.model.evaluate(X_test, X_test, verbose=0)
        errors = self.reconstruction_error(X_test)
        
        metrics = {
            'test_loss': loss,
            'test_mae': mae,
            'mean_error': np.mean(errors),
            'std_error': np.std(errors),
            'max_error': np.max(errors),
            'min_error': np.min(errors)
        }
        
        logger.info(f"Test metrics: {metrics}")
        
        return metrics
    
    def get_weights(self) -> list:
        """
        Get model weights for federated learning.
        
        Returns:
            List of weight arrays
        """
        return self.model.get_weights()
    
    def set_weights(self, weights: list) -> None:
        """
        Set model weights from federated aggregation.
        
        Args:
            weights: List of weight arrays
        """
        self.model.set_weights(weights)
        logger.info("Model weights updated")
    
    def save(self, filepath: str) -> None:
        """
        Save autoencoder to disk.
        
        Args:
            filepath: Path to save directory
        """
        self.model.save(filepath)
        
        # Save threshold separately
        metadata = {
            'threshold': self.threshold,
            'input_dim': self.input_dim,
            'encoding_dims': self.encoding_dims
        }
        
        with open(f"{filepath}_metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)
        
        logger.info(f"Autoencoder saved to {filepath}")
    
    @staticmethod
    def load(filepath: str) -> 'Autoencoder':
        """
        Load autoencoder from disk.
        
        Args:
            filepath: Path to saved model
            
        Returns:
            Loaded autoencoder
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required to load Autoencoder")
        
        # Load metadata
        with open(f"{filepath}_metadata.pkl", 'rb') as f:
            metadata = pickle.load(f)
        
        # Create instance
        autoencoder = Autoencoder(
            input_dim=metadata['input_dim'],
            encoding_dims=metadata['encoding_dims']
        )
        
        # Load model weights
        autoencoder.model = keras.models.load_model(filepath)
        autoencoder.threshold = metadata['threshold']
        
        # Recreate encoder and decoder from loaded model
        autoencoder.encoder = keras.models.Model(
            autoencoder.model.input,
            autoencoder.model.layers[len(metadata['encoding_dims']) * 3].output
        )
        
        logger.info(f"Autoencoder loaded from {filepath}")
        
        return autoencoder


def main():
    """Test autoencoder implementation."""
    if not TENSORFLOW_AVAILABLE:
        logger.error("TensorFlow not available. Cannot run autoencoder tests.")
        return
    
    logger.info("="*60)
    logger.info("Testing Autoencoder Implementation")
    logger.info("="*60)
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    
    # Normal data
    X_normal = np.random.randn(n_samples, n_features)
    
    # Add some anomalies
    n_anomalies = 100
    X_anomalies = np.random.randn(n_anomalies, n_features) * 3 + 5
    
    X_train = X_normal[:800]
    X_val = X_normal[800:]
    X_test = np.vstack([X_normal[800:], X_anomalies])
    
    # Initialize autoencoder
    logger.info("\n1. Initializing autoencoder...")
    autoencoder = Autoencoder(
        input_dim=n_features,
        encoding_dims=(64, 32, 16),
        learning_rate=0.001
    )
    
    # Train
    logger.info("\n2. Training autoencoder...")
    train_metrics = autoencoder.train(
        X_train,
        X_val=X_val,
        epochs=20,
        batch_size=32,
        verbose=0
    )
    logger.info(f"Training metrics: {train_metrics}")
    
    # Evaluate
    logger.info("\n3. Evaluating autoencoder...")
    test_metrics = autoencoder.evaluate(X_test)
    
    # Detect anomalies
    logger.info("\n4. Detecting anomalies...")
    anomalies, errors = autoencoder.detect_anomalies(X_test)
    logger.info(f"Anomaly rate: {100*np.mean(anomalies):.2f}%")
    logger.info(f"Expected anomaly rate: {100*n_anomalies/len(X_test):.2f}%")
    
    # Test encoding/decoding
    logger.info("\n5. Testing encode/decode...")
    encoded = autoencoder.encode(X_test[:10])
    decoded = autoencoder.decode(encoded)
    logger.info(f"Encoded shape: {encoded.shape}")
    logger.info(f"Decoded shape: {decoded.shape}")
    
    # Get/set weights
    logger.info("\n6. Testing weight extraction...")
    weights = autoencoder.get_weights()
    logger.info(f"Extracted {len(weights)} weight arrays")
    autoencoder.set_weights(weights)
    
    logger.info("="*60)
    logger.info("Autoencoder Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
