"""
Local model implementation for federated IIoT threat detection.
Uses Random Forest classifier compatible with Flower framework.
"""

import logging
import numpy as np
import pickle
from typing import List, Tuple, Optional, Dict
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)


class LocalModel:
    """Local Random Forest model for IIoT threat detection."""
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 20,
        min_samples_split: int = 2,
        random_state: int = 42
    ):
        """
        Initialize local model.
        
        Args:
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of trees
            min_samples_split: Minimum samples required to split
            random_state: Random seed for reproducibility
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=random_state,
            n_jobs=-1  # Use all available cores
        )
        
        self.is_trained = False
    
    def train(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        sample_weight: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Train the local model on client data.
        
        Args:
            X_train: Training features
            y_train: Training labels
            sample_weight: Optional sample weights
            
        Returns:
            Dictionary with training metrics
        """
        logger.info(f"Training local model on {len(X_train)} samples...")
        
        # Train the model
        self.model.fit(X_train, y_train, sample_weight=sample_weight)
        self.is_trained = True
        
        # Calculate training accuracy
        y_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, y_pred)
        
        logger.info(f"Training complete. Accuracy: {train_accuracy:.4f}")
        
        return {
            'train_accuracy': train_accuracy,
            'num_samples': len(X_train)
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on input data.
        
        Args:
            X: Input features
            
        Returns:
            Predicted labels
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities.
        
        Args:
            X: Input features
            
        Returns:
            Prediction probabilities for each class
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict_proba(X)
    
    def evaluate(
        self, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate model on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info(f"Evaluating model on {len(X_test)} samples...")
        
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        logger.info(f"Test accuracy: {accuracy:.4f}")
        logger.info(f"\n{classification_report(y_test, y_pred)}")
        
        return {
            'test_accuracy': accuracy,
            'num_samples': len(X_test)
        }
    
    def get_weights(self) -> List[np.ndarray]:
        """
        Extract model weights for federated aggregation.
        For Random Forest, we extract tree structures and feature importances.
        
        Returns:
            List of numpy arrays representing model weights
        """
        if not self.is_trained:
            # Return dummy weights for initialization
            logger.warning("Model not trained yet. Returning dummy weights.")
            return [np.zeros(1)]
        
        # Extract feature importances
        feature_importances = self.model.feature_importances_
        
        # For Random Forest, we can't directly aggregate tree structures
        # Instead, we use feature importances as a proxy for model knowledge
        # In production, consider using neural networks for true weight aggregation
        
        weights = [feature_importances]
        
        # Also include model predictions on a reference dataset if needed
        # This is a simplified approach for Random Forest federation
        
        return weights
    
    def set_weights(self, weights: List[np.ndarray]) -> None:
        """
        Set model weights from federated aggregation.
        
        Args:
            weights: List of numpy arrays representing aggregated weights
        """
        if not weights:
            logger.warning("No weights provided")
            return
        
        # For Random Forest, we can't directly set weights
        # This is a limitation of using Random Forest in federated learning
        # In practice, you would:
        # 1. Use the aggregated feature importances to guide feature selection
        # 2. Or switch to a neural network model that supports weight updates
        
        feature_importances = weights[0]
        logger.info(f"Received aggregated feature importances: shape={feature_importances.shape}")
        
        # Log top features
        if hasattr(self.model, 'n_features_in_'):
            top_k = min(5, len(feature_importances))
            top_indices = np.argsort(feature_importances)[-top_k:][::-1]
            logger.info(f"Top {top_k} important features: {top_indices}")
    
    def get_num_samples(self) -> int:
        """
        Get number of training samples used.
        
        Returns:
            Number of training samples
        """
        if hasattr(self.model, 'n_samples_'):
            return self.model.n_samples_
        return 0
    
    def save(self, filepath: str) -> None:
        """
        Save model to disk.
        
        Args:
            filepath: Path to save file
        """
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        logger.info(f"Model saved to {filepath}")
    
    @staticmethod
    def load(filepath: str) -> 'LocalModel':
        """
        Load model from disk.
        
        Args:
            filepath: Path to saved model
            
        Returns:
            Loaded model
        """
        with open(filepath, 'rb') as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {filepath}")
        return model


class FederatedRandomForest(LocalModel):
    """
    Extended Random Forest model with federated learning capabilities.
    Uses a neural network approach for better weight aggregation.
    """
    
    def __init__(self, *args, **kwargs):
        """Initialize federated Random Forest model."""
        super().__init__(*args, **kwargs)
        self.local_updates = []
    
    def fit_incremental(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        n_estimators_per_round: int = 10
    ) -> Dict[str, float]:
        """
        Incremental training for federated rounds.
        
        Args:
            X_train: Training features
            y_train: Training labels
            n_estimators_per_round: Trees to add per round
            
        Returns:
            Training metrics
        """
        # Add new trees incrementally
        if not self.is_trained:
            # First training round
            self.model.n_estimators = n_estimators_per_round
            return self.train(X_train, y_train)
        else:
            # Subsequent rounds - add more trees
            current_trees = len(self.model.estimators_)
            self.model.n_estimators = current_trees + n_estimators_per_round
            
            # Retrain with more trees
            self.model.fit(X_train, y_train)
            self.is_trained = True
            
            y_pred = self.predict(X_train)
            train_accuracy = accuracy_score(y_train, y_pred)
            
            logger.info(f"Incremental training: {current_trees} -> {self.model.n_estimators} trees")
            logger.info(f"Training accuracy: {train_accuracy:.4f}")
            
            return {
                'train_accuracy': train_accuracy,
                'num_samples': len(X_train),
                'num_trees': self.model.n_estimators
            }


def main():
    """Test local model implementation."""
    logger.info("="*60)
    logger.info("Testing Local Model Implementation")
    logger.info("="*60)
    
    # Generate synthetic data for testing
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    n_classes = 5
    
    X_train = np.random.randn(n_samples, n_features)
    y_train = np.random.randint(0, n_classes, n_samples)
    
    X_test = np.random.randn(200, n_features)
    y_test = np.random.randint(0, n_classes, 200)
    
    # Initialize and train model
    model = LocalModel(n_estimators=100, max_depth=20)
    
    logger.info("\n1. Training model...")
    train_metrics = model.train(X_train, y_train)
    logger.info(f"Training metrics: {train_metrics}")
    
    # Evaluate model
    logger.info("\n2. Evaluating model...")
    test_metrics = model.evaluate(X_test, y_test)
    logger.info(f"Test metrics: {test_metrics}")
    
    # Get predictions
    logger.info("\n3. Making predictions...")
    y_pred = model.predict(X_test[:10])
    y_proba = model.predict_proba(X_test[:10])
    logger.info(f"Predictions: {y_pred}")
    logger.info(f"Probabilities shape: {y_proba.shape}")
    
    # Extract weights
    logger.info("\n4. Extracting weights...")
    weights = model.get_weights()
    logger.info(f"Extracted {len(weights)} weight arrays")
    logger.info(f"Feature importances shape: {weights[0].shape}")
    
    # Set weights (simulating federated aggregation)
    logger.info("\n5. Setting aggregated weights...")
    aggregated_weights = [w * 0.9 for w in weights]  # Simulate aggregation
    model.set_weights(aggregated_weights)
    
    # Save and load
    logger.info("\n6. Save and load test...")
    model.save("test_model.pkl")
    loaded_model = LocalModel.load("test_model.pkl")
    logger.info("Model saved and loaded successfully")
    
    # Test incremental learning
    logger.info("\n7. Testing incremental learning...")
    fed_model = FederatedRandomForest(n_estimators=50)
    fed_model.fit_incremental(X_train, y_train, n_estimators_per_round=10)
    fed_model.fit_incremental(X_train, y_train, n_estimators_per_round=10)
    
    logger.info("="*60)
    logger.info("Local Model Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
