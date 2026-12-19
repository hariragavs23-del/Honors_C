"""
Federated client implementation for IIoT threat detection.
Compatible with Flower (flwr) framework.
"""

import logging
import numpy as np
import pickle
from typing import Dict, List, Tuple, Optional
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)

# Flower framework imports
try:
    import flwr as fl
    from flwr.common import (
        Parameters,
        Scalar,
        FitRes,
        EvaluateRes,
        Status,
        Code,
        ndarrays_to_parameters,
        parameters_to_ndarrays
    )
    FLOWER_AVAILABLE = True
except ImportError:
    FLOWER_AVAILABLE = False
    logger.warning("Flower framework not available. Install with: pip install flwr")


class IIoTClient(fl.client.NumPyClient if FLOWER_AVAILABLE else object):
    """Federated learning client for IIoT threat detection."""
    
    def __init__(
        self,
        client_id: int,
        model,
        data_path: str = "data/processed/",
        use_preprocessed: bool = True
    ):
        """
        Initialize IIoT client.
        
        Args:
            client_id: Unique client identifier
            model: Local model instance
            data_path: Path to client data
            use_preprocessed: Whether to use preprocessed data
        """
        if not FLOWER_AVAILABLE:
            logger.warning("Flower not available. Client will have limited functionality.")
        
        self.client_id = client_id
        self.model = model
        self.data_path = Path(data_path)
        self.use_preprocessed = use_preprocessed
        
        # Load client data
        self._load_data()
        
        logger.info(f"Client {client_id} initialized with {len(self.X_train)} training samples")
    
    def _load_data(self) -> None:
        """Load client's local data."""
        if self.use_preprocessed:
            data_file = self.data_path / f"client_{self.client_id}_preprocessed.pkl"
        else:
            data_file = self.data_path / f"client_{self.client_id}.pkl"
        
        if not data_file.exists():
            raise FileNotFoundError(f"Client data not found: {data_file}")
        
        with open(data_file, 'rb') as f:
            data = pickle.load(f)
        
        self.X_train, self.y_train = data['train']
        self.X_test, self.y_test = data['test']
        
        logger.info(f"Client {self.client_id} loaded: "
                   f"Train={len(self.X_train)}, Test={len(self.X_test)}")
    
    def get_parameters(self, config: Optional[Dict] = None) -> List[np.ndarray]:
        """
        Get model parameters.
        
        Args:
            config: Configuration dictionary
            
        Returns:
            List of model parameters
        """
        return self.model.get_weights()
    
    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Scalar]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Scalar]]:
        """
        Train model on local data.
        
        Args:
            parameters: Model parameters from server
            config: Training configuration
            
        Returns:
            Tuple of (updated_parameters, num_samples, metrics)
        """
        logger.info(f"Client {self.client_id}: Starting training round...")
        
        # Set model parameters
        if parameters:
            self.model.set_weights(parameters)
        
        # Train model
        train_metrics = self.model.train(self.X_train, self.y_train)
        
        # Get updated parameters
        updated_parameters = self.model.get_weights()
        
        # Prepare metrics
        metrics = {
            "train_accuracy": float(train_metrics.get('train_accuracy', 0.0)),
            "num_samples": int(len(self.X_train))
        }
        
        logger.info(f"Client {self.client_id}: Training complete. "
                   f"Accuracy={metrics['train_accuracy']:.4f}")
        
        return updated_parameters, len(self.X_train), metrics
    
    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Scalar]
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        """
        Evaluate model on local test data.
        
        Args:
            parameters: Model parameters from server
            config: Evaluation configuration
            
        Returns:
            Tuple of (loss, num_samples, metrics)
        """
        logger.info(f"Client {self.client_id}: Starting evaluation...")
        
        # Set model parameters
        if parameters:
            self.model.set_weights(parameters)
        
        # Evaluate model
        eval_metrics = self.model.evaluate(self.X_test, self.y_test)
        
        # Calculate loss (1 - accuracy as a simple loss metric)
        loss = 1.0 - eval_metrics.get('test_accuracy', 0.0)
        
        # Prepare metrics
        metrics = {
            "test_accuracy": float(eval_metrics.get('test_accuracy', 0.0)),
            "num_samples": int(len(self.X_test))
        }
        
        logger.info(f"Client {self.client_id}: Evaluation complete. "
                   f"Accuracy={metrics['test_accuracy']:.4f}")
        
        return loss, len(self.X_test), metrics


class PrivacyPreservingClient(IIoTClient if FLOWER_AVAILABLE else object):
    """
    Privacy-preserving federated client with differential privacy.
    """
    
    def __init__(
        self,
        client_id: int,
        model,
        data_path: str = "data/processed/",
        use_preprocessed: bool = True,
        dp_mechanism=None,
        secure_aggregator=None
    ):
        """
        Initialize privacy-preserving client.
        
        Args:
            client_id: Unique client identifier
            model: Local model instance
            data_path: Path to client data
            use_preprocessed: Whether to use preprocessed data
            dp_mechanism: Differential privacy mechanism
            secure_aggregator: Secure aggregation mechanism
        """
        if FLOWER_AVAILABLE:
            super().__init__(client_id, model, data_path, use_preprocessed)
        
        self.dp_mechanism = dp_mechanism
        self.secure_aggregator = secure_aggregator
        
        logger.info(f"Privacy-preserving client {client_id} initialized")
    
    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Scalar]
    ) -> Tuple[List[np.ndarray], int, Dict[str, Scalar]]:
        """
        Train model with privacy-preserving mechanisms.
        
        Args:
            parameters: Model parameters from server
            config: Training configuration
            
        Returns:
            Tuple of (private_parameters, num_samples, metrics)
        """
        # Normal training
        updated_parameters, num_samples, metrics = super().fit(parameters, config)
        
        # Apply differential privacy if enabled
        if self.dp_mechanism is not None:
            logger.info(f"Client {self.client_id}: Applying differential privacy...")
            
            private_parameters = []
            for param in updated_parameters:
                # Add noise to parameters
                noisy_param = self.dp_mechanism.add_noise(param)
                private_parameters.append(noisy_param)
            
            # Update privacy budget
            epsilon_used = self.dp_mechanism.get_epsilon_used()
            metrics['epsilon_used'] = float(epsilon_used)
            
            logger.info(f"Client {self.client_id}: DP applied. ε used={epsilon_used:.4f}")
            
            updated_parameters = private_parameters
        
        # Apply secure aggregation if enabled
        if self.secure_aggregator is not None:
            logger.info(f"Client {self.client_id}: Encrypting parameters...")
            
            encrypted_parameters = []
            for param in updated_parameters:
                encrypted_param = self.secure_aggregator.encrypt(param)
                encrypted_parameters.append(encrypted_param)
            
            updated_parameters = encrypted_parameters
        
        return updated_parameters, num_samples, metrics


def create_client_fn(
    client_id: int,
    model_class,
    model_params: Dict,
    data_path: str = "data/processed/",
    use_privacy: bool = False,
    dp_mechanism=None,
    secure_aggregator=None
):
    """
    Factory function to create client instances.
    
    Args:
        client_id: Client ID
        model_class: Model class to instantiate
        model_params: Model initialization parameters
        data_path: Path to data
        use_privacy: Whether to use privacy-preserving client
        dp_mechanism: Differential privacy mechanism
        secure_aggregator: Secure aggregation mechanism
        
    Returns:
        Client instance
    """
    # Create model instance
    model = model_class(**model_params)
    
    # Create appropriate client
    if use_privacy:
        if not FLOWER_AVAILABLE:
            logger.error("Flower framework required for federated learning")
            return None
        
        client = PrivacyPreservingClient(
            client_id=client_id,
            model=model,
            data_path=data_path,
            dp_mechanism=dp_mechanism,
            secure_aggregator=secure_aggregator
        )
    else:
        if not FLOWER_AVAILABLE:
            logger.error("Flower framework required for federated learning")
            return None
        
        client = IIoTClient(
            client_id=client_id,
            model=model,
            data_path=data_path
        )
    
    return client


def start_client(
    server_address: str,
    client_id: int,
    model_class,
    model_params: Dict,
    data_path: str = "data/processed/",
    use_privacy: bool = False
) -> None:
    """
    Start a federated learning client.
    
    Args:
        server_address: Server address (e.g., "localhost:8080")
        client_id: Client ID
        model_class: Model class
        model_params: Model parameters
        data_path: Data path
        use_privacy: Whether to use privacy
    """
    if not FLOWER_AVAILABLE:
        logger.error("Flower framework is required to start client")
        return
    
    logger.info("="*60)
    logger.info(f"Starting Client {client_id}")
    logger.info(f"Connecting to server: {server_address}")
    logger.info("="*60)
    
    # Create client
    client = create_client_fn(
        client_id=client_id,
        model_class=model_class,
        model_params=model_params,
        data_path=data_path,
        use_privacy=use_privacy
    )
    
    # Start client
    try:
        fl.client.start_numpy_client(
            server_address=server_address,
            client=client
        )
    except Exception as e:
        logger.error(f"Error starting client: {e}")


def main():
    """Test client implementation."""
    if not FLOWER_AVAILABLE:
        logger.error("Flower framework not available. Cannot test client.")
        return
    
    logger.info("="*60)
    logger.info("Testing IIoT Client Implementation")
    logger.info("="*60)
    
    # Generate test data
    from models.local_model import LocalModel
    
    # Create mock data files
    logger.info("\n1. Creating mock data...")
    data_path = Path("data/processed/")
    
    for client_id in range(2):
        X_train = np.random.randn(500, 20)
        y_train = np.random.randint(0, 5, 500)
        X_test = np.random.randn(100, 20)
        y_test = np.random.randint(0, 5, 100)
        
        data = {
            'train': (X_train, y_train),
            'test': (X_test, y_test)
        }
        
        with open(data_path / f"client_{client_id}_preprocessed.pkl", 'wb') as f:
            pickle.dump(data, f)
    
    # Test client creation
    logger.info("\n2. Creating clients...")
    model_params = {'n_estimators': 50, 'max_depth': 10}
    
    client_0 = create_client_fn(
        client_id=0,
        model_class=LocalModel,
        model_params=model_params,
        use_privacy=False
    )
    
    client_1 = create_client_fn(
        client_id=1,
        model_class=LocalModel,
        model_params=model_params,
        use_privacy=False
    )
    
    # Test get_parameters
    logger.info("\n3. Getting parameters...")
    params_0 = client_0.get_parameters()
    logger.info(f"Client 0 parameters: {len(params_0)} arrays")
    
    # Test fit
    logger.info("\n4. Testing fit...")
    config = {}
    updated_params, num_samples, metrics = client_0.fit(params_0, config)
    logger.info(f"Fit results: num_samples={num_samples}, metrics={metrics}")
    
    # Test evaluate
    logger.info("\n5. Testing evaluate...")
    loss, num_samples, metrics = client_0.evaluate(updated_params, config)
    logger.info(f"Evaluation: loss={loss:.4f}, metrics={metrics}")
    
    logger.info("="*60)
    logger.info("Client Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
