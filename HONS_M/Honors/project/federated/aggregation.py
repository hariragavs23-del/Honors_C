"""
Aggregation functions for federated learning.
Implements FedAvg and custom weighted aggregation strategies.
"""

import logging
import numpy as np
from typing import List, Tuple, Optional, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def federated_averaging(
    client_parameters: List[List[np.ndarray]],
    client_weights: Optional[List[int]] = None
) -> List[np.ndarray]:
    """
    Perform Federated Averaging (FedAvg) on client parameters.
    
    Args:
        client_parameters: List of parameter lists from each client
        client_weights: Optional weights for each client (e.g., dataset sizes)
        
    Returns:
        Aggregated parameters
    """
    if not client_parameters:
        raise ValueError("No client parameters provided")
    
    num_clients = len(client_parameters)
    
    # If no weights provided, use uniform weights
    if client_weights is None:
        client_weights = [1.0] * num_clients
    
    # Normalize weights
    total_weight = sum(client_weights)
    normalized_weights = [w / total_weight for w in client_weights]
    
    logger.info(f"Aggregating {num_clients} clients with weights: "
               f"{[f'{w:.3f}' for w in normalized_weights]}")
    
    # Get number of parameter arrays
    num_params = len(client_parameters[0])
    
    # Aggregate each parameter array
    aggregated = []
    for param_idx in range(num_params):
        # Weighted average of this parameter across all clients
        weighted_param = np.zeros_like(client_parameters[0][param_idx])
        
        for client_idx, params in enumerate(client_parameters):
            weighted_param += params[param_idx] * normalized_weights[client_idx]
        
        aggregated.append(weighted_param)
    
    logger.info(f"Aggregated {num_params} parameter arrays")
    
    return aggregated


def weighted_averaging(
    client_parameters: List[List[np.ndarray]],
    client_sizes: List[int]
) -> List[np.ndarray]:
    """
    Weighted averaging based on client dataset sizes.
    
    Args:
        client_parameters: List of parameter lists from each client
        client_sizes: Dataset size for each client
        
    Returns:
        Aggregated parameters
    """
    return federated_averaging(client_parameters, client_sizes)


def secure_aggregation(
    client_parameters: List[List[np.ndarray]],
    client_weights: Optional[List[int]] = None,
    decrypt_fn=None
) -> List[np.ndarray]:
    """
    Secure aggregation with encrypted parameters.
    
    Args:
        client_parameters: Encrypted parameters from clients
        client_weights: Optional weights
        decrypt_fn: Function to decrypt aggregated parameters
        
    Returns:
        Decrypted aggregated parameters
    """
    logger.info("Performing secure aggregation...")
    
    # If parameters are encrypted, aggregate in encrypted space
    # This is a simplified version - real implementation would use homomorphic encryption
    
    # Aggregate encrypted parameters
    aggregated = federated_averaging(client_parameters, client_weights)
    
    # Decrypt if decrypt function provided
    if decrypt_fn is not None:
        logger.info("Decrypting aggregated parameters...")
        aggregated = [decrypt_fn(param) for param in aggregated]
    
    return aggregated


def median_aggregation(
    client_parameters: List[List[np.ndarray]]
) -> List[np.ndarray]:
    """
    Coordinate-wise median aggregation (robust to outliers).
    
    Args:
        client_parameters: List of parameter lists from each client
        
    Returns:
        Aggregated parameters using median
    """
    logger.info(f"Performing median aggregation on {len(client_parameters)} clients...")
    
    if not client_parameters:
        raise ValueError("No client parameters provided")
    
    num_params = len(client_parameters[0])
    aggregated = []
    
    for param_idx in range(num_params):
        # Stack parameters from all clients
        stacked = np.stack([
            client_params[param_idx] for client_params in client_parameters
        ])
        
        # Take median across clients (axis=0)
        median_param = np.median(stacked, axis=0)
        aggregated.append(median_param)
    
    logger.info(f"Median aggregation complete: {num_params} parameter arrays")
    
    return aggregated


def trimmed_mean_aggregation(
    client_parameters: List[List[np.ndarray]],
    trim_ratio: float = 0.1
) -> List[np.ndarray]:
    """
    Trimmed mean aggregation (removes outliers before averaging).
    
    Args:
        client_parameters: List of parameter lists from each client
        trim_ratio: Fraction of extreme values to remove (from each side)
        
    Returns:
        Aggregated parameters using trimmed mean
    """
    logger.info(f"Performing trimmed mean aggregation (trim={trim_ratio})...")
    
    if not client_parameters:
        raise ValueError("No client parameters provided")
    
    num_clients = len(client_parameters)
    num_to_trim = int(num_clients * trim_ratio)
    
    num_params = len(client_parameters[0])
    aggregated = []
    
    for param_idx in range(num_params):
        # Stack parameters from all clients
        stacked = np.stack([
            client_params[param_idx] for client_params in client_parameters
        ])
        
        # Sort along client axis
        sorted_params = np.sort(stacked, axis=0)
        
        # Remove extreme values
        if num_to_trim > 0:
            trimmed = sorted_params[num_to_trim:-num_to_trim]
        else:
            trimmed = sorted_params
        
        # Take mean
        mean_param = np.mean(trimmed, axis=0)
        aggregated.append(mean_param)
    
    logger.info(f"Trimmed mean aggregation complete: {num_params} parameter arrays")
    
    return aggregated


def adaptive_aggregation(
    client_parameters: List[List[np.ndarray]],
    client_accuracies: List[float],
    min_accuracy: float = 0.5
) -> List[np.ndarray]:
    """
    Adaptive aggregation that weights clients by their performance.
    
    Args:
        client_parameters: List of parameter lists from each client
        client_accuracies: Accuracy of each client
        min_accuracy: Minimum accuracy threshold
        
    Returns:
        Aggregated parameters weighted by performance
    """
    logger.info(f"Performing adaptive aggregation with accuracy weighting...")
    
    # Filter out low-performing clients
    valid_clients = []
    valid_weights = []
    
    for params, accuracy in zip(client_parameters, client_accuracies):
        if accuracy >= min_accuracy:
            valid_clients.append(params)
            # Use accuracy as weight (can also use accuracy squared for stronger weighting)
            valid_weights.append(accuracy)
    
    if not valid_clients:
        logger.warning("No clients meet minimum accuracy threshold. Using all clients.")
        valid_clients = client_parameters
        valid_weights = client_accuracies
    
    logger.info(f"Using {len(valid_clients)}/{len(client_parameters)} clients "
               f"with accuracies: {[f'{w:.3f}' for w in valid_weights]}")
    
    return federated_averaging(valid_clients, valid_weights)


def check_convergence(
    history: List[float],
    window_size: int = 5,
    threshold: float = 0.001
) -> bool:
    """
    Check if training has converged.
    
    Args:
        history: List of metric values (e.g., accuracies)
        window_size: Number of recent values to check
        threshold: Maximum change to consider converged
        
    Returns:
        True if converged, False otherwise
    """
    if len(history) < window_size + 1:
        return False
    
    recent_values = history[-window_size:]
    changes = [abs(recent_values[i] - recent_values[i-1]) 
               for i in range(1, len(recent_values))]
    
    avg_change = np.mean(changes)
    
    converged = avg_change < threshold
    
    if converged:
        logger.info(f"Convergence detected: avg change={avg_change:.6f} < {threshold}")
    
    return converged


class AggregationStrategy:
    """
    Wrapper class for different aggregation strategies.
    """
    
    def __init__(
        self,
        strategy: str = "fedavg",
        **kwargs
    ):
        """
        Initialize aggregation strategy.
        
        Args:
            strategy: Strategy name ("fedavg", "weighted", "median", "trimmed", "adaptive")
            **kwargs: Additional strategy-specific parameters
        """
        self.strategy = strategy
        self.kwargs = kwargs
        
        self.strategy_map = {
            "fedavg": federated_averaging,
            "weighted": weighted_averaging,
            "median": median_aggregation,
            "trimmed": trimmed_mean_aggregation,
            "adaptive": adaptive_aggregation,
            "secure": secure_aggregation
        }
        
        if strategy not in self.strategy_map:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        logger.info(f"Aggregation strategy initialized: {strategy}")
    
    def aggregate(
        self,
        client_parameters: List[List[np.ndarray]],
        **runtime_kwargs
    ) -> List[np.ndarray]:
        """
        Perform aggregation using selected strategy.
        
        Args:
            client_parameters: Parameters from clients
            **runtime_kwargs: Runtime-specific parameters
            
        Returns:
            Aggregated parameters
        """
        # Merge initialization and runtime kwargs
        all_kwargs = {**self.kwargs, **runtime_kwargs}
        
        # Get aggregation function
        agg_fn = self.strategy_map[self.strategy]
        
        # Perform aggregation
        return agg_fn(client_parameters, **all_kwargs)


def main():
    """Test aggregation functions."""
    logger.info("="*60)
    logger.info("Testing Aggregation Functions")
    logger.info("="*60)
    
    # Generate mock client parameters
    np.random.seed(42)
    num_clients = 5
    num_params = 3
    
    client_parameters = []
    for i in range(num_clients):
        params = [np.random.randn(10) for _ in range(num_params)]
        client_parameters.append(params)
    
    client_sizes = [100, 200, 150, 120, 180]
    client_accuracies = [0.85, 0.90, 0.75, 0.88, 0.92]
    
    # Test FedAvg
    logger.info("\n1. Testing Federated Averaging...")
    aggregated = federated_averaging(client_parameters)
    logger.info(f"Result shapes: {[a.shape for a in aggregated]}")
    
    # Test weighted averaging
    logger.info("\n2. Testing Weighted Averaging...")
    weighted_agg = weighted_averaging(client_parameters, client_sizes)
    logger.info(f"Result shapes: {[a.shape for a in weighted_agg]}")
    
    # Test median aggregation
    logger.info("\n3. Testing Median Aggregation...")
    median_agg = median_aggregation(client_parameters)
    logger.info(f"Result shapes: {[a.shape for a in median_agg]}")
    
    # Test trimmed mean
    logger.info("\n4. Testing Trimmed Mean Aggregation...")
    trimmed_agg = trimmed_mean_aggregation(client_parameters, trim_ratio=0.1)
    logger.info(f"Result shapes: {[a.shape for a in trimmed_agg]}")
    
    # Test adaptive aggregation
    logger.info("\n5. Testing Adaptive Aggregation...")
    adaptive_agg = adaptive_aggregation(client_parameters, client_accuracies)
    logger.info(f"Result shapes: {[a.shape for a in adaptive_agg]}")
    
    # Test convergence checking
    logger.info("\n6. Testing Convergence Check...")
    history = [0.70, 0.75, 0.80, 0.82, 0.83, 0.835, 0.836, 0.837]
    converged = check_convergence(history, window_size=4, threshold=0.01)
    logger.info(f"Converged: {converged}")
    
    # Test strategy wrapper
    logger.info("\n7. Testing AggregationStrategy...")
    strategy = AggregationStrategy(strategy="weighted")
    result = strategy.aggregate(client_parameters, client_weights=client_sizes)
    logger.info(f"Strategy result shapes: {[r.shape for r in result]}")
    
    logger.info("="*60)
    logger.info("Aggregation Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
