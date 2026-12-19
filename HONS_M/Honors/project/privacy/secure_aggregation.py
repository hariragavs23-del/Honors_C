"""
Secure aggregation implementation using homomorphic encryption.
Allows server to aggregate encrypted model parameters without decryption.
"""

import logging
import numpy as np
from typing import List, Optional, Union
import pickle

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)

# Try to import TenSEAL for homomorphic encryption
try:
    import tenseal as ts
    TENSEAL_AVAILABLE = True
except ImportError:
    TENSEAL_AVAILABLE = False
    logger.warning("TenSEAL not available. Install with: pip install tenseal")


class SecureAggregator:
    """
    Secure aggregation using homomorphic encryption.
    Supports CKKS scheme for approximate computations on encrypted data.
    """
    
    def __init__(
        self,
        poly_modulus_degree: int = 8192,
        coeff_mod_bit_sizes: List[int] = [60, 40, 40, 60],
        global_scale: float = 2**40
    ):
        """
        Initialize secure aggregator.
        
        Args:
            poly_modulus_degree: Polynomial modulus degree (higher = more secure but slower)
            coeff_mod_bit_sizes: Coefficient modulus bit sizes
            global_scale: Global scale for encoding
        """
        if not TENSEAL_AVAILABLE:
            logger.warning("TenSEAL not available. Secure aggregation will be simulated.")
            self.context = None
            return
        
        # Create TenSEAL context
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_modulus_degree,
            coeff_mod_bit_sizes=coeff_mod_bit_sizes
        )
        
        self.context.global_scale = global_scale
        self.context.generate_galois_keys()
        
        # Store public context (no secret key)
        self.public_context = self.context.copy()
        self.public_context.make_context_public()
        
        logger.info(f"Secure Aggregator initialized with CKKS scheme")
        logger.info(f"Poly modulus degree: {poly_modulus_degree}")
        logger.info(f"Security level: {self.context.security_level}")
    
    def encrypt(self, data: np.ndarray) -> Union[bytes, np.ndarray]:
        """
        Encrypt data using homomorphic encryption.
        
        Args:
            data: Input data array
            
        Returns:
            Encrypted data (serialized)
        """
        if not TENSEAL_AVAILABLE or self.context is None:
            # Simulated encryption - just add random mask
            mask = np.random.randn(*data.shape) * 0.01
            return data + mask
        
        # Flatten data for encryption
        flat_data = data.flatten().tolist()
        
        # Encrypt using CKKS
        encrypted = ts.ckks_vector(self.public_context, flat_data)
        
        # Serialize for transmission
        serialized = encrypted.serialize()
        
        logger.debug(f"Encrypted data: shape={data.shape}, size={len(serialized)} bytes")
        
        return serialized
    
    def decrypt(self, encrypted_data: Union[bytes, np.ndarray], shape: tuple) -> np.ndarray:
        """
        Decrypt data using private key.
        
        Args:
            encrypted_data: Encrypted data
            shape: Original shape of data
            
        Returns:
            Decrypted data
        """
        if not TENSEAL_AVAILABLE or self.context is None:
            # Simulated decryption - just return as is
            return encrypted_data.reshape(shape) if isinstance(encrypted_data, np.ndarray) else encrypted_data
        
        # Deserialize
        if isinstance(encrypted_data, bytes):
            encrypted = ts.ckks_vector_from(self.context, encrypted_data)
        else:
            encrypted = encrypted_data
        
        # Decrypt
        decrypted = encrypted.decrypt()
        
        # Reshape to original shape
        result = np.array(decrypted).reshape(shape)
        
        logger.debug(f"Decrypted data: shape={shape}")
        
        return result
    
    def aggregate_encrypted(
        self,
        encrypted_arrays: List[Union[bytes, np.ndarray]],
        weights: Optional[List[float]] = None
    ) -> Union[bytes, np.ndarray]:
        """
        Aggregate encrypted arrays without decryption.
        
        Args:
            encrypted_arrays: List of encrypted arrays
            weights: Optional weights for weighted average
            
        Returns:
            Aggregated encrypted result
        """
        if not encrypted_arrays:
            raise ValueError("No encrypted arrays provided")
        
        if not TENSEAL_AVAILABLE or self.context is None:
            # Simulated aggregation
            if weights is None:
                weights = [1.0 / len(encrypted_arrays)] * len(encrypted_arrays)
            else:
                total_weight = sum(weights)
                weights = [w / total_weight for w in weights]
            
            result = np.zeros_like(encrypted_arrays[0])
            for enc_array, weight in zip(encrypted_arrays, weights):
                result += enc_array * weight
            
            return result
        
        # Normalize weights
        if weights is None:
            weights = [1.0 / len(encrypted_arrays)] * len(encrypted_arrays)
        else:
            total_weight = sum(weights)
            weights = [w / total_weight for w in weights]
        
        # Deserialize first array
        if isinstance(encrypted_arrays[0], bytes):
            aggregated = ts.ckks_vector_from(self.public_context, encrypted_arrays[0])
            aggregated = aggregated * weights[0]
            
            # Add remaining arrays
            for enc_data, weight in zip(encrypted_arrays[1:], weights[1:]):
                encrypted = ts.ckks_vector_from(self.public_context, enc_data)
                encrypted_weighted = encrypted * weight
                aggregated = aggregated + encrypted_weighted
        else:
            # Already deserialized
            aggregated = encrypted_arrays[0] * weights[0]
            for enc_data, weight in zip(encrypted_arrays[1:], weights[1:]):
                aggregated = aggregated + (enc_data * weight)
        
        # Serialize result
        if isinstance(encrypted_arrays[0], bytes):
            result = aggregated.serialize()
        else:
            result = aggregated
        
        logger.info(f"Aggregated {len(encrypted_arrays)} encrypted arrays")
        
        return result
    
    def secure_federated_aggregation(
        self,
        client_parameters: List[List[np.ndarray]],
        client_weights: Optional[List[float]] = None
    ) -> List[np.ndarray]:
        """
        Perform secure aggregation of federated learning parameters.
        
        Args:
            client_parameters: List of parameter lists from each client
            client_weights: Optional weights for each client
            
        Returns:
            Aggregated parameters (decrypted)
        """
        logger.info(f"Performing secure aggregation for {len(client_parameters)} clients...")
        
        num_params = len(client_parameters[0])
        aggregated_params = []
        
        for param_idx in range(num_params):
            # Collect this parameter from all clients
            param_list = [client[param_idx] for client in client_parameters]
            
            # Store original shape
            original_shape = param_list[0].shape
            
            # Encrypt each client's parameter
            encrypted_params = [self.encrypt(param) for param in param_list]
            
            # Aggregate in encrypted space
            aggregated_encrypted = self.aggregate_encrypted(
                encrypted_params,
                weights=client_weights
            )
            
            # Decrypt result
            aggregated_param = self.decrypt(aggregated_encrypted, original_shape)
            
            aggregated_params.append(aggregated_param)
        
        logger.info(f"Secure aggregation complete: {num_params} parameter arrays")
        
        return aggregated_params
    
    def measure_encryption_overhead(
        self,
        data: np.ndarray,
        num_trials: int = 10
    ) -> dict:
        """
        Measure encryption/decryption overhead.
        
        Args:
            data: Sample data
            num_trials: Number of trials for timing
            
        Returns:
            Dictionary with timing statistics
        """
        import time
        
        encryption_times = []
        decryption_times = []
        
        for _ in range(num_trials):
            # Time encryption
            start = time.time()
            encrypted = self.encrypt(data)
            encryption_times.append(time.time() - start)
            
            # Time decryption
            start = time.time()
            decrypted = self.decrypt(encrypted, data.shape)
            decryption_times.append(time.time() - start)
        
        results = {
            'avg_encryption_time': np.mean(encryption_times),
            'avg_decryption_time': np.mean(decryption_times),
            'std_encryption_time': np.std(encryption_times),
            'std_decryption_time': np.std(decryption_times),
            'total_overhead': np.mean(encryption_times) + np.mean(decryption_times)
        }
        
        logger.info(f"Encryption overhead: {results['avg_encryption_time']*1000:.2f} ms")
        logger.info(f"Decryption overhead: {results['avg_decryption_time']*1000:.2f} ms")
        
        return results
    
    def save_context(self, filepath: str) -> None:
        """
        Save encryption context to file.
        
        Args:
            filepath: Path to save file
        """
        if not TENSEAL_AVAILABLE or self.context is None:
            logger.warning("No context to save")
            return
        
        with open(filepath, 'wb') as f:
            f.write(self.context.serialize())
        
        logger.info(f"Context saved to {filepath}")
    
    def load_context(self, filepath: str) -> None:
        """
        Load encryption context from file.
        
        Args:
            filepath: Path to saved context
        """
        if not TENSEAL_AVAILABLE:
            logger.warning("TenSEAL not available")
            return
        
        with open(filepath, 'rb') as f:
            self.context = ts.context_from(f.read())
        
        self.public_context = self.context.copy()
        self.public_context.make_context_public()
        
        logger.info(f"Context loaded from {filepath}")


class MockSecureAggregator:
    """
    Mock secure aggregator for testing without TenSEAL.
    Simulates encryption/decryption with simple masking.
    """
    
    def __init__(self):
        """Initialize mock aggregator."""
        logger.info("Mock Secure Aggregator initialized (for testing)")
    
    def encrypt(self, data: np.ndarray) -> np.ndarray:
        """Mock encryption."""
        return data + np.random.randn(*data.shape) * 0.001
    
    def decrypt(self, encrypted_data: np.ndarray, shape: tuple) -> np.ndarray:
        """Mock decryption."""
        return encrypted_data
    
    def aggregate_encrypted(
        self,
        encrypted_arrays: List[np.ndarray],
        weights: Optional[List[float]] = None
    ) -> np.ndarray:
        """Mock aggregation."""
        if weights is None:
            return np.mean(encrypted_arrays, axis=0)
        else:
            total_weight = sum(weights)
            normalized_weights = [w / total_weight for w in weights]
            result = np.zeros_like(encrypted_arrays[0])
            for arr, weight in zip(encrypted_arrays, normalized_weights):
                result += arr * weight
            return result
    
    def secure_federated_aggregation(
        self,
        client_parameters: List[List[np.ndarray]],
        client_weights: Optional[List[float]] = None
    ) -> List[np.ndarray]:
        """Mock secure aggregation."""
        num_params = len(client_parameters[0])
        aggregated = []
        
        for param_idx in range(num_params):
            params = [client[param_idx] for client in client_parameters]
            encrypted = [self.encrypt(p) for p in params]
            agg = self.aggregate_encrypted(encrypted, client_weights)
            aggregated.append(self.decrypt(agg, params[0].shape))
        
        return aggregated


def main():
    """Test secure aggregation implementation."""
    logger.info("="*60)
    logger.info("Testing Secure Aggregation Implementation")
    logger.info("="*60)
    
    if TENSEAL_AVAILABLE:
        # Test with TenSEAL
        logger.info("\n1. Testing with TenSEAL...")
        aggregator = SecureAggregator()
        
        # Test encryption/decryption
        logger.info("\n2. Testing encryption/decryption...")
        data = np.random.randn(100)
        encrypted = aggregator.encrypt(data)
        decrypted = aggregator.decrypt(encrypted, data.shape)
        
        error = np.mean(np.abs(data - decrypted))
        logger.info(f"Decryption error: {error:.6f}")
        
        # Test aggregation
        logger.info("\n3. Testing encrypted aggregation...")
        arrays = [np.random.randn(50) for _ in range(5)]
        encrypted_arrays = [aggregator.encrypt(arr) for arr in arrays]
        
        agg_encrypted = aggregator.aggregate_encrypted(encrypted_arrays)
        agg_decrypted = aggregator.decrypt(agg_encrypted, arrays[0].shape)
        
        # Compare with plain aggregation
        plain_agg = np.mean(arrays, axis=0)
        agg_error = np.mean(np.abs(plain_agg - agg_decrypted))
        logger.info(f"Aggregation error: {agg_error:.6f}")
        
        # Measure overhead
        logger.info("\n4. Measuring encryption overhead...")
        overhead = aggregator.measure_encryption_overhead(data, num_trials=5)
        logger.info(f"Total overhead: {overhead['total_overhead']*1000:.2f} ms")
        
    else:
        logger.info("\n1. Testing with Mock Aggregator...")
        aggregator = MockSecureAggregator()
    
    # Test federated aggregation (works with both)
    logger.info("\n5. Testing federated secure aggregation...")
    
    # Generate mock client parameters
    num_clients = 3
    num_params = 2
    client_parameters = []
    
    for i in range(num_clients):
        params = [np.random.randn(20) for _ in range(num_params)]
        client_parameters.append(params)
    
    client_weights = [100, 200, 150]
    
    aggregated = aggregator.secure_federated_aggregation(
        client_parameters,
        client_weights
    )
    
    logger.info(f"Aggregated {len(aggregated)} parameter arrays")
    logger.info(f"Result shapes: {[a.shape for a in aggregated]}")
    
    logger.info("="*60)
    logger.info("Secure Aggregation Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
