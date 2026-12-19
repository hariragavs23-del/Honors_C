"""
Differential privacy implementation for federated learning.
Provides privacy-preserving mechanisms for model parameter sharing.
"""

import logging
import numpy as np
from typing import Optional, Tuple, Dict
import warnings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)

# Try to import diffprivlib
try:
    from diffprivlib import mechanisms
    DIFFPRIVLIB_AVAILABLE = True
except ImportError:
    DIFFPRIVLIB_AVAILABLE = False
    logger.warning("diffprivlib not available. Install with: pip install diffprivlib")


class DifferentialPrivacy:
    """
    Differential privacy mechanism for federated learning.
    Implements Gaussian noise mechanism for model parameters.
    """
    
    def __init__(
        self,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        sensitivity: float = 1.0,
        mechanism: str = "gaussian"
    ):
        """
        Initialize differential privacy mechanism.
        
        Args:
            epsilon: Privacy budget (lower = more private)
            delta: Probability of privacy breach
            sensitivity: Sensitivity of the query (L2 norm bound)
            mechanism: Type of noise mechanism ("gaussian" or "laplace")
        """
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
        self.mechanism_type = mechanism
        
        self.epsilon_used = 0.0
        self.num_queries = 0
        
        logger.info(f"Differential Privacy initialized: ε={epsilon}, δ={delta}, "
                   f"sensitivity={sensitivity}, mechanism={mechanism}")
    
    def _compute_noise_scale(self) -> float:
        """
        Compute noise scale based on privacy parameters.
        
        Returns:
            Noise scale (sigma)
        """
        if self.mechanism_type == "gaussian":
            # Gaussian mechanism: σ = sensitivity * sqrt(2 * ln(1.25/δ)) / ε
            sigma = self.sensitivity * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
        elif self.mechanism_type == "laplace":
            # Laplace mechanism: scale = sensitivity / ε
            sigma = self.sensitivity / self.epsilon
        else:
            raise ValueError(f"Unknown mechanism: {self.mechanism_type}")
        
        return sigma
    
    def add_noise(
        self,
        data: np.ndarray,
        epsilon: Optional[float] = None
    ) -> np.ndarray:
        """
        Add differential privacy noise to data.
        
        Args:
            data: Input data array
            epsilon: Custom epsilon for this query (uses default if None)
            
        Returns:
            Noisy data
        """
        if epsilon is None:
            epsilon = self.epsilon
        
        # Temporarily store original epsilon
        orig_epsilon = self.epsilon
        self.epsilon = epsilon
        
        # Compute noise scale
        sigma = self._compute_noise_scale()
        
        # Add noise
        if self.mechanism_type == "gaussian":
            noise = np.random.normal(0, sigma, data.shape)
        elif self.mechanism_type == "laplace":
            noise = np.random.laplace(0, sigma, data.shape)
        
        noisy_data = data + noise
        
        # Update privacy budget tracking
        self.epsilon_used += epsilon
        self.num_queries += 1
        
        # Restore original epsilon
        self.epsilon = orig_epsilon
        
        logger.debug(f"Added {self.mechanism_type} noise: σ={sigma:.6f}, "
                    f"ε used={self.epsilon_used:.6f}")
        
        return noisy_data
    
    def add_noise_to_gradients(
        self,
        gradients: np.ndarray,
        clip_norm: float = 1.0,
        epsilon: Optional[float] = None
    ) -> np.ndarray:
        """
        Add noise to gradients with gradient clipping (DP-SGD).
        
        Args:
            gradients: Gradient array
            clip_norm: Maximum L2 norm for gradient clipping
            epsilon: Privacy budget for this query
            
        Returns:
            Noisy clipped gradients
        """
        # Clip gradients to bound sensitivity
        grad_norm = np.linalg.norm(gradients)
        
        if grad_norm > clip_norm:
            clipped_gradients = gradients * (clip_norm / grad_norm)
            logger.debug(f"Gradient clipped: {grad_norm:.4f} -> {clip_norm:.4f}")
        else:
            clipped_gradients = gradients.copy()
        
        # Update sensitivity based on clipping
        orig_sensitivity = self.sensitivity
        self.sensitivity = clip_norm
        
        # Add noise
        noisy_gradients = self.add_noise(clipped_gradients, epsilon)
        
        # Restore original sensitivity
        self.sensitivity = orig_sensitivity
        
        return noisy_gradients
    
    def get_epsilon_used(self) -> float:
        """
        Get total privacy budget used.
        
        Returns:
            Total epsilon used
        """
        return self.epsilon_used
    
    def get_remaining_budget(self, max_epsilon: float) -> float:
        """
        Get remaining privacy budget.
        
        Args:
            max_epsilon: Maximum allowed epsilon
            
        Returns:
            Remaining epsilon
        """
        return max(0, max_epsilon - self.epsilon_used)
    
    def reset_budget(self) -> None:
        """Reset privacy budget tracking."""
        self.epsilon_used = 0.0
        self.num_queries = 0
        logger.info("Privacy budget reset")
    
    def is_budget_exhausted(self, max_epsilon: float) -> bool:
        """
        Check if privacy budget is exhausted.
        
        Args:
            max_epsilon: Maximum allowed epsilon
            
        Returns:
            True if budget exhausted
        """
        return self.epsilon_used >= max_epsilon
    
    def compose_privacy(
        self,
        epsilons: list,
        deltas: list,
        composition_type: str = "basic"
    ) -> Tuple[float, float]:
        """
        Compute composed privacy guarantees.
        
        Args:
            epsilons: List of epsilon values
            deltas: List of delta values
            composition_type: Type of composition ("basic", "advanced", or "renyi")
            
        Returns:
            Tuple of (composed_epsilon, composed_delta)
        """
        if composition_type == "basic":
            # Basic composition: ε = Σε_i, δ = Σδ_i
            composed_epsilon = sum(epsilons)
            composed_delta = sum(deltas)
        
        elif composition_type == "advanced":
            # Advanced composition theorem (simplified)
            k = len(epsilons)
            eps_prime = sum(epsilons)
            delta_prime = sum(deltas)
            
            # Advanced bound
            composed_epsilon = eps_prime * np.sqrt(2 * k * np.log(1 / delta_prime))
            composed_delta = delta_prime * k
        
        else:
            logger.warning(f"Unknown composition type: {composition_type}. Using basic.")
            composed_epsilon = sum(epsilons)
            composed_delta = sum(deltas)
        
        logger.info(f"Privacy composition ({composition_type}): "
                   f"ε={composed_epsilon:.4f}, δ={composed_delta:.2e}")
        
        return composed_epsilon, composed_delta


class AdaptiveDifferentialPrivacy(DifferentialPrivacy):
    """
    Adaptive differential privacy that adjusts noise based on training progress.
    """
    
    def __init__(
        self,
        initial_epsilon: float = 1.0,
        final_epsilon: float = 0.1,
        total_rounds: int = 50,
        **kwargs
    ):
        """
        Initialize adaptive DP.
        
        Args:
            initial_epsilon: Starting epsilon value
            final_epsilon: Ending epsilon value
            total_rounds: Total number of training rounds
            **kwargs: Additional arguments for base class
        """
        super().__init__(epsilon=initial_epsilon, **kwargs)
        
        self.initial_epsilon = initial_epsilon
        self.final_epsilon = final_epsilon
        self.total_rounds = total_rounds
        self.current_round = 0
        
        logger.info(f"Adaptive DP: ε {initial_epsilon} -> {final_epsilon} over {total_rounds} rounds")
    
    def update_round(self, round_num: int) -> None:
        """
        Update privacy budget for current round.
        
        Args:
            round_num: Current round number
        """
        self.current_round = round_num
        
        # Linear decay of epsilon
        progress = min(1.0, round_num / self.total_rounds)
        self.epsilon = self.initial_epsilon - (self.initial_epsilon - self.final_epsilon) * progress
        
        logger.debug(f"Round {round_num}: ε={self.epsilon:.4f}")
    
    def get_current_epsilon(self) -> float:
        """
        Get epsilon for current round.
        
        Returns:
            Current epsilon value
        """
        return self.epsilon


class PrivacyAccountant:
    """
    Track and manage privacy budget across multiple operations.
    """
    
    def __init__(
        self,
        max_epsilon: float = 10.0,
        max_delta: float = 1e-5
    ):
        """
        Initialize privacy accountant.
        
        Args:
            max_epsilon: Maximum allowed epsilon
            max_delta: Maximum allowed delta
        """
        self.max_epsilon = max_epsilon
        self.max_delta = max_delta
        
        self.epsilon_history = []
        self.delta_history = []
        self.operation_history = []
        
        logger.info(f"Privacy Accountant: max_ε={max_epsilon}, max_δ={max_delta}")
    
    def add_operation(
        self,
        operation_name: str,
        epsilon: float,
        delta: float
    ) -> bool:
        """
        Record a privacy-consuming operation.
        
        Args:
            operation_name: Name of the operation
            epsilon: Epsilon used
            delta: Delta used
            
        Returns:
            True if operation allowed, False if budget exceeded
        """
        total_epsilon = sum(self.epsilon_history) + epsilon
        total_delta = sum(self.delta_history) + delta
        
        if total_epsilon > self.max_epsilon:
            logger.warning(f"Privacy budget exceeded! ε={total_epsilon:.4f} > {self.max_epsilon}")
            return False
        
        if total_delta > self.max_delta:
            logger.warning(f"Delta budget exceeded! δ={total_delta:.2e} > {self.max_delta}")
            return False
        
        # Record operation
        self.epsilon_history.append(epsilon)
        self.delta_history.append(delta)
        self.operation_history.append(operation_name)
        
        logger.info(f"Operation '{operation_name}': ε={epsilon:.4f}, "
                   f"Total: ε={total_epsilon:.4f}/{self.max_epsilon}")
        
        return True
    
    def get_total_budget_used(self) -> Tuple[float, float]:
        """
        Get total privacy budget used.
        
        Returns:
            Tuple of (total_epsilon, total_delta)
        """
        return sum(self.epsilon_history), sum(self.delta_history)
    
    def get_remaining_budget(self) -> Tuple[float, float]:
        """
        Get remaining privacy budget.
        
        Returns:
            Tuple of (remaining_epsilon, remaining_delta)
        """
        used_epsilon, used_delta = self.get_total_budget_used()
        return (self.max_epsilon - used_epsilon, self.max_delta - used_delta)
    
    def generate_report(self) -> str:
        """
        Generate privacy budget report.
        
        Returns:
            Report string
        """
        used_epsilon, used_delta = self.get_total_budget_used()
        
        report = []
        report.append("="*60)
        report.append("PRIVACY BUDGET REPORT")
        report.append("="*60)
        report.append(f"Total Operations: {len(self.operation_history)}")
        report.append(f"Epsilon Used: {used_epsilon:.4f} / {self.max_epsilon}")
        report.append(f"Delta Used: {used_delta:.2e} / {self.max_delta}")
        report.append(f"Budget Remaining: ε={self.max_epsilon - used_epsilon:.4f}, "
                     f"δ={self.max_delta - used_delta:.2e}")
        report.append("")
        report.append("Operation History:")
        for i, (op, eps, dlt) in enumerate(zip(
            self.operation_history,
            self.epsilon_history,
            self.delta_history
        )):
            report.append(f"  {i+1}. {op}: ε={eps:.4f}, δ={dlt:.2e}")
        report.append("="*60)
        
        return "\n".join(report)


def main():
    """Test differential privacy implementation."""
    logger.info("="*60)
    logger.info("Testing Differential Privacy Implementation")
    logger.info("="*60)
    
    # Test basic DP
    logger.info("\n1. Testing Basic Differential Privacy...")
    dp = DifferentialPrivacy(epsilon=1.0, delta=1e-5, sensitivity=1.0)
    
    # Generate test data
    data = np.random.randn(100)
    noisy_data = dp.add_noise(data)
    
    logger.info(f"Original mean: {np.mean(data):.4f}")
    logger.info(f"Noisy mean: {np.mean(noisy_data):.4f}")
    logger.info(f"Noise magnitude: {np.mean(np.abs(data - noisy_data)):.4f}")
    logger.info(f"Epsilon used: {dp.get_epsilon_used():.4f}")
    
    # Test gradient noise
    logger.info("\n2. Testing Gradient Noise with Clipping...")
    gradients = np.random.randn(50) * 5  # Large gradients
    noisy_grads = dp.add_noise_to_gradients(gradients, clip_norm=1.0)
    
    logger.info(f"Original gradient norm: {np.linalg.norm(gradients):.4f}")
    logger.info(f"Noisy gradient norm: {np.linalg.norm(noisy_grads):.4f}")
    
    # Test adaptive DP
    logger.info("\n3. Testing Adaptive Differential Privacy...")
    adaptive_dp = AdaptiveDifferentialPrivacy(
        initial_epsilon=2.0,
        final_epsilon=0.1,
        total_rounds=10
    )
    
    for round_num in range(1, 6):
        adaptive_dp.update_round(round_num)
        data_r = np.random.randn(10)
        noisy_r = adaptive_dp.add_noise(data_r)
        logger.info(f"Round {round_num}: ε={adaptive_dp.get_current_epsilon():.4f}")
    
    # Test privacy composition
    logger.info("\n4. Testing Privacy Composition...")
    epsilons = [0.1, 0.2, 0.15, 0.3]
    deltas = [1e-6, 1e-6, 1e-6, 1e-6]
    
    composed_eps, composed_delta = dp.compose_privacy(epsilons, deltas, "basic")
    logger.info(f"Basic composition: ε={composed_eps:.4f}, δ={composed_delta:.2e}")
    
    # Test privacy accountant
    logger.info("\n5. Testing Privacy Accountant...")
    accountant = PrivacyAccountant(max_epsilon=5.0, max_delta=1e-5)
    
    accountant.add_operation("Round 1 Training", 0.5, 1e-6)
    accountant.add_operation("Round 2 Training", 0.6, 1e-6)
    accountant.add_operation("Round 3 Training", 0.7, 1e-6)
    
    report = accountant.generate_report()
    print("\n" + report)
    
    logger.info("="*60)
    logger.info("Differential Privacy Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
