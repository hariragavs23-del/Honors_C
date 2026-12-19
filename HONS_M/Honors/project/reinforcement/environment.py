"""
Gymnasium-compatible Federated Learning Environment for Reinforcement Learning.

This module implements a custom environment for adaptive privacy-preserving federated learning
that follows the Gymnasium (OpenAI Gym) interface. The environment simulates FL rounds where
an RL agent learns to dynamically adjust privacy parameters (epsilon for differential privacy)
based on the current state of the federated learning system.

Author: Federated Learning Research Team
Date: December 2025
"""

import numpy as np
import logging
from typing import Dict, Tuple, Any, Optional
import gymnasium as gym
from gymnasium import spaces

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FederatedLearningEnvironment(gym.Env):
    """
    Custom Gymnasium environment for federated learning with adaptive privacy.
    
    State Space:
        - accuracy: Current model accuracy [0, 1]
        - privacy_remaining: Remaining privacy budget [0, 1] (normalized)
        - threat_severity: Average threat detection score [0, 1]
        - data_skew: Data distribution skewness across clients [0, 1]
        - round_progress: Progress through training [0, 1]
    
    Action Space:
        - 5 discrete actions corresponding to epsilon values: [0.1, 0.5, 1.0, 2.0, 5.0]
    
    Reward Function:
        - Reward = accuracy_component - 0.3 * privacy_component + 0.5 * threat_bonus
        - Encourages balanced learning between utility and privacy
    
    Termination Conditions:
        - accuracy >= 0.99 (success)
        - privacy_used >= 10.0 (privacy budget exhausted)
        - rounds >= 50 (max episodes)
    """
    
    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 4}
    
    def __init__(
        self,
        render_mode: Optional[str] = None,
        max_rounds: int = 50,
        n_clients: int = 10,
    ):
        """
        Initialize the Federated Learning Environment.
        
        Args:
            render_mode: Rendering mode ('human' or 'rgb_array')
            max_rounds: Maximum number of FL rounds per episode
            n_clients: Number of federated clients in the simulation
        """
        super(FederatedLearningEnvironment, self).__init__()
        
        # Define action and observation space
        # State: [accuracy, privacy_remaining, threat_severity, data_skew, round_progress]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32
        )
        
        # Action: Discrete choice of epsilon values
        self.action_space = spaces.Discrete(5)
        self.epsilon_values = [0.1, 0.5, 1.0, 2.0, 5.0]
        
        # Environment parameters
        self.max_rounds = max_rounds
        self.n_clients = n_clients
        self.render_mode = render_mode
        
        # State variables
        self.current_step = 0
        self.accuracy = 0.5
        self.privacy_budget_total = 10.0  # Total privacy budget
        self.privacy_used = 0.0
        self.threat_severity = 0.5
        self.data_skew = 0.3
        
        # Previous state for computing improvements
        self.prev_accuracy = 0.5
        self.prev_threat_severity = 0.5
        
        # Episode history
        self.episode_rewards = []
        self.episode_actions = []
        
        logger.info("Federated Learning Environment initialized")
    
    def reset(
        self, 
        seed: Optional[int] = None, 
        options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.
        
        Args:
            seed: Random seed for reproducibility
            options: Additional reset options
        
        Returns:
            Tuple of (initial_state, info_dict)
        """
        super().reset(seed=seed)
        
        # Reset state variables
        self.current_step = 0
        self.accuracy = 0.42 + np.random.uniform(-0.03, 0.03)
        self.privacy_used = 0.0
        self.threat_severity = 0.5 + np.random.uniform(-0.1, 0.1)
        skew_anchor = min(0.6, 0.2 + 0.005 * self.n_clients)
        self.data_skew = np.clip(skew_anchor + np.random.uniform(-0.1, 0.1), 0.05, 0.95)
        
        # Store previous values
        self.prev_accuracy = self.accuracy
        self.prev_threat_severity = self.threat_severity
        
        # Clear episode history
        self.episode_rewards = []
        self.episode_actions = []
        
        # Construct initial state
        privacy_remaining = 1.0 - (self.privacy_used / self.privacy_budget_total)
        round_progress = 0.0
        
        state = np.array([
            self.accuracy,
            privacy_remaining,
            self.threat_severity,
            self.data_skew,
            round_progress
        ], dtype=np.float32)
        
        info = {
            'episode': 0,
            'privacy_used': self.privacy_used,
            'round': self.current_step,
            'n_clients': self.n_clients,
        }
        
        logger.info(f"Environment reset - Initial accuracy: {self.accuracy:.3f}, "
                   f"Threat severity: {self.threat_severity:.3f}")
        
        return state, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action index (0-4) corresponding to epsilon values
        
        Returns:
            Tuple of (next_state, reward, terminated, truncated, info)
        """
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}. Must be in range [0, 4]")
        
        # Get epsilon value for this action
        epsilon = self.epsilon_values[action]
        
        # Simulate FL round with differential privacy
        # Higher epsilon = less privacy, more accuracy gain
        # Lower epsilon = more privacy, less accuracy gain
        
        # Privacy cost
        privacy_cost = epsilon * 0.1  # Each round consumes privacy budget
        self.privacy_used += privacy_cost
        
        # Accuracy improvement (influenced by epsilon and data skew)
        # Tuned to avoid trivial early convergence in episode 1
        base_improvement = 0.005 + (epsilon / 5.0) * 0.018
        skew_penalty = self.data_skew * 0.006
        noise = np.random.normal(0, 0.003)
        accuracy_improvement = max(0, base_improvement - skew_penalty + noise)
        
        self.accuracy = min(0.99, self.accuracy + accuracy_improvement)
        
        # Threat detection improvement (benefits from more rounds and better model)
        threat_improvement = np.random.uniform(0.01, 0.03) * (1 + self.accuracy)
        self.threat_severity = max(0.1, self.threat_severity + threat_improvement)
        self.threat_severity = min(0.95, self.threat_severity)  # Cap at 0.95
        
        # Data skew gradually reduces with more training
        self.data_skew = max(0.1, self.data_skew * 0.98)
        
        # Update step counter
        self.current_step += 1
        
        # Compute reward using normalized components
        threat_gain = max(0.0, self.threat_severity - self.prev_threat_severity)
        accuracy_component = (self.accuracy - 0.5) * 10.0
        privacy_component = min(1.0, self.privacy_used / self.privacy_budget_total)
        threat_bonus = threat_gain * 5.0

        reward = accuracy_component - 0.3 * privacy_component + 0.5 * threat_bonus
        
        # Store for next iteration
        self.prev_accuracy = self.accuracy
        self.prev_threat_severity = self.threat_severity
        
        # Record history
        self.episode_rewards.append(reward)
        self.episode_actions.append(action)
        
        # Construct next state
        privacy_remaining = max(0.0, 1.0 - (self.privacy_used / self.privacy_budget_total))
        round_progress = self.current_step / self.max_rounds
        
        next_state = np.array([
            self.accuracy,
            privacy_remaining,
            self.threat_severity,
            self.data_skew,
            round_progress
        ], dtype=np.float32)
        
        # Check termination conditions
        terminated = False
        truncated = False
        
        if self.accuracy >= 0.99:
            terminated = True
            logger.info(f"Episode terminated: Target accuracy reached ({self.accuracy:.3f})")
        elif self.privacy_used >= self.privacy_budget_total:
            terminated = True
            logger.info(f"Episode terminated: Privacy budget exhausted ({self.privacy_used:.3f})")
        elif self.current_step >= self.max_rounds:
            truncated = True
            logger.info(f"Episode truncated: Max rounds reached ({self.current_step})")
        
        # Info dictionary
        info = {
            'episode': len(self.episode_rewards),
            'privacy_used': self.privacy_used,
            'privacy_remaining': privacy_remaining,
            'round': self.current_step,
            'epsilon': epsilon,
            'accuracy': self.accuracy,
            'threat_severity': self.threat_severity,
            'data_skew': self.data_skew,
            'reward': reward,
            'n_clients': self.n_clients,
        }
        
        return next_state, reward, terminated, truncated, info
    
    def update_from_real_metrics(
        self,
        accuracy: float,
        threat_f1_scores: Dict[str, float],
        data_skew: float
    ) -> None:
        """
        Update environment state from real federated learning metrics.
        
        This method allows integration with actual FL training, enabling the RL agent
        to learn from real system performance rather than just simulation.
        
        Args:
            accuracy: Current model accuracy from FL training
            threat_f1_scores: Dictionary of F1 scores for different threat types
            data_skew: Measured data distribution skewness across clients
        """
        try:
            # Update accuracy
            if 0.0 <= accuracy <= 1.0:
                self.prev_accuracy = self.accuracy
                self.accuracy = accuracy
            else:
                logger.warning(f"Invalid accuracy value: {accuracy}, ignoring update")
            
            # Update threat severity (average F1 score)
            if threat_f1_scores:
                avg_f1 = np.mean(list(threat_f1_scores.values()))
                if 0.0 <= avg_f1 <= 1.0:
                    self.prev_threat_severity = self.threat_severity
                    self.threat_severity = avg_f1
                else:
                    logger.warning(f"Invalid F1 score: {avg_f1}, ignoring update")
            
            # Update data skew
            if 0.0 <= data_skew <= 1.0:
                self.data_skew = data_skew
            else:
                logger.warning(f"Invalid data skew: {data_skew}, ignoring update")
            
            logger.info(f"Environment updated from real metrics - "
                       f"Accuracy: {self.accuracy:.3f}, "
                       f"Threat severity: {self.threat_severity:.3f}, "
                       f"Data skew: {self.data_skew:.3f}")
        
        except Exception as e:
            logger.error(f"Error updating environment from real metrics: {e}")
    
    def render(self) -> Optional[np.ndarray]:
        """
        Render the environment state.
        
        Returns:
            RGB array if render_mode='rgb_array', None otherwise
        """
        if self.render_mode is None:
            return None
        
        # Human-readable rendering
        if self.render_mode == 'human':
            print("\n" + "="*60)
            print(f"Federated Learning Environment - Round {self.current_step}/{self.max_rounds}")
            print("="*60)
            print(f"Accuracy:          {self.accuracy:.3f}")
            print(f"Privacy Used:      {self.privacy_used:.3f}/{self.privacy_budget_total}")
            print(f"Privacy Remaining: {1.0 - (self.privacy_used/self.privacy_budget_total):.3f}")
            print(f"Threat Severity:   {self.threat_severity:.3f}")
            print(f"Data Skew:         {self.data_skew:.3f}")
            print(f"Round Progress:    {self.current_step/self.max_rounds:.1%}")
            if self.episode_rewards:
                print(f"Last Reward:       {self.episode_rewards[-1]:.3f}")
                print(f"Total Reward:      {sum(self.episode_rewards):.3f}")
            print("="*60 + "\n")
            return None
        
        # RGB array rendering (placeholder for visualization)
        elif self.render_mode == 'rgb_array':
            # Return a simple RGB representation
            # In a full implementation, this would generate an actual visualization
            return np.zeros((400, 600, 3), dtype=np.uint8)
    
    def close(self) -> None:
        """Clean up environment resources."""
        logger.info("Federated Learning Environment closed")
        pass


def test_environment():
    """Test the Federated Learning Environment."""
    print("\n" + "="*60)
    print("Testing Federated Learning Environment")
    print("="*60 + "\n")
    
    try:
        # Create environment
        env = FederatedLearningEnvironment(render_mode='human')
        print(f"✓ Environment created successfully")
        print(f"  Observation space: {env.observation_space}")
        print(f"  Action space: {env.action_space}")
        print(f"  Epsilon values: {env.epsilon_values}")
        
        # Reset environment
        state, info = env.reset(seed=42)
        print(f"\n✓ Environment reset successfully")
        print(f"  Initial state: {state}")
        print(f"  Info: {info}")
        
        # Run a few steps
        total_reward = 0
        for i in range(5):
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            
            print(f"\n✓ Step {i+1} completed")
            print(f"  Action: {action} (epsilon={env.epsilon_values[action]})")
            print(f"  Reward: {reward:.3f}")
            print(f"  Next state: {next_state}")
            print(f"  Terminated: {terminated}, Truncated: {truncated}")
            
            if terminated or truncated:
                break
        
        print(f"\n✓ Episode completed")
        print(f"  Total reward: {total_reward:.3f}")
        print(f"  Final accuracy: {env.accuracy:.3f}")
        print(f"  Privacy used: {env.privacy_used:.3f}")
        
        # Test real metrics update
        env.update_from_real_metrics(
            accuracy=0.85,
            threat_f1_scores={'ddos': 0.90, 'malware': 0.88, 'intrusion': 0.92},
            data_skew=0.25
        )
        print(f"\n✓ Real metrics update successful")
        
        # Test rendering
        env.render()
        
        env.close()
        
        print("\n" + "="*60)
        print("All tests passed successfully! ✓")
        print("="*60 + "\n")
        
        return True
    
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    test_environment()
