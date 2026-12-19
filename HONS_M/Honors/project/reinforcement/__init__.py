"""
Reinforcement Learning Module for Adaptive Privacy-Preserving Federated Learning
==================================================================================

This module implements Deep Q-Network (DQN) for dynamic epsilon selection in
differential privacy-enabled federated learning.

Key Components:
- FederatedLearningEnvironment: Gymnasium-compatible RL environment
- DQNAgent: Deep Q-Network agent for epsilon selection
- train_rl_agent: Training pipeline
- evaluate_rl_policy: Evaluation framework
"""

from .environment import FederatedLearningEnvironment
from .agent import DQNAgent
from .train_rl import train_rl_agent, evaluate_rl_policy

__all__ = [
    'FederatedLearningEnvironment',
    'DQNAgent',
    'train_rl_agent',
    'evaluate_rl_policy'
]

__version__ = '1.0.0'
__author__ = 'Federated Learning Research Team'
