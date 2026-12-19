"""
Training and Evaluation Functions for Reinforcement Learning Agent.

This module provides comprehensive training and evaluation capabilities for the DQN agent
in the federated learning environment, including checkpointing, visualization, and
integration with the broader federated learning system.

Author: Federated Learning Research Team
Date: December 2025
"""

import numpy as np
import logging
import yaml
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import json

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logging.warning("Matplotlib not available. Plotting disabled.")

# Handle imports for both direct execution and module import
try:
    from reinforcement.environment import FederatedLearningEnvironment
    from reinforcement.agent import DQNAgent
    from privacy.privacy_accountant import RenyiPrivacyAccountant
except ModuleNotFoundError:
    # If running directly from reinforcement directory
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from reinforcement.environment import FederatedLearningEnvironment
    from reinforcement.agent import DQNAgent
    from privacy.privacy_accountant import RenyiPrivacyAccountant

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Configuration dictionary
    """
    try:
        # Handle relative paths
        if not os.path.isabs(config_path):
            # Try to find project root
            current_dir = Path(__file__).parent
            project_root = current_dir.parent
            config_path = project_root / config_path
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        logger.info(f"Configuration loaded from {config_path}")
        return config
    
    except FileNotFoundError:
        logger.warning(f"Config file not found: {config_path}. Using default parameters.")
        return get_default_config()
    
    except Exception as e:
        logger.error(f"Error loading config: {e}. Using default parameters.")
        return get_default_config()


def get_default_config() -> Dict[str, Any]:
    """
    Get default configuration parameters.
    
    Returns:
        Default configuration dictionary
    """
    return {
        'reinforcement_learning': {
            'num_episodes': 200,
            'max_rounds_per_episode': 50,
            'learning_rate': 0.001,
            'gamma': 0.95,
            'epsilon_start': 1.0,
            'epsilon_end': 0.05,
            'epsilon_decay': 0.9995,
            'buffer_size': 10000,
            'batch_size': 64,
            'target_update_frequency': 10,
            'train_frequency': 4,
            'checkpoint_frequency': 20,
            'evaluation_episodes': 10
        },
        'paths': {
            'models': 'results/models',
            'logs': 'logs',
            'figures': 'results/figures'
        }
    }


def train_rl_agent(
    num_episodes: Optional[int] = None,
    config_path: str = "config/config.yaml",
    save_dir: Optional[str] = None,
    verbose: bool = True,
    seed: Optional[int] = None,
    n_clients: int = 10,
) -> Tuple[DQNAgent, Dict[str, List[float]]]:
    """
    Main training loop for the RL agent.
    
    This function trains a DQN agent to learn optimal privacy parameter selection
    for federated learning. It includes:
    - Episode-based training with experience replay
    - Periodic target network updates
    - Checkpointing for fault tolerance
    - Training curve visualization
    - Best model saving based on average reward
    
    Args:
        num_episodes: Number of training episodes (overrides config)
        config_path: Path to configuration file
        save_dir: Directory to save models and logs (overrides config)
        verbose: Whether to print detailed training progress
    
    Returns:
        Tuple of (trained_agent, training_history)
    """
    try:
        if seed is not None:
            _set_global_seed(seed)
            logger.info(f"Global seed set to {seed}")

        # Load configuration
        config = load_config(config_path)
        rl_config = config.get('reinforcement_learning', {})
        paths_config = config.get('paths', {})
        
        # Override with function parameters
        num_episodes = num_episodes or rl_config.get('num_episodes', 200)
        max_rounds = rl_config.get('max_rounds_per_episode', 50)
        
        # Set up directories
        if save_dir is None:
            project_root = Path(__file__).parent.parent
            save_dir = project_root / paths_config.get('models', 'results/models') / 'rl_agent'
        else:
            save_dir = Path(save_dir)
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        log_dir = Path(__file__).parent.parent / paths_config.get('logs', 'logs') / 'rl_training'
        log_dir.mkdir(parents=True, exist_ok=True)
        
        # Set up logging to file
        log_file = log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        ))
        logger.addHandler(file_handler)
        
        logger.info("="*60)
        logger.info("Starting RL Agent Training")
        logger.info("="*60)
        logger.info(f"Configuration:")
        logger.info(f"  Episodes: {num_episodes}")
        logger.info(f"  Max rounds per episode: {max_rounds}")
        logger.info(f"  Learning rate: {rl_config.get('learning_rate', 0.001)}")
        logger.info(f"  Gamma: {rl_config.get('gamma', 0.95)}")
        logger.info(f"  Batch size: {rl_config.get('batch_size', 64)}")
        logger.info(f"  Save directory: {save_dir}")
        logger.info(f"  Log directory: {log_dir}")
        
        # Initialize environment and agent
        env = FederatedLearningEnvironment(max_rounds=max_rounds, n_clients=n_clients)
        agent = DQNAgent(
            state_size=5,
            action_size=5,
            learning_rate=rl_config.get('learning_rate', 0.001),
            gamma=rl_config.get('gamma', 0.95),
            epsilon_start=rl_config.get('epsilon_start', 1.0),
            epsilon_end=rl_config.get('epsilon_end', 0.05),
            epsilon_decay=rl_config.get('epsilon_decay', 0.995),
            buffer_size=rl_config.get('buffer_size', 10000),
            batch_size=rl_config.get('batch_size', 64)
        )
        
        logger.info(f"Environment and agent initialized")
        logger.info(f"Agent backend: {agent.get_statistics()['backend']}")

        dp_delta = float(rl_config.get('delta', 1e-5))
        n_clients = max(1, int(n_clients))
        rdp_trace: List[Dict[str, float]] = []
        
        # Training parameters
        target_update_freq = rl_config.get('target_update_frequency', 10)
        train_frequency = rl_config.get('train_frequency', 4)
        checkpoint_freq = rl_config.get('checkpoint_frequency', 20)
        
        # Training history
        history = {
            'episode_rewards': [],
            'episode_lengths': [],
            'episode_accuracy': [],
            'episode_privacy_used': [],
            'episode_rdp_epsilon': [],
            'training_losses': [],
            'epsilon_values': []
        }
        
        best_avg_reward = -float('inf')
        
        # Training loop
        for episode in range(1, num_episodes + 1):
            state, _ = env.reset()
            episode_accountant = RenyiPrivacyAccountant(delta=dp_delta)
            episode_reward = 0
            episode_steps = 0
            episode_losses = []
            
            for step in range(max_rounds):
                # Select and execute action
                action = agent.select_action(state, explore=True)
                next_state, reward, terminated, truncated, info = env.step(action)

                epsilon_round = float(info.get('epsilon', 0.0))
                if epsilon_round > 0.0:
                    sigma_round = np.sqrt(2.0 * np.log(1.25 / dp_delta)) / epsilon_round
                else:
                    sigma_round = np.inf
                episode_accountant.step(sigma=sigma_round)
                rdp_trace.append({
                    'episode': int(episode),
                    'round': int(step + 1),
                    'epsilon_round': float(epsilon_round),
                    'sigma_round': float(sigma_round) if np.isfinite(sigma_round) else float('inf'),
                    'rdp_epsilon_running': float(episode_accountant.get_epsilon()),
                })
                
                # Store transition
                done = terminated or truncated
                agent.store_transition(state, action, reward, next_state, done)
                
                # Train agent every N steps
                if step % train_frequency == 0:
                    loss = agent.train()
                    if loss is not None:
                        episode_losses.append(loss)
                
                episode_reward += reward
                episode_steps += 1
                state = next_state
                
                if done:
                    break
            
            # Decay epsilon
            agent.decay_epsilon()
            
            # Update target network periodically
            if episode % target_update_freq == 0:
                agent.update_target_network()
            
            # Record history
            history['episode_rewards'].append(episode_reward)
            history['episode_lengths'].append(episode_steps)
            history['episode_accuracy'].append(info.get('accuracy', 0.0))
            history['episode_privacy_used'].append(info.get('privacy_used', 0.0))
            history['episode_rdp_epsilon'].append(float(episode_accountant.get_epsilon()))
            history['epsilon_values'].append(agent.epsilon)
            
            if episode_losses:
                avg_loss = np.mean(episode_losses)
                history['training_losses'].append(avg_loss)
                
                # Update learning rate scheduler based on loss
                if agent.use_pytorch and hasattr(agent, 'scheduler'):
                    agent.scheduler.step(avg_loss)
            else:
                history['training_losses'].append(0.0)
            
            # Logging
            if verbose and episode % 10 == 0:
                avg_reward_recent = np.mean(history['episode_rewards'][-10:])
                avg_length_recent = np.mean(history['episode_lengths'][-10:])
                logger.info(
                    f"Episode {episode}/{num_episodes} | "
                    f"Reward: {episode_reward:.2f} (avg: {avg_reward_recent:.2f}) | "
                    f"Length: {episode_steps} (avg: {avg_length_recent:.1f}) | "
                    f"Accuracy: {info.get('accuracy', 0.0):.3f} | "
                    f"Privacy: {info.get('privacy_used', 0.0):.2f} | "
                    f"RDP_eps: {history['episode_rdp_epsilon'][-1]:.2f} | "
                    f"Epsilon: {agent.epsilon:.3f} | "
                    f"Loss: {history['training_losses'][-1]:.4f}"
                )
            
            # Save checkpoint
            if episode % checkpoint_freq == 0:
                checkpoint_path = save_dir / f"checkpoint_episode_{episode}.pth"
                agent.save_model(str(checkpoint_path))
                logger.info(f"Checkpoint saved: {checkpoint_path}")
            
            # Save best model
            avg_reward_window = np.mean(history['episode_rewards'][-10:])
            if avg_reward_window > best_avg_reward:
                best_avg_reward = avg_reward_window
                best_model_path = save_dir / "best_model.pth"
                agent.save_model(str(best_model_path))
                logger.info(f"New best model saved (avg reward: {best_avg_reward:.2f})")
        
        # Save final model
        final_model_path = save_dir / "final_model.pth"
        agent.save_model(str(final_model_path))
        logger.info(f"Final model saved: {final_model_path}")
        
        # Save training history
        history_path = save_dir / "training_history.json"
        with open(history_path, 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            history_serializable = {
                k: [float(v) for v in vals] for k, vals in history.items()
            }
            history_serializable['rdp_epsilon'] = float(np.mean(history['episode_rdp_epsilon']))
            history_serializable['rdp_epsilon_std'] = float(np.std(history['episode_rdp_epsilon']))
            history_serializable['rdp_epsilon_last_episode'] = float(history['episode_rdp_epsilon'][-1])
            history_serializable['rdp_delta'] = float(dp_delta)
            history_serializable['rdp_trace'] = rdp_trace
            json.dump(history_serializable, f, indent=2)
        logger.info(f"Training history saved: {history_path}")

        history['rdp_epsilon'] = float(np.mean(history['episode_rdp_epsilon']))
        history['rdp_epsilon_std'] = float(np.std(history['episode_rdp_epsilon']))
        history['rdp_epsilon_last_episode'] = float(history['episode_rdp_epsilon'][-1])
        history['rdp_delta'] = float(dp_delta)
        history['rdp_trace'] = rdp_trace
        
        # Plot training curves
        figures_dir = Path(__file__).parent.parent / paths_config.get('figures', 'results/figures')
        plot_training_curves(history, save_dir=str(figures_dir))
        
        logger.info("="*60)
        logger.info("Training completed successfully!")
        logger.info(f"Best average reward: {best_avg_reward:.2f}")
        logger.info(f"Final epsilon: {agent.epsilon:.3f}")
        logger.info(f"RDP epsilon (delta={dp_delta}): {history['rdp_epsilon']:.4f}")
        logger.info(f"Total training steps: {agent.training_steps}")
        logger.info("="*60)
        
        return agent, history
    
    except Exception as e:
        logger.error(f"Error during training: {e}")
        import traceback
        traceback.print_exc()
        raise


def evaluate_rl_policy(
    agent: DQNAgent,
    num_episodes: int = 10,
    config_path: str = "config/config.yaml",
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Evaluate trained RL policy using greedy action selection.
    
    This function evaluates the learned policy without exploration (epsilon=0)
    to assess the agent's true performance.
    
    Args:
        agent: Trained DQN agent
        num_episodes: Number of evaluation episodes
        config_path: Path to configuration file
        verbose: Whether to print detailed evaluation progress
    
    Returns:
        Dictionary containing evaluation metrics
    """
    try:
        logger.info("="*60)
        logger.info("Starting RL Policy Evaluation")
        logger.info("="*60)
        
        # Load configuration
        config = load_config(config_path)
        rl_config = config.get('reinforcement_learning', {})
        max_rounds = rl_config.get('max_rounds_per_episode', 50)
        
        # Initialize environment
        env = FederatedLearningEnvironment(max_rounds=max_rounds)
        
        # Evaluation metrics
        eval_rewards = []
        eval_lengths = []
        eval_accuracies = []
        eval_privacy_used = []
        eval_actions = []
        
        for episode in range(1, num_episodes + 1):
            state, _ = env.reset()
            episode_reward = 0
            episode_steps = 0
            episode_actions = []
            
            for step in range(max_rounds):
                # Select action greedily (no exploration)
                action = agent.select_action(state, explore=False)
                next_state, reward, terminated, truncated, info = env.step(action)
                
                episode_reward += reward
                episode_steps += 1
                episode_actions.append(action)
                state = next_state
                
                if terminated or truncated:
                    break
            
            # Record metrics
            eval_rewards.append(episode_reward)
            eval_lengths.append(episode_steps)
            eval_accuracies.append(info.get('accuracy', 0.0))
            eval_privacy_used.append(info.get('privacy_used', 0.0))
            eval_actions.append(episode_actions)
            
            if verbose:
                logger.info(
                    f"Evaluation Episode {episode}/{num_episodes} | "
                    f"Reward: {episode_reward:.2f} | "
                    f"Length: {episode_steps} | "
                    f"Accuracy: {info.get('accuracy', 0.0):.3f} | "
                    f"Privacy: {info.get('privacy_used', 0.0):.2f}"
                )
        
        # Compute statistics
        eval_results = {
            'mean_reward': float(np.mean(eval_rewards)),
            'std_reward': float(np.std(eval_rewards)),
            'mean_length': float(np.mean(eval_lengths)),
            'std_length': float(np.std(eval_lengths)),
            'mean_accuracy': float(np.mean(eval_accuracies)),
            'std_accuracy': float(np.std(eval_accuracies)),
            'mean_privacy_used': float(np.mean(eval_privacy_used)),
            'std_privacy_used': float(np.std(eval_privacy_used)),
            'all_rewards': [float(r) for r in eval_rewards],
            'all_lengths': [int(l) for l in eval_lengths],
            'all_accuracies': [float(a) for a in eval_accuracies],
            'all_privacy_used': [float(p) for p in eval_privacy_used]
        }
        
        logger.info("="*60)
        logger.info("Evaluation Results:")
        logger.info(f"  Mean Reward: {eval_results['mean_reward']:.2f} ± {eval_results['std_reward']:.2f}")
        logger.info(f"  Mean Length: {eval_results['mean_length']:.1f} ± {eval_results['std_length']:.1f}")
        logger.info(f"  Mean Accuracy: {eval_results['mean_accuracy']:.3f} ± {eval_results['std_accuracy']:.3f}")
        logger.info(f"  Mean Privacy Used: {eval_results['mean_privacy_used']:.2f} ± {eval_results['std_privacy_used']:.2f}")
        logger.info("="*60)
        
        return eval_results
    
    except Exception as e:
        logger.error(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        raise


def plot_training_curves(
    history: Dict[str, List[float]],
    save_dir: Optional[str] = None,
    show: bool = False
) -> None:
    """
    Create and save training curve visualizations.
    
    Generates a 6-subplot figure showing:
    1. Episode rewards over time
    2. Episode accuracy over time
    3. Privacy budget usage over time
    4. Training loss over time
    5. Epsilon decay over time
    6. Episode lengths over time
    
    Args:
        history: Training history dictionary
        save_dir: Directory to save figure (creates if doesn't exist)
        show: Whether to display the figure
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("Matplotlib not available. Skipping plot generation.")
        return
    
    try:
        logger.info("Generating training curves...")
        
        # Set up save directory
        if save_dir is None:
            project_root = Path(__file__).parent.parent
            save_dir = project_root / 'results' / 'figures'
        else:
            save_dir = Path(save_dir)
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 2, figsize=(15, 12))
        fig.suptitle('RL Agent Training Curves', fontsize=16, fontweight='bold')
        
        # Plot 1: Episode Rewards
        ax = axes[0, 0]
        episodes = range(1, len(history['episode_rewards']) + 1)
        ax.plot(episodes, history['episode_rewards'], alpha=0.6, label='Episode Reward')
        if len(history['episode_rewards']) >= 10:
            smoothed = np.convolve(history['episode_rewards'], 
                                  np.ones(10)/10, mode='valid')
            ax.plot(range(10, len(history['episode_rewards']) + 1), 
                   smoothed, linewidth=2, label='Moving Average (10)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Total Reward')
        ax.set_title('Episode Rewards')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Episode Accuracy
        ax = axes[0, 1]
        ax.plot(episodes, history['episode_accuracy'], color='green', alpha=0.7)
        ax.axhline(y=0.99, color='red', linestyle='--', label='Target (0.99)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Accuracy')
        ax.set_title('Final Episode Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Privacy Budget Usage
        ax = axes[1, 0]
        ax.plot(episodes, history['episode_privacy_used'], color='orange', alpha=0.7)
        ax.axhline(y=10.0, color='red', linestyle='--', label='Budget Limit (10.0)')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Privacy Used')
        ax.set_title('Privacy Budget Consumption')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Training Loss
        ax = axes[1, 1]
        if history['training_losses']:
            ax.plot(episodes, history['training_losses'], color='purple', alpha=0.7)
            ax.set_xlabel('Episode')
            ax.set_ylabel('Loss')
            ax.set_title('Training Loss')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No loss data available', 
                   ha='center', va='center', transform=ax.transAxes)
        
        # Plot 5: Epsilon Decay
        ax = axes[2, 0]
        ax.plot(episodes, history['epsilon_values'], color='brown', alpha=0.7)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Epsilon')
        ax.set_title('Exploration Rate (Epsilon)')
        ax.grid(True, alpha=0.3)
        
        # Plot 6: Episode Lengths
        ax = axes[2, 1]
        ax.plot(episodes, history['episode_lengths'], color='teal', alpha=0.7)
        ax.set_xlabel('Episode')
        ax.set_ylabel('Steps')
        ax.set_title('Episode Lengths')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = save_dir / f"training_curves_{timestamp}.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training curves saved: {save_path}")
        
        # Also save as PDF for publication
        pdf_path = save_dir / f"training_curves_{timestamp}.pdf"
        plt.savefig(pdf_path, bbox_inches='tight')
        logger.info(f"Training curves saved (PDF): {pdf_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    except Exception as e:
        logger.error(f"Error plotting training curves: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main function for standalone execution."""
    print("\n" + "="*60)
    print("RL Agent Training Script")
    print("="*60 + "\n")
    
    try:
        # Train agent
        agent, history = train_rl_agent(
            num_episodes=200,
            verbose=True
        )
        
        print("\n" + "="*60)
        print("Training completed! Evaluating policy...")
        print("="*60 + "\n")
        
        # Evaluate agent
        eval_results = evaluate_rl_policy(
            agent=agent,
            num_episodes=10,
            verbose=True
        )
        
        print("\n" + "="*60)
        print("All tasks completed successfully!")
        print("="*60 + "\n")
        
        return agent, history, eval_results
    
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None


if __name__ == "__main__":
    main()
