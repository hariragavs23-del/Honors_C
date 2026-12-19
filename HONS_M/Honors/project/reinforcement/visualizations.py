"""
Enhanced Visualization Module for RL Results
============================================

Generates publication-quality plots with confidence intervals, comparison plots,
and epsilon selection heatmaps.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# Set publication-quality style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10


def plot_training_comparison(
    rl_history: Dict,
    static_history: Dict,
    save_path: Path,
    title: str = "RL vs Static Epsilon Comparison"
):
    """
    Plot side-by-side comparison of RL vs static epsilon training.
    
    Args:
        rl_history: RL training history
        static_history: Static epsilon training history
        save_path: Path to save figure
        title: Plot title
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # 1. Rewards comparison
    ax = axes[0, 0]
    ax.plot(rl_history['episode_rewards'], 'b-', alpha=0.3, label='RL Raw')
    ax.plot(moving_average(rl_history['episode_rewards'], 10), 'b-', linewidth=2, label='RL Avg')
    if 'episode_rewards' in static_history:
        ax.plot(static_history['episode_rewards'], 'r-', alpha=0.3, label='Static Raw')
        ax.plot(moving_average(static_history['episode_rewards'], 10), 'r-', linewidth=2, label='Static Avg')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title('Episode Rewards')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Accuracy comparison
    ax = axes[0, 1]
    ax.plot(rl_history['episode_accuracy'], 'b-', linewidth=2, label='RL')
    if 'episode_accuracy' in static_history:
        ax.plot(static_history['episode_accuracy'], 'r-', linewidth=2, label='Static')
    ax.axhline(y=0.99, color='g', linestyle='--', label='Target', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Accuracy')
    ax.set_title('Final Episode Accuracy')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Privacy usage comparison
    ax = axes[0, 2]
    ax.plot(rl_history['episode_privacy_used'], 'b-', linewidth=2, label='RL')
    if 'episode_privacy_used' in static_history:
        ax.plot(static_history['episode_privacy_used'], 'r-', linewidth=2, label='Static')
    ax.axhline(y=10.0, color='r', linestyle='--', label='Budget Limit', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Privacy Used')
    ax.set_title('Privacy Budget Consumption')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Loss comparison
    ax = axes[1, 0]
    ax.plot(rl_history['training_losses'], 'b-', linewidth=2, label='RL')
    if 'training_losses' in static_history:
        ax.plot(static_history['training_losses'], 'r-', linewidth=2, label='Static')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # 5. Cumulative privacy savings
    ax = axes[1, 1]
    rl_cumulative = np.cumsum(rl_history['episode_privacy_used'])
    ax.plot(rl_cumulative, 'b-', linewidth=2, label='RL Cumulative')
    if 'episode_privacy_used' in static_history:
        static_cumulative = np.cumsum(static_history['episode_privacy_used'])
        ax.plot(static_cumulative, 'r-', linewidth=2, label='Static Cumulative')
        savings = static_cumulative - rl_cumulative
        ax.fill_between(range(len(savings)), 0, savings, alpha=0.3, color='green', label='Savings')
    ax.set_xlabel('Episode')
    ax.set_ylabel('Cumulative Privacy Used')
    ax.set_title('Cumulative Privacy Consumption')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Summary statistics
    ax = axes[1, 2]
    ax.axis('off')
    
    summary_text = f"""
    Final Results Comparison:
    
    RL Agent:
      • Avg Reward: {np.mean(rl_history['episode_rewards'][-20:]):.2f}
      • Avg Accuracy: {np.mean(rl_history['episode_accuracy'][-20:]):.4f}
      • Avg Privacy: {np.mean(rl_history['episode_privacy_used'][-20:]):.2f}
      • Total Privacy: {np.sum(rl_history['episode_privacy_used']):.2f}
    """
    
    if 'episode_rewards' in static_history:
        summary_text += f"""
    Static ε=1.0:
      • Avg Reward: {np.mean(static_history['episode_rewards'][-20:]):.2f}
      • Avg Accuracy: {np.mean(static_history['episode_accuracy'][-20:]):.4f}
      • Avg Privacy: {np.mean(static_history['episode_privacy_used'][-20:]):.2f}
      • Total Privacy: {np.sum(static_history['episode_privacy_used']):.2f}
    
    Improvement:
      • Privacy Saved: {np.sum(static_history['episode_privacy_used']) - np.sum(rl_history['episode_privacy_used']):.2f}
      • Savings %: {(1 - np.sum(rl_history['episode_privacy_used'])/np.sum(static_history['episode_privacy_used']))*100:.1f}%
        """
    
    ax.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    logger.info(f"Comparison plot saved to {save_path}")
    plt.close()


def plot_epsilon_heatmap(
    epsilon_selections: List[float],
    num_rounds: int,
    num_episodes: int,
    save_path: Path
):
    """
    Create heatmap showing epsilon selection patterns across episodes and rounds.
    
    Args:
        epsilon_selections: List of epsilon values selected [episode][round]
        num_rounds: Number of rounds per episode
        num_episodes: Number of episodes
        save_path: Path to save figure
    """
    # Reshape epsilon selections into matrix
    epsilon_matrix = np.array(epsilon_selections).reshape(num_episodes, num_rounds)
    
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Create heatmap
    sns.heatmap(epsilon_matrix, 
                cmap='RdYlGn_r',  # Red (high ε) to Green (low ε)
                cbar_kws={'label': 'Epsilon Value'},
                ax=ax,
                vmin=0.1,
                vmax=5.0,
                xticklabels=10,  # Show every 10th round
                yticklabels=20)  # Show every 20th episode
    
    ax.set_xlabel('FL Round', fontsize=14)
    ax.set_ylabel('Training Episode', fontsize=14)
    ax.set_title('RL Agent Epsilon Selection Heatmap\n(Red=High Privacy Cost, Green=Low Privacy Cost)', 
                 fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    logger.info(f"Epsilon heatmap saved to {save_path}")
    plt.close()


def plot_privacy_utility_tradeoff(
    accuracies: List[float],
    privacy_used: List[float],
    labels: List[str],
    save_path: Path
):
    """
    Plot privacy-utility tradeoff curve.
    
    Args:
        accuracies: List of accuracy values for each method
        privacy_used: List of privacy consumption for each method
        labels: Labels for each point
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Scatter plot
    colors = plt.cm.viridis(np.linspace(0, 1, len(labels)))
    for i, (acc, priv, label) in enumerate(zip(accuracies, privacy_used, labels)):
        ax.scatter(priv, acc, s=200, c=[colors[i]], marker='o', 
                  edgecolors='black', linewidths=2, label=label, alpha=0.7)
        ax.annotate(label, (priv, acc), xytext=(10, 10), textcoords='offset points',
                   fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    # Connect points with line
    ax.plot(privacy_used, accuracies, 'k--', alpha=0.3, linewidth=1)
    
    # Pareto frontier (higher accuracy, lower privacy is better)
    ax.axhline(y=max(accuracies), color='g', linestyle='--', alpha=0.3, label='Best Accuracy')
    ax.axvline(x=min(privacy_used), color='b', linestyle='--', alpha=0.3, label='Lowest Privacy')
    
    ax.set_xlabel('Total Privacy Budget Used', fontsize=14)
    ax.set_ylabel('Final Accuracy', fontsize=14)
    ax.set_title('Privacy-Utility Tradeoff Analysis', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    logger.info(f"Privacy-utility tradeoff plot saved to {save_path}")
    plt.close()


def moving_average(data: List[float], window: int = 10) -> np.ndarray:
    """Calculate moving average with specified window size."""
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window)/window, mode='valid')


def plot_convergence_analysis(
    history: Dict,
    target_accuracy: float,
    save_path: Path
):
    """
    Analyze and plot convergence behavior.
    
    Args:
        history: Training history
        target_accuracy: Target accuracy threshold
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Convergence Analysis', fontsize=16, fontweight='bold')
    
    accuracies = np.array(history['episode_accuracy'])
    rewards = np.array(history['episode_rewards'])
    privacy = np.array(history['episode_privacy_used'])
    
    # 1. Episodes to target accuracy
    ax = axes[0, 0]
    converged_episodes = np.where(accuracies >= target_accuracy)[0]
    if len(converged_episodes) > 0:
        first_convergence = converged_episodes[0]
        ax.plot(accuracies, 'b-', linewidth=2)
        ax.axhline(y=target_accuracy, color='r', linestyle='--', linewidth=2, label=f'Target ({target_accuracy})')
        ax.axvline(x=first_convergence, color='g', linestyle='--', linewidth=2, 
                  label=f'Converged at Episode {first_convergence}')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Accuracy')
        ax.set_title('Convergence to Target Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 2. Reward improvement over time
    ax = axes[0, 1]
    reward_ma = moving_average(rewards, 20)
    episodes_ma = range(len(reward_ma))
    ax.plot(rewards, 'b-', alpha=0.3, label='Raw')
    ax.plot(episodes_ma, reward_ma, 'b-', linewidth=2, label='MA(20)')
    
    # Fit linear trend
    if len(episodes_ma) > 0:
        z = np.polyfit(episodes_ma, reward_ma, 1)
        p = np.poly1d(z)
        ax.plot(episodes_ma, p(episodes_ma), 'r--', linewidth=2, 
               label=f'Trend (slope={z[0]:.3f})')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward')
    ax.set_title('Reward Learning Trend')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Privacy efficiency over time
    ax = axes[1, 0]
    privacy_per_accuracy = privacy / (accuracies + 0.01)  # Avoid division by zero
    ax.plot(privacy_per_accuracy, 'g-', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Privacy / Accuracy')
    ax.set_title('Privacy Efficiency (Lower is Better)')
    ax.grid(True, alpha=0.3)
    
    # 4. Variance reduction
    ax = axes[1, 1]
    window = 20
    rolling_std = [np.std(rewards[max(0, i-window):i+1]) for i in range(len(rewards))]
    ax.plot(rolling_std, 'm-', linewidth=2)
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward Std Dev (Rolling)')
    ax.set_title(f'Variance Reduction (Window={window})')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    logger.info(f"Convergence analysis saved to {save_path}")
    plt.close()
