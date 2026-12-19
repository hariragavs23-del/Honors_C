"""
Visualization utilities for IIoT federated learning results.
Generates IEEE-quality plots and figures.
"""

import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'serif'


def plot_training_curves(
    history: Dict[str, List],
    save_path: str = "results/figures/training_curves.png",
    title: str = "Federated Learning Training Curves"
) -> None:
    """
    Plot training and testing curves over rounds.
    
    Args:
        history: Dictionary with 'rounds', 'train_accuracies', 'test_accuracies', etc.
        save_path: Path to save figure
        title: Plot title
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    rounds = history.get('rounds', list(range(len(history.get('train_accuracies', [])))))
    
    # Accuracy plot
    if 'train_accuracies' in history:
        axes[0].plot(rounds, history['train_accuracies'], 'o-', label='Train', linewidth=2, markersize=4)
    if 'test_accuracies' in history:
        axes[0].plot(rounds, history['test_accuracies'], 's-', label='Test', linewidth=2, markersize=4)
    
    axes[0].set_xlabel('Round')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Accuracy over Rounds')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    if 'train_losses' in history:
        axes[1].plot(rounds, history['train_losses'], 'o-', label='Train', linewidth=2, markersize=4)
    if 'test_losses' in history or 'avg_losses' in history:
        losses = history.get('test_losses', history.get('avg_losses', []))
        axes[1].plot(rounds, losses, 's-', label='Test', linewidth=2, markersize=4)
    
    axes[1].set_xlabel('Round')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss over Rounds')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Training curves saved to {save_path}")


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str],
    save_path: str = "results/figures/confusion_matrix.png",
    title: str = "Confusion Matrix",
    normalize: bool = True
) -> None:
    """
    Plot confusion matrix heatmap.
    
    Args:
        cm: Confusion matrix
        labels: Class labels
        save_path: Path to save figure
        title: Plot title
        normalize: Whether to normalize
    """
    if normalize and cm.sum() > 0:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='.2f' if normalize else 'd', 
                cmap='Blues', xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Proportion' if normalize else 'Count'})
    
    plt.title(title, fontsize=12, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=10)
    plt.xlabel('Predicted Label', fontsize=10)
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Confusion matrix saved to {save_path}")


def plot_privacy_utility_tradeoff(
    epsilons: List[float],
    accuracies: List[float],
    save_path: str = "results/figures/privacy_utility_tradeoff.png",
    title: str = "Privacy-Utility Tradeoff"
) -> None:
    """
    Plot privacy-utility tradeoff curve.
    
    Args:
        epsilons: List of epsilon values
        accuracies: Corresponding accuracies
        save_path: Path to save figure
        title: Plot title
    """
    plt.figure(figsize=(8, 6))
    plt.plot(epsilons, accuracies, 'o-', linewidth=2, markersize=8, color='#2E86AB')
    
    plt.xlabel('Privacy Budget (ε)', fontsize=11)
    plt.ylabel('Accuracy', fontsize=11)
    plt.title(title, fontsize=12, fontweight='bold', pad=15)
    plt.grid(True, alpha=0.3)
    
    # Add reference lines
    plt.axhline(y=0.95, color='r', linestyle='--', alpha=0.5, label='Target (95%)')
    plt.legend()
    
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Privacy-utility tradeoff plot saved to {save_path}")


def plot_communication_overhead(
    methods: List[str],
    communication_costs: List[float],
    save_path: str = "results/figures/communication_overhead.png",
    title: str = "Communication Overhead Comparison"
) -> None:
    """
    Plot communication overhead comparison.
    
    Args:
        methods: List of method names
        communication_costs: Communication costs in KB
        save_path: Path to save figure
        title: Plot title
    """
    plt.figure(figsize=(10, 6))
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
    bars = plt.bar(methods, communication_costs, color=colors[:len(methods)], alpha=0.8, edgecolor='black')
    
    plt.xlabel('Method', fontsize=11)
    plt.ylabel('Communication Cost (KB/round)', fontsize=11)
    plt.title(title, fontsize=12, fontweight='bold', pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}',
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Communication overhead plot saved to {save_path}")


def plot_client_distribution(
    client_data_sizes: List[int],
    client_labels: Optional[List[str]] = None,
    save_path: str = "results/figures/client_distribution.png",
    title: str = "Client Data Distribution"
) -> None:
    """
    Plot data distribution across clients.
    
    Args:
        client_data_sizes: Data size for each client
        client_labels: Optional client labels
        save_path: Path to save figure
        title: Plot title
    """
    if client_labels is None:
        client_labels = [f'Client {i}' for i in range(len(client_data_sizes))]
    
    plt.figure(figsize=(10, 6))
    plt.bar(client_labels, client_data_sizes, color='#2E86AB', alpha=0.7, edgecolor='black')
    
    plt.xlabel('Client', fontsize=11)
    plt.ylabel('Number of Samples', fontsize=11)
    plt.title(title, fontsize=12, fontweight='bold', pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add mean line
    mean_size = np.mean(client_data_sizes)
    plt.axhline(y=mean_size, color='r', linestyle='--', alpha=0.5, 
                label=f'Mean: {mean_size:.0f}')
    plt.legend()
    
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Client distribution plot saved to {save_path}")


def plot_comparison_bar(
    metrics: Dict[str, Dict[str, float]],
    save_path: str = "results/figures/method_comparison.png",
    title: str = "Method Comparison"
) -> None:
    """
    Plot comparison bar chart for different methods.
    
    Args:
        metrics: Dictionary mapping method names to metric dictionaries
        save_path: Path to save figure
        title: Plot title
    """
    methods = list(metrics.keys())
    metric_names = list(list(metrics.values())[0].keys())
    
    x = np.arange(len(metric_names))
    width = 0.8 / len(methods)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A994E']
    
    for i, method in enumerate(methods):
        values = [metrics[method][metric] for metric in metric_names]
        offset = (i - len(methods)/2 + 0.5) * width
        ax.bar(x + offset, values, width, label=method, 
               color=colors[i % len(colors)], alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Metric', fontsize=11)
    ax.set_ylabel('Value', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Comparison plot saved to {save_path}")


def save_metrics_table(
    metrics: Dict[str, float],
    save_path: str = "results/tables/metrics.csv"
) -> None:
    """
    Save metrics to CSV table.
    
    Args:
        metrics: Dictionary of metrics
        save_path: Path to save CSV
    """
    import pandas as pd
    
    df = pd.DataFrame([metrics])
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    
    logger.info(f"Metrics table saved to {save_path}")


def main():
    """Test visualization functions."""
    logger.info("="*60)
    logger.info("Testing Visualization Implementation")
    logger.info("="*60)
    
    # Test training curves
    logger.info("\n1. Generating training curves...")
    history = {
        'rounds': list(range(1, 51)),
        'train_accuracies': [0.70 + 0.004*i + np.random.randn()*0.01 for i in range(50)],
        'test_accuracies': [0.68 + 0.004*i + np.random.randn()*0.015 for i in range(50)],
        'avg_losses': [1.0 - 0.015*i + np.random.randn()*0.02 for i in range(50)]
    }
    plot_training_curves(history)
    
    # Test confusion matrix
    logger.info("\n2. Generating confusion matrix...")
    cm = np.array([[45, 2, 1, 0, 2],
                   [3, 38, 4, 3, 2],
                   [1, 5, 42, 1, 1],
                   [0, 2, 1, 46, 1],
                   [2, 1, 2, 0, 45]])
    labels = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
    plot_confusion_matrix(cm, labels)
    
    # Test privacy-utility tradeoff
    logger.info("\n3. Generating privacy-utility tradeoff...")
    epsilons = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    accuracies = [0.88, 0.91, 0.94, 0.96, 0.97, 0.975]
    plot_privacy_utility_tradeoff(epsilons, accuracies)
    
    # Test communication overhead
    logger.info("\n4. Generating communication overhead plot...")
    methods = ['Centralized', 'Federated', 'FL+DP', 'FL+SA', 'FL+DP+SA']
    costs = [0, 450, 460, 520, 535]
    plot_communication_overhead(methods, costs)
    
    # Test client distribution
    logger.info("\n5. Generating client distribution plot...")
    client_sizes = [800, 1200, 950, 1100, 870, 1050, 920, 1150, 980, 1080]
    plot_client_distribution(client_sizes)
    
    # Test comparison bar chart
    logger.info("\n6. Generating comparison bar chart...")
    comparison_metrics = {
        'Baseline': {'Accuracy': 0.90, 'Precision': 0.88, 'Recall': 0.87, 'F1-Score': 0.87},
        'Federated': {'Accuracy': 0.92, 'Precision': 0.90, 'Recall': 0.89, 'F1-Score': 0.89},
        'FL+Privacy': {'Accuracy': 0.91, 'Precision': 0.89, 'Recall': 0.88, 'F1-Score': 0.88}
    }
    plot_comparison_bar(comparison_metrics)
    
    # Test metrics table
    logger.info("\n7. Saving metrics table...")
    metrics = {'accuracy': 0.92, 'f1_score': 0.89, 'privacy_budget': 1.0}
    save_metrics_table(metrics)
    
    logger.info("\n" + "="*60)
    logger.info("Visualization Testing Complete!")
    logger.info("Check results/figures/ and results/tables/ directories")
    logger.info("="*60)


if __name__ == "__main__":
    main()
