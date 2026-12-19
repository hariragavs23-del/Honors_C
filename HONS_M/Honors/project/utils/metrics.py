"""
Metrics calculation for IIoT federated learning evaluation.
"""

import logging
import numpy as np
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    labels: Optional[List[str]] = None,
    average: str = 'weighted'
) -> Dict[str, float]:
    """
    Calculate comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Prediction probabilities (optional)
        labels: Label names
        average: Averaging method for multi-class metrics
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0)
    }
    
    # Per-class metrics
    if labels is not None:
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        for i, label in enumerate(labels):
            if i < len(precision_per_class):
                metrics[f'{label}_precision'] = precision_per_class[i]
                metrics[f'{label}_recall'] = recall_per_class[i]
                metrics[f'{label}_f1'] = f1_per_class[i]
    
    # ROC-AUC for multi-class (if probabilities provided)
    if y_proba is not None:
        try:
            if y_proba.ndim > 1:
                metrics['roc_auc'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average=average)
        except:
            pass
    
    return metrics


def calculate_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    normalize: Optional[str] = None
) -> np.ndarray:
    """
    Calculate confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        normalize: Normalization mode ('true', 'pred', 'all', or None)
        
    Returns:
        Confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred, normalize=normalize)
    return cm


def calculate_privacy_metrics(
    epsilon_used: float,
    target_epsilon: float,
    delta: float = 1e-5
) -> Dict[str, float]:
    """
    Calculate privacy-related metrics.
    
    Args:
        epsilon_used: Epsilon budget used
        target_epsilon: Target epsilon
        delta: Delta parameter
        
    Returns:
        Privacy metrics
    """
    metrics = {
        'epsilon_used': epsilon_used,
        'epsilon_remaining': max(0, target_epsilon - epsilon_used),
        'privacy_budget_ratio': epsilon_used / target_epsilon if target_epsilon > 0 else 0,
        'delta': delta
    }
    
    return metrics


def calculate_communication_metrics(
    param_sizes: List[int],
    num_rounds: int,
    num_clients: int
) -> Dict[str, float]:
    """
    Calculate communication overhead metrics.
    
    Args:
        param_sizes: Size of parameters in bytes per round
        num_rounds: Number of federated rounds
        num_clients: Number of clients
        
    Returns:
        Communication metrics
    """
    total_bytes = sum(param_sizes)
    avg_bytes_per_round = total_bytes / num_rounds if num_rounds > 0 else 0
    avg_bytes_per_client = total_bytes / (num_clients * num_rounds) if (num_clients * num_rounds) > 0 else 0
    
    metrics = {
        'total_bytes': total_bytes,
        'total_kb': total_bytes / 1024,
        'total_mb': total_bytes / (1024 * 1024),
        'avg_bytes_per_round': avg_bytes_per_round,
        'avg_kb_per_round': avg_bytes_per_round / 1024,
        'avg_bytes_per_client_per_round': avg_bytes_per_client
    }
    
    return metrics


def calculate_fairness_metrics(
    client_accuracies: List[float]
) -> Dict[str, float]:
    """
    Calculate fairness metrics across clients.
    
    Args:
        client_accuracies: Accuracy for each client
        
    Returns:
        Fairness metrics
    """
    accuracies = np.array(client_accuracies)
    
    metrics = {
        'mean_accuracy': np.mean(accuracies),
        'std_accuracy': np.std(accuracies),
        'min_accuracy': np.min(accuracies),
        'max_accuracy': np.max(accuracies),
        'accuracy_range': np.max(accuracies) - np.min(accuracies),
        'coefficient_of_variation': np.std(accuracies) / np.mean(accuracies) if np.mean(accuracies) > 0 else 0
    }
    
    return metrics


def get_parameter_size(params: List[np.ndarray]) -> int:
    """
    Calculate total size of parameters in bytes.
    
    Args:
        params: List of parameter arrays
        
    Returns:
        Total size in bytes
    """
    total_size = sum(param.nbytes for param in params)
    return total_size


def compare_metrics(
    baseline_metrics: Dict[str, float],
    federated_metrics: Dict[str, float],
    keys: Optional[List[str]] = None
) -> Dict[str, Dict[str, float]]:
    """
    Compare baseline and federated metrics.
    
    Args:
        baseline_metrics: Metrics from baseline
        federated_metrics: Metrics from federated learning
        keys: Specific keys to compare (None for all)
        
    Returns:
        Comparison dictionary
    """
    if keys is None:
        keys = set(baseline_metrics.keys()) & set(federated_metrics.keys())
    
    comparison = {}
    for key in keys:
        if key in baseline_metrics and key in federated_metrics:
            baseline_val = baseline_metrics[key]
            federated_val = federated_metrics[key]
            
            comparison[key] = {
                'baseline': baseline_val,
                'federated': federated_val,
                'difference': federated_val - baseline_val,
                'relative_change': ((federated_val - baseline_val) / baseline_val * 100) 
                                  if baseline_val != 0 else 0
            }
    
    return comparison


def generate_metrics_report(
    metrics: Dict[str, float],
    title: str = "Metrics Report"
) -> str:
    """
    Generate formatted metrics report.
    
    Args:
        metrics: Dictionary of metrics
        title: Report title
        
    Returns:
        Formatted report string
    """
    report = []
    report.append("="*60)
    report.append(title)
    report.append("="*60)
    
    for key, value in metrics.items():
        if isinstance(value, float):
            report.append(f"{key:30s}: {value:.4f}")
        else:
            report.append(f"{key:30s}: {value}")
    
    report.append("="*60)
    
    return "\n".join(report)


def main():
    """Test metrics calculations."""
    logger.info("="*60)
    logger.info("Testing Metrics Implementation")
    logger.info("="*60)
    
    # Generate test data
    np.random.seed(42)
    n_samples = 500
    n_classes = 5
    
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred = np.random.randint(0, n_classes, n_samples)
    y_proba = np.random.rand(n_samples, n_classes)
    y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)
    
    labels = ['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
    
    # Test classification metrics
    logger.info("\n1. Classification Metrics:")
    clf_metrics = calculate_classification_metrics(y_true, y_pred, y_proba, labels)
    for key, value in clf_metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    # Test confusion matrix
    logger.info("\n2. Confusion Matrix:")
    cm = calculate_confusion_matrix(y_true, y_pred)
    logger.info(f"\n{cm}")
    
    # Test privacy metrics
    logger.info("\n3. Privacy Metrics:")
    privacy_metrics = calculate_privacy_metrics(0.8, 1.0)
    for key, value in privacy_metrics.items():
        logger.info(f"  {key}: {value}")
    
    # Test communication metrics
    logger.info("\n4. Communication Metrics:")
    param_sizes = [500000] * 50  # 50 rounds
    comm_metrics = calculate_communication_metrics(param_sizes, 50, 10)
    for key, value in comm_metrics.items():
        logger.info(f"  {key}: {value:.2f}")
    
    # Test fairness metrics
    logger.info("\n5. Fairness Metrics:")
    client_accs = [0.85, 0.88, 0.82, 0.90, 0.87, 0.84, 0.86, 0.89, 0.83, 0.91]
    fairness_metrics = calculate_fairness_metrics(client_accs)
    for key, value in fairness_metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    # Test metrics comparison
    logger.info("\n6. Metrics Comparison:")
    baseline = {'accuracy': 0.90, 'f1_score': 0.88}
    federated = {'accuracy': 0.92, 'f1_score': 0.89}
    comparison = compare_metrics(baseline, federated)
    for key, values in comparison.items():
        logger.info(f"  {key}:")
        for metric, value in values.items():
            logger.info(f"    {metric}: {value:.4f}")
    
    logger.info("\n" + "="*60)
    logger.info("Metrics Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
