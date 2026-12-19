"""
Baseline experiments: Centralized and local-only learning.
"""

import logging
import sys
import pickle
import numpy as np
from pathlib import Path
from typing import Dict
import time

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.local_model import LocalModel
from utils.metrics import calculate_classification_metrics
from utils.visualization import plot_training_curves, plot_confusion_matrix, save_metrics_table
from config.experiment_config import ExperimentConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_centralized_baseline(config: ExperimentConfig) -> Dict:
    """
    Run centralized learning (all data combined).
    
    Args:
        config: Experiment configuration
        
    Returns:
        Results dictionary
    """
    logger.info("="*60)
    logger.info("Running Centralized Baseline")
    logger.info("="*60)
    
    num_clients = config.get('dataset.num_clients', 10)
    data_path = Path(config.get('dataset.path', 'data/processed/'))
    
    # Load all client data and combine
    logger.info(f"Loading data from {num_clients} clients...")
    all_X_train, all_y_train = [], []
    all_X_test, all_y_test = [], []
    
    for client_id in range(num_clients):
        client_file = data_path.parent / 'processed' / f"client_{client_id}_preprocessed.pkl"
        
        if not client_file.exists():
            logger.warning(f"Client {client_id} data not found, skipping...")
            continue
        
        with open(client_file, 'rb') as f:
            data = pickle.load(f)
        
        X_train, y_train = data['train']
        X_test, y_test = data['test']
        
        all_X_train.append(X_train)
        all_y_train.append(y_train)
        all_X_test.append(X_test)
        all_y_test.append(y_test)
    
    # Combine all data
    X_train_combined = np.vstack(all_X_train)
    y_train_combined = np.concatenate(all_y_train)
    X_test_combined = np.vstack(all_X_test)
    y_test_combined = np.concatenate(all_y_test)
    
    logger.info(f"Combined training samples: {len(X_train_combined)}")
    logger.info(f"Combined testing samples: {len(X_test_combined)}")
    
    # Train centralized model
    logger.info("\nTraining centralized model...")
    model_params = {
        'n_estimators': config.get('model.n_estimators', 100),
        'max_depth': config.get('model.max_depth', 20),
        'random_state': config.get('experiment.seed', 42)
    }
    
    model = LocalModel(**model_params)
    
    start_time = time.time()
    train_metrics = model.train(X_train_combined, y_train_combined)
    training_time = time.time() - start_time
    
    logger.info(f"Training time: {training_time:.2f} seconds")
    
    # Evaluate
    logger.info("\nEvaluating centralized model...")
    assert X_test_combined is not X_train_combined, "EVALUATION BUG: Using training data for evaluation"
    y_pred = model.predict(X_test_combined)
    y_proba = model.predict_proba(X_test_combined)
    
    metrics = calculate_classification_metrics(
        y_test_combined, y_pred, y_proba,
        labels=['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
    )
    
    metrics['training_time'] = training_time
    metrics['num_samples'] = len(X_train_combined)
    
    # Log results
    logger.info("\nCentralized Baseline Results:")
    for key, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")
    
    # Save results
    output_dir = Path(config.get('experiment.output_dir', 'results/'))
    save_metrics_table(metrics, str(output_dir / 'tables' / 'centralized_metrics.csv'))
    
    # Save model
    model_path = output_dir / 'models' / 'centralized_model.pkl'
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    
    results = {
        'metrics': metrics,
        'predictions': y_pred,
        'y_true': y_test_combined
    }
    
    return results


def run_local_only_baseline(config: ExperimentConfig) -> Dict:
    """
    Run local-only learning (no collaboration).
    
    Args:
        config: Experiment configuration
        
    Returns:
        Results dictionary
    """
    logger.info("="*60)
    logger.info("Running Local-Only Baseline")
    logger.info("="*60)
    
    num_clients = config.get('dataset.num_clients', 10)
    data_path = Path(config.get('dataset.path', 'data/processed/'))
    
    client_metrics = []
    total_training_time = 0
    
    # Train separate model for each client
    for client_id in range(num_clients):
        logger.info(f"\n--- Client {client_id} ---")
        
        client_file = data_path.parent / 'processed' / f"client_{client_id}_preprocessed.pkl"
        
        if not client_file.exists():
            logger.warning(f"Client {client_id} data not found, skipping...")
            continue
        
        # Load client data
        with open(client_file, 'rb') as f:
            data = pickle.load(f)
        
        X_train, y_train = data['train']
        X_test, y_test = data['test']
        
        # Train local model
        model_params = {
            'n_estimators': config.get('model.n_estimators', 100),
            'max_depth': config.get('model.max_depth', 20),
            'random_state': config.get('experiment.seed', 42)
        }
        
        model = LocalModel(**model_params)
        
        start_time = time.time()
        model.train(X_train, y_train)
        training_time = time.time() - start_time
        total_training_time += training_time
        
        # Evaluate
        assert X_test is not X_train, "EVALUATION BUG: Using training data for evaluation"
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)
        
        metrics = calculate_classification_metrics(y_test, y_pred, y_proba)
        metrics['client_id'] = client_id
        metrics['num_samples'] = len(X_train)
        metrics['training_time'] = training_time
        
        client_metrics.append(metrics)
        
        logger.info(f"Client {client_id} Accuracy: {metrics['accuracy']:.4f}")
    
    # Aggregate metrics
    avg_metrics = {}
    metric_keys = [k for k in client_metrics[0].keys() if isinstance(client_metrics[0][k], (int, float))]
    
    for key in metric_keys:
        values = [m[key] for m in client_metrics if key in m]
        avg_metrics[f'avg_{key}'] = np.mean(values)
        avg_metrics[f'std_{key}'] = np.std(values)
    
    logger.info("\n" + "="*60)
    logger.info("Local-Only Baseline Results (Averaged):")
    for key, value in avg_metrics.items():
        logger.info(f"  {key}: {value:.4f}")
    
    # Save results
    output_dir = Path(config.get('experiment.output_dir', 'results/'))
    save_metrics_table(avg_metrics, str(output_dir / 'tables' / 'local_only_metrics.csv'))
    
    results = {
        'client_metrics': client_metrics,
        'avg_metrics': avg_metrics
    }
    
    return results


def main():
    """Run baseline experiments."""
    # Load configuration
    config = ExperimentConfig("config/config.yaml")
    
    # Set random seed
    np.random.seed(config.get('experiment.seed', 42))
    
    # Run centralized baseline
    logger.info("\n\n")
    centralized_results = run_centralized_baseline(config)
    
    # Run local-only baseline
    logger.info("\n\n")
    local_results = run_local_only_baseline(config)
    
    # Compare results
    logger.info("\n" + "="*60)
    logger.info("Baseline Comparison:")
    logger.info("="*60)
    logger.info(f"Centralized Accuracy: {centralized_results['metrics']['accuracy']:.4f}")
    logger.info(f"Local-Only Avg Accuracy: {local_results['avg_metrics']['avg_accuracy']:.4f}")
    logger.info(f"Local-Only Std Accuracy: {local_results['avg_metrics']['std_accuracy']:.4f}")
    
    logger.info("\n" + "="*60)
    logger.info("Baseline Experiments Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
