"""
Federated learning experiments with privacy mechanisms.
"""

import logging
import sys
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.local_model import LocalModel
from federated.client import create_client_fn
from federated.server import SimulatedFederatedServer
from federated.aggregation import federated_averaging
from privacy.differential_privacy import DifferentialPrivacy, PrivacyAccountant
from utils.metrics import calculate_classification_metrics
from utils.visualization import plot_training_curves, save_metrics_table
from config.experiment_config import ExperimentConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def run_federated_learning(
    config: ExperimentConfig,
    use_privacy: bool = False
) -> Dict:
    """
    Run federated learning experiment.
    
    Args:
        config: Experiment configuration
        use_privacy: Whether to use differential privacy
        
    Returns:
        Results dictionary
    """
    logger.info("="*60)
    logger.info(f"Running Federated Learning (Privacy: {use_privacy})")
    logger.info("="*60)
    
    num_clients = config.get('dataset.num_clients', 10)
    num_rounds = config.get('federated.num_rounds', 50)
    
    # Initialize privacy mechanism if enabled
    dp_mechanism = None
    privacy_accountant = None
    
    if use_privacy:
        dp_mechanism = DifferentialPrivacy(
            epsilon=config.get('privacy.epsilon', 1.0),
            delta=config.get('privacy.delta', 1e-5),
            sensitivity=config.get('privacy.sensitivity', 1.0)
        )
        privacy_accountant = PrivacyAccountant(
            max_epsilon=config.get('privacy.epsilon', 1.0) * num_rounds
        )
        logger.info(f"Privacy enabled: ε={config.get('privacy.epsilon')}, δ={config.get('privacy.delta')}")
    
    # Create clients
    logger.info(f"\nCreating {num_clients} federated clients...")
    clients = []
    
    model_params = {
        'n_estimators': config.get('model.n_estimators', 100),
        'max_depth': config.get('model.max_depth', 20),
        'random_state': config.get('experiment.seed', 42)
    }
    
    for client_id in range(num_clients):
        client = create_client_fn(
            client_id=client_id,
            model_class=LocalModel,
            model_params=model_params,
            data_path="data/processed/",
            use_privacy=False,  # We'll handle privacy manually
            dp_mechanism=None
        )
        
        if client is not None:
            clients.append(client)
    
    logger.info(f"Created {len(clients)} clients")
    
    # Define aggregation function with privacy
    def aggregate_with_privacy(client_parameters, client_sizes):
        # Apply differential privacy if enabled
        if use_privacy and dp_mechanism is not None:
            private_parameters = []
            for params in client_parameters:
                private_params = []
                for param in params:
                    noisy_param = dp_mechanism.add_noise(param)
                    private_params.append(noisy_param)
                private_parameters.append(private_params)
            
            # Track privacy budget
            if privacy_accountant is not None:
                privacy_accountant.add_operation(
                    f"Round aggregation",
                    config.get('privacy.epsilon', 1.0),
                    config.get('privacy.delta', 1e-5)
                )
            
            client_parameters = private_parameters
        
        # Perform federated averaging
        return federated_averaging(client_parameters, client_sizes)
    
    # Run simulated federated learning
    logger.info(f"\nStarting federated training for {num_rounds} rounds...")
    server = SimulatedFederatedServer(
        num_clients=len(clients),
        num_rounds=num_rounds,
        save_path=config.get('experiment.output_dir', 'results/') + 'models/'
    )
    
    start_time = time.time()
    history = server.run_simulation(clients, aggregate_with_privacy)
    training_time = time.time() - start_time
    
    logger.info(f"\nTotal training time: {training_time:.2f} seconds")
    logger.info(f"Average time per round: {training_time/num_rounds:.2f} seconds")
    
    # Final evaluation
    logger.info("\nFinal evaluation on all clients...")
    final_accuracies = []
    all_y_true = []
    all_y_pred = []
    
    # Load global model parameters
    final_params = history['rounds'][-1] if 'rounds' in history else None
    
    for client in clients:
        config_eval = {}
        loss, num_samples, metrics = client.evaluate(client.model.get_weights(), config_eval)
        final_accuracies.append(metrics['test_accuracy'])
        
        # Collect predictions for overall metrics
        assert client.X_test is not client.X_train, "EVALUATION BUG: Using training data for evaluation"
        y_pred = client.model.predict(client.X_test)
        all_y_true.extend(client.y_test)
        all_y_pred.extend(y_pred)
    
    # Calculate overall metrics
    overall_metrics = calculate_classification_metrics(
        np.array(all_y_true),
        np.array(all_y_pred),
        labels=['Normal', 'DDoS', 'MITM', 'Malware', 'Reconnaissance']
    )
    
    overall_metrics['avg_client_accuracy'] = np.mean(final_accuracies)
    overall_metrics['std_client_accuracy'] = np.std(final_accuracies)
    overall_metrics['min_client_accuracy'] = np.min(final_accuracies)
    overall_metrics['max_client_accuracy'] = np.max(final_accuracies)
    overall_metrics['training_time'] = training_time
    overall_metrics['num_rounds'] = num_rounds
    
    if use_privacy and privacy_accountant is not None:
        eps_used, delta_used = privacy_accountant.get_total_budget_used()
        overall_metrics['epsilon_used'] = eps_used
        overall_metrics['delta_used'] = delta_used
        
        logger.info("\n" + privacy_accountant.generate_report())
    
    # Log final results
    logger.info("\n" + "="*60)
    logger.info("Federated Learning Results:")
    logger.info("="*60)
    for key, value in overall_metrics.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")
    
    # Save results
    output_dir = Path(config.get('experiment.output_dir', 'results/'))
    prefix = 'federated_private' if use_privacy else 'federated'
    
    save_metrics_table(overall_metrics, str(output_dir / 'tables' / f'{prefix}_metrics.csv'))
    
    # Plot training curves
    plot_training_curves(
        history,
        save_path=str(output_dir / 'figures' / f'{prefix}_training_curves.png'),
        title=f"Federated Learning Training (Privacy: {use_privacy})"
    )
    
    results = {
        'metrics': overall_metrics,
        'history': history,
        'client_accuracies': final_accuracies
    }
    
    return results


def main():
    """Run federated learning experiments."""
    # Load configuration
    config = ExperimentConfig("config/config.yaml")
    
    # Set random seed
    np.random.seed(config.get('experiment.seed', 42))
    
    # Run federated learning without privacy
    logger.info("\n\n")
    logger.info("#"*60)
    logger.info("# Experiment 1: Federated Learning (No Privacy)")
    logger.info("#"*60)
    fl_results = run_federated_learning(config, use_privacy=False)
    
    # Run federated learning with privacy
    if config.get('privacy.use_differential_privacy', False):
        logger.info("\n\n")
        logger.info("#"*60)
        logger.info("# Experiment 2: Federated Learning (With Privacy)")
        logger.info("#"*60)
        fl_private_results = run_federated_learning(config, use_privacy=True)
        
        # Compare results
        logger.info("\n" + "="*60)
        logger.info("Privacy Impact Analysis:")
        logger.info("="*60)
        logger.info(f"FL (No Privacy) Accuracy: {fl_results['metrics']['accuracy']:.4f}")
        logger.info(f"FL (With Privacy) Accuracy: {fl_private_results['metrics']['accuracy']:.4f}")
        logger.info(f"Accuracy Drop: {(fl_results['metrics']['accuracy'] - fl_private_results['metrics']['accuracy']):.4f}")
        logger.info(f"Privacy Budget Used: ε={fl_private_results['metrics'].get('epsilon_used', 0):.4f}")
    
    logger.info("\n" + "="*60)
    logger.info("Federated Learning Experiments Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
