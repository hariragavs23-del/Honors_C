"""
Federated server implementation for IIoT threat detection.
Coordinates training across multiple clients using Flower framework.
"""

import logging
import pickle
from typing import Dict, List, Optional, Tuple, Union
from sklearn.metrics import accuracy_score
from pathlib import Path
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Flower framework imports
try:
    import flwr as fl
    from flwr.common import (
        Parameters,
        Scalar,
        FitRes,
        EvaluateRes,
        parameters_to_ndarrays,
        ndarrays_to_parameters
    )
    from flwr.server.strategy import FedAvg
    from flwr.server.client_manager import SimpleClientManager
    FLOWER_AVAILABLE = True
except ImportError:
    FLOWER_AVAILABLE = False
    logger.warning("Flower framework not available. Install with: pip install flwr")


class IIoTFederatedServer:
    """Federated server for IIoT threat detection."""
    
    def __init__(
        self,
        num_rounds: int = 50,
        min_clients: int = 5,
        fraction_fit: float = 1.0,
        fraction_evaluate: float = 1.0,
        min_available_clients: int = 5,
        save_path: str = "results/models/",
        save_frequency: int = 10
    ):
        """
        Initialize federated server.
        
        Args:
            num_rounds: Number of federated rounds
            min_clients: Minimum number of clients for training
            fraction_fit: Fraction of clients used for training
            fraction_evaluate: Fraction of clients used for evaluation
            min_available_clients: Minimum available clients to start
            save_path: Path to save models
            save_frequency: Frequency of model checkpoints
        """
        if not FLOWER_AVAILABLE:
            raise ImportError("Flower framework is required for federated server")
        
        self.num_rounds = num_rounds
        self.min_clients = min_clients
        self.fraction_fit = fraction_fit
        self.fraction_evaluate = fraction_evaluate
        self.min_available_clients = min_available_clients
        self.save_path = Path(save_path)
        self.save_frequency = save_frequency
        
        self.save_path.mkdir(parents=True, exist_ok=True)
        
        # Training history
        self.history = {
            'rounds': [],
            'train_losses': [],
            'train_accuracies': [],
            'test_losses': [],
            'test_accuracies': [],
            'num_clients': []
        }
        
        logger.info(f"Federated server initialized: {num_rounds} rounds, "
                   f"min {min_clients} clients")
    
    def get_evaluate_fn(self, test_data: Optional[Tuple] = None):
        """
        Return evaluation function for centralized evaluation.
        
        Args:
            test_data: Optional test dataset (X, y)
            
        Returns:
            Evaluation function
        """
        def evaluate(
            server_round: int,
            parameters: Parameters,
            config: Dict[str, Scalar]
        ) -> Optional[Tuple[float, Dict[str, Scalar]]]:
            """Evaluate global model."""
            if test_data is None:
                return None
            
            logger.info(f"Server-side evaluation, round {server_round}")
            
            # This would evaluate the global model on a test set
            # For Random Forest, we skip this as weights don't directly transfer
            
            return None
        
        return evaluate
    
    def fit_config(self, server_round: int) -> Dict[str, Scalar]:
        """
        Generate training configuration for clients.
        
        Args:
            server_round: Current round number
            
        Returns:
            Configuration dictionary
        """
        config = {
            "server_round": server_round,
            "local_epochs": 1,
        }
        return config
    
    def evaluate_config(self, server_round: int) -> Dict[str, Scalar]:
        """
        Generate evaluation configuration for clients.
        
        Args:
            server_round: Current round number
            
        Returns:
            Configuration dictionary
        """
        config = {
            "server_round": server_round,
        }
        return config
    
    def save_checkpoint(self, server_round: int, parameters: Parameters) -> None:
        """
        Save model checkpoint.
        
        Args:
            server_round: Current round number
            parameters: Model parameters
        """
        checkpoint_path = self.save_path / f"model_round_{server_round}.pkl"
        
        # Convert parameters to numpy arrays
        arrays = parameters_to_ndarrays(parameters)
        
        checkpoint = {
            'round': server_round,
            'parameters': arrays,
            'history': self.history
        }
        
        with open(checkpoint_path, 'wb') as f:
            pickle.dump(checkpoint, f)
        
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def start(
        self,
        server_address: str = "localhost:8080",
        initial_parameters: Optional[Parameters] = None
    ) -> None:
        """
        Start federated learning server.
        
        Args:
            server_address: Server address
            initial_parameters: Initial model parameters
        """
        logger.info("="*60)
        logger.info("Starting Federated Learning Server")
        logger.info(f"Address: {server_address}")
        logger.info(f"Rounds: {self.num_rounds}")
        logger.info("="*60)
        
        # Create strategy
        strategy = FedAvg(
            fraction_fit=self.fraction_fit,
            fraction_evaluate=self.fraction_evaluate,
            min_fit_clients=self.min_clients,
            min_evaluate_clients=self.min_clients,
            min_available_clients=self.min_available_clients,
            evaluate_fn=self.get_evaluate_fn(),
            on_fit_config_fn=self.fit_config,
            on_evaluate_config_fn=self.evaluate_config,
            initial_parameters=initial_parameters
        )
        
        # Start server
        try:
            history = fl.server.start_server(
                server_address=server_address,
                config=fl.server.ServerConfig(num_rounds=self.num_rounds),
                strategy=strategy
            )
            
            # Save final model and history
            logger.info("\nTraining complete! Saving final results...")
            self._process_history(history)
            
        except Exception as e:
            logger.error(f"Error during federated training: {e}")
            raise
    
    def _process_history(self, history) -> None:
        """
        Process and save training history.
        
        Args:
            history: Training history from Flower
        """
        # Extract metrics from history
        if hasattr(history, 'losses_distributed'):
            for round_num, (loss, _) in history.losses_distributed:
                self.history['rounds'].append(round_num)
                self.history['train_losses'].append(loss)
        
        if hasattr(history, 'metrics_distributed'):
            for metric_name, values in history.metrics_distributed.items():
                if metric_name == 'accuracy':
                    for round_num, value in values:
                        self.history['train_accuracies'].append(value)
        
        # Save history
        history_path = self.save_path / "training_history.pkl"
        with open(history_path, 'wb') as f:
            pickle.dump(self.history, f)
        
        logger.info(f"Training history saved: {history_path}")


class SimulatedFederatedServer:
    """
    Simulated federated server for testing without network.
    Useful for development and debugging.
    """
    
    def __init__(
        self,
        num_clients: int = 10,
        num_rounds: int = 50,
        save_path: str = "results/models/"
    ):
        """
        Initialize simulated server.
        
        Args:
            num_clients: Number of clients to simulate
            num_rounds: Number of training rounds
            save_path: Path to save models
        """
        self.num_clients = num_clients
        self.num_rounds = num_rounds
        self.save_path = Path(save_path)
        self.save_path.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            'rounds': [],
            'train_accuracies': [],
            'test_accuracies': [],
            'avg_losses': []
        }
        
        logger.info(f"Simulated server initialized: {num_clients} clients, "
                   f"{num_rounds} rounds")
    
    def run_simulation(
        self,
        clients: List,
        aggregation_fn
    ) -> Dict:
        """
        Run simulated federated learning.
        
        Args:
            clients: List of client instances
            aggregation_fn: Function to aggregate client models
            
        Returns:
            Training history
        """
        logger.info("="*60)
        logger.info("Starting Simulated Federated Learning")
        logger.info("="*60)
        
        # Initial global parameters
        global_parameters = None
        
        for round_num in range(1, self.num_rounds + 1):
            logger.info(f"\n{'='*60}")
            logger.info(f"Round {round_num}/{self.num_rounds}")
            logger.info(f"{'='*60}")
            
            # Client training
            client_parameters = []
            client_metrics = []
            client_sizes = []
            
            for client in clients:
                # Get initial parameters
                if global_parameters is None:
                    params = client.get_parameters()
                else:
                    params = global_parameters
                
                # Train
                config = {'server_round': round_num}
                updated_params, num_samples, metrics = client.fit(params, config)
                
                client_parameters.append(updated_params)
                client_metrics.append(metrics)
                client_sizes.append(num_samples)
            
            # Aggregate models
            logger.info(f"\nAggregating {len(client_parameters)} client models...")
            global_parameters = aggregation_fn(client_parameters, client_sizes)

            # Attempt to compute consensus Random Forest predictions across clients
            # This uses per-estimator predictions on a shared reference set (if available)
            try:
                ref_X_path = Path("results/test_set_X.npy")
                ref_y_path = Path("results/test_set_y.npy")
                if ref_X_path.exists() and ref_y_path.exists():
                    X_ref = np.load(ref_X_path)
                    y_ref = np.load(ref_y_path)

                    # Collect per-client per-tree predictions
                    client_tree_preds = []  # list of arrays shape (n_samples, n_trees)

                    for client in clients:
                        try:
                            # Access underlying sklearn estimators if present
                            rf = getattr(client.model, 'model', None) or getattr(client, 'model', None)
                            estimators = getattr(rf, 'estimators_', None)
                            if estimators is None:
                                raise AttributeError("No estimators_ on client model")

                            # For each estimator get predictions on reference set
                            tree_preds = np.stack([est.predict(X_ref) for est in estimators], axis=1)
                            client_tree_preds.append(tree_preds)
                        except Exception:
                            # If any client cannot provide per-tree preds, skip consensus
                            client_tree_preds = []
                            break

                    if client_tree_preds:
                        # Convert to array: (n_clients, n_samples, n_trees)
                        stacked = np.stack(client_tree_preds, axis=0)

                        # Helper: mode across axis 0 (clients) for each (sample, tree)
                        def mode_across_clients(arr):
                            # arr shape: (n_clients,)
                            vals, counts = np.unique(arr, return_counts=True)
                            return vals[np.argmax(counts)]

                        n_clients, n_samples, n_trees = stacked.shape

                        consensus_tree_preds = np.zeros((n_samples, n_trees), dtype=int)
                        for i in range(n_samples):
                            for t in range(n_trees):
                                consensus_tree_preds[i, t] = mode_across_clients(stacked[:, i, t])

                        # Now majority vote across trees for each sample
                        final_preds = np.zeros(n_samples, dtype=int)
                        for i in range(n_samples):
                            vals, counts = np.unique(consensus_tree_preds[i, :], return_counts=True)
                            final_preds[i] = vals[np.argmax(counts)]

                        avg_test_acc = float(accuracy_score(y_ref, final_preds))
                        test_accuracies = [avg_test_acc] * len(clients)
                        logger.info(f"Consensus aggregated RF test accuracy (round {round_num}): {avg_test_acc:.4f}")
                    else:
                        # Fallback to mean of client evaluate metrics below
                        test_accuracies = []
                else:
                    test_accuracies = []
            except Exception as e:
                logger.warning(f"Consensus aggregation failed: {e}")
                test_accuracies = []
            
            # Evaluate clients
            test_losses = []
            test_accuracies = []
            
            for client in clients:
                loss, _, metrics = client.evaluate(global_parameters, config)
                test_losses.append(loss)
                test_accuracies.append(metrics['test_accuracy'])
            
            # Record metrics
            avg_train_acc = np.mean([m['train_accuracy'] for m in client_metrics])
            avg_test_acc = np.mean(test_accuracies)
            avg_loss = np.mean(test_losses)
            
            self.history['rounds'].append(round_num)
            self.history['train_accuracies'].append(avg_train_acc)
            self.history['test_accuracies'].append(avg_test_acc)
            self.history['avg_losses'].append(avg_loss)
            
            logger.info(f"\nRound {round_num} Results:")
            logger.info(f"  Avg Train Accuracy: {avg_train_acc:.4f}")
            logger.info(f"  Avg Test Accuracy: {avg_test_acc:.4f}")
            logger.info(f"  Avg Loss: {avg_loss:.4f}")
            
            # Save checkpoint
            if round_num % 10 == 0:
                checkpoint_path = self.save_path / f"checkpoint_round_{round_num}.pkl"
                with open(checkpoint_path, 'wb') as f:
                    pickle.dump({
                        'round': round_num,
                        'parameters': global_parameters,
                        'history': self.history
                    }, f)
                logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # Save final results
        final_path = self.save_path / "final_model.pkl"
        with open(final_path, 'wb') as f:
            pickle.dump({
                'parameters': global_parameters,
                'history': self.history
            }, f)
        
        history_path = self.save_path / "training_history.pkl"
        with open(history_path, 'wb') as f:
            pickle.dump(self.history, f)
        
        logger.info("="*60)
        logger.info("Simulation Complete!")
        logger.info(f"Final Test Accuracy: {self.history['test_accuracies'][-1]:.4f}")
        logger.info("="*60)
        
        return self.history


def main():
    """Test server implementation."""
    logger.info("="*60)
    logger.info("Testing Federated Server Implementation")
    logger.info("="*60)
    
    if FLOWER_AVAILABLE:
        # Test server initialization
        logger.info("\n1. Testing server initialization...")
        server = IIoTFederatedServer(
            num_rounds=10,
            min_clients=2,
            save_frequency=5
        )
        logger.info("Server initialized successfully")
        
        # Test config generation
        logger.info("\n2. Testing config generation...")
        fit_config = server.fit_config(1)
        eval_config = server.evaluate_config(1)
        logger.info(f"Fit config: {fit_config}")
        logger.info(f"Eval config: {eval_config}")
    
    # Test simulated server
    logger.info("\n3. Testing simulated server...")
    sim_server = SimulatedFederatedServer(
        num_clients=3,
        num_rounds=5
    )
    logger.info("Simulated server initialized")
    
    logger.info("="*60)
    logger.info("Server Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
