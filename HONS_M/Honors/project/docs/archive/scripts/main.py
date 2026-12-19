"""
Main orchestration script for IIoT Federated Learning System.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from data.load_dataset import DatasetLoader
from data.preprocess import preprocess_all_clients
from config.experiment_config import ExperimentConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/main.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def setup_data(config: ExperimentConfig, dataset: str = 'edge_iiotset', data_dir: str = None) -> None:
    """
    Setup data pipeline: load and preprocess data.
    
    Args:
        config: Experiment configuration
    """
    logger.info("="*60)
    logger.info("STEP 1: Data Setup")
    logger.info("="*60)
    
    if dataset == 'cicids2017':
        if data_dir is None:
            raise ValueError("--data_dir required for cicids2017")
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        from data.cicids_loader import prepare_cicids_splits

        logger.info("\nPreparing CICIDS-2017 train/test splits...")
        prepare_cicids_splits(data_dir)
        logger.info("CICIDS-2017 artifacts saved under results/ and results/models/")
    else:
        # Load and split Edge-IIoTset dataset
        loader = DatasetLoader(
            dataset_name=config.get('dataset.name', 'edge-iiotset'),
            data_path=config.get('dataset.path', 'data/raw/'),
            num_clients=config.get('dataset.num_clients', 10),
            split_ratio=config.get('dataset.split_ratio', 0.8),
            partition_seed=config.get('experiment.seed', 42)
        )

        loader.process_and_save()

        # Preprocess data
        logger.info("\nPreprocessing data...")
        preprocess_all_clients(
            num_clients=config.get('dataset.num_clients', 10),
            data_path='data/processed/'
        )
    
    logger.info("\n✓ Data setup complete!")


def run_baseline_experiments(config: ExperimentConfig) -> None:
    """
    Run baseline experiments.
    
    Args:
        config: Experiment configuration
    """
    logger.info("\n" + "="*60)
    logger.info("STEP 2: Baseline Experiments")
    logger.info("="*60)
    
    from experiments.run_baseline import main as run_baseline
    run_baseline()
    
    logger.info("\n✓ Baseline experiments complete!")


def run_federated_experiments(config: ExperimentConfig) -> None:
    """
    Run federated learning experiments.
    
    Args:
        config: Experiment configuration
    """
    logger.info("\n" + "="*60)
    logger.info("STEP 3: Federated Learning Experiments")
    logger.info("="*60)
    
    from experiments.run_federated import main as run_federated
    run_federated()
    
    logger.info("\n✓ Federated experiments complete!")


def run_evaluation(config: ExperimentConfig) -> None:
    """
    Run comprehensive evaluation.
    
    Args:
        config: Experiment configuration
    """
    logger.info("\n" + "="*60)
    logger.info("STEP 4: Comprehensive Evaluation")
    logger.info("="*60)
    
    from experiments.evaluate import main as run_evaluate
    run_evaluate()
    
    logger.info("\n✓ Evaluation complete!")


def main():
    """Main orchestration function."""
    parser = argparse.ArgumentParser(
        description='Privacy-Preserving Federated Learning for IIoT Threat Intelligence'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        default='full',
        choices=['full', 'data', 'baseline', 'federated', 'evaluate'],
        help='Execution mode (default: full)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--skip-data',
        action='store_true',
        help='Skip data preparation (use existing processed data)'
    )

    parser.add_argument(
        '--dataset',
        type=str,
        default='edge_iiotset',
        choices=['edge_iiotset', 'cicids2017'],
        help='Dataset to use for training and evaluation'
    )

    parser.add_argument(
        '--data_dir',
        type=str,
        default=None,
        help='Path to dataset directory (required for cicids2017)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    logger.info("="*60)
    logger.info("IIoT Privacy-Preserving Federated Learning System")
    logger.info("="*60)
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Config: {args.config}")
    logger.info(f"Dataset: {args.dataset}")
    
    config = ExperimentConfig(args.config)
    
    # Create necessary directories
    Path('logs').mkdir(exist_ok=True)
    Path('results/models').mkdir(parents=True, exist_ok=True)
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    Path('results/tables').mkdir(parents=True, exist_ok=True)
    
    try:
        if args.mode == 'full':
            # Run complete pipeline
            if not args.skip_data:
                setup_data(config, dataset=args.dataset, data_dir=args.data_dir)
            
            run_baseline_experiments(config)
            run_federated_experiments(config)
            run_evaluation(config)
            
        elif args.mode == 'data':
            setup_data(config, dataset=args.dataset, data_dir=args.data_dir)
            
        elif args.mode == 'baseline':
            run_baseline_experiments(config)
            
        elif args.mode == 'federated':
            run_federated_experiments(config)
            
        elif args.mode == 'evaluate':
            run_evaluation(config)
        
        logger.info("\n" + "="*60)
        logger.info("✓ PIPELINE COMPLETE!")
        logger.info("="*60)
        logger.info("\nResults saved to:")
        logger.info(f"  - Models: results/models/")
        logger.info(f"  - Figures: results/figures/")
        logger.info(f"  - Tables: results/tables/")
        logger.info(f"  - Logs: logs/")
        
    except Exception as e:
        logger.error(f"\n✗ Pipeline failed with error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
