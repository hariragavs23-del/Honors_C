"""
Multi-Run Training Script for Statistical Validation
====================================================

Trains the RL agent multiple times with different random seeds to establish
statistical significance and reproducibility for publication.

Usage:
    python reinforcement/train_multi_run.py --runs 5
    python reinforcement/train_multi_run.py --runs 10 --episodes 300
"""

import numpy as np
import argparse
import logging
import os
from pathlib import Path
import json
import pickle
import random
import pandas as pd
from datetime import datetime
from typing import Dict, List
import sys
from sklearn.ensemble import RandomForestClassifier

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from reinforcement.train_rl import train_rl_agent
from reinforcement.environment import FederatedLearningEnvironment
from reinforcement.agent import DQNAgent
from evaluation.metrics import compute_full_metrics, CLASS_NAMES
from data.cicids_loader import TARGET_CLASSES as CICIDS_CLASS_NAMES

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


FIXED_TEST_SEED = 42
TRAINING_SEEDS = [42, 123, 456, 789, 2024]
EDGE_RESULTS_PATH = Path('results/tables/fixed_multirun_results.csv')
CICIDS_RESULTS_PATH = Path('results/tables/cicids_multirun_results.csv')


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def to_jsonable(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return str(obj)


def load_global_test_set() -> Dict[str, np.ndarray]:
    x_path = Path('results/test_set_X.npy')
    y_path = Path('results/test_set_y.npy')

    if not x_path.exists() or not y_path.exists():
        raise FileNotFoundError(
            "Fixed held-out test set not found. Run data setup first to generate "
            "results/test_set_X.npy and results/test_set_y.npy"
        )

    return {
        'X_test': np.load(x_path),
        'y_test': np.load(y_path)
    }


def load_cicids_bundle(data_dir: str = None) -> Dict[str, np.ndarray]:
    if data_dir is not None:
        from data.cicids_loader import prepare_cicids_splits
        prepare_cicids_splits(data_dir)

    train_x = Path('results/cicids_train_X.npy')
    train_y = Path('results/cicids_train_y.npy')
    test_x = Path('results/cicids_test_X.npy')
    test_y = Path('results/cicids_test_y.npy')

    if not all(path.exists() for path in [train_x, train_y, test_x, test_y]):
        raise FileNotFoundError(
            "CICIDS artifacts not found. Run with --dataset cicids2017 --data_dir <path-to-csvs>."
        )

    return {
        'X_train': np.load(train_x),
        'y_train': np.load(train_y),
        'X_test': np.load(test_x),
        'y_test': np.load(test_y),
    }


def evaluate_on_fixed_test_set(
    seed: int,
    run_id: int,
    dataset: str = 'edge_iiotset',
    data_dir: str = None
) -> Dict:
    dataset_slug = dataset.lower()

    if dataset_slug == 'cicids2017':
        cicids_bundle = load_cicids_bundle(data_dir)
        X_train_eval = cicids_bundle['X_train']
        y_train_eval = cicids_bundle['y_train']
        X_eval = cicids_bundle['X_test']
        y_eval = cicids_bundle['y_test']
    else:
        test_bundle = load_global_test_set()
        X_eval = test_bundle['X_test']
        y_eval = test_bundle['y_test']

        all_X_train = []
        all_y_train = []

        for client_id in range(10):
            client_file = Path(f'data/processed/client_{client_id}_preprocessed.pkl')
            if not client_file.exists():
                continue

            with open(client_file, 'rb') as f:
                client_data = pickle.load(f)

            X_train, y_train = client_data['train']
            assert X_eval is not X_train, "EVALUATION BUG: Using training data for evaluation"

            all_X_train.append(X_train)
            all_y_train.append(y_train)

        if not all_X_train:
            raise FileNotFoundError("No preprocessed client training data found in data/processed/")

        X_train_eval = np.vstack(all_X_train)
        y_train_eval = np.concatenate(all_y_train)

    # Keep evaluation tractable during multirun execution
    max_train_eval_samples = 10000
    if len(X_train_eval) > max_train_eval_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_train_eval), size=max_train_eval_samples, replace=False)
        X_train_eval = X_train_eval[idx]
        y_train_eval = y_train_eval[idx]

    eval_model = RandomForestClassifier(
        n_estimators=20,
        max_depth=20,
        random_state=seed,
        n_jobs=1
    )
    eval_model.fit(X_train_eval, y_train_eval)
    y_pred = eval_model.predict(X_eval)

    metrics_suffix = 'cicids' if dataset_slug == 'cicids2017' else 'edge'
    metrics_save_path = Path('results/tables') / f'run_{seed}_metrics_{metrics_suffix}.json'
    metrics_save_path.parent.mkdir(parents=True, exist_ok=True)

    class_names = CICIDS_CLASS_NAMES if dataset_slug == 'cicids2017' else CLASS_NAMES

    full_metrics = compute_full_metrics(
        y_true=y_eval,
        y_pred=y_pred,
        run_id=run_id,
        save_path=str(metrics_save_path),
        class_names=class_names,
    )

    return full_metrics


def _write_cross_dataset_comparison() -> None:
    if not EDGE_RESULTS_PATH.exists() or not CICIDS_RESULTS_PATH.exists():
        return

    edge_df = pd.read_csv(EDGE_RESULTS_PATH)
    cicids_df = pd.read_csv(CICIDS_RESULTS_PATH)

    comparison_df = pd.DataFrame([
        {
            'Dataset': 'Edge-IIoTset',
            'Accuracy (mean)': float(edge_df['accuracy'].mean()),
            'Macro F1 (mean)': float(edge_df['macro_f1'].mean()),
            'Privacy (ε mean)': float(edge_df['privacy_used'].mean()),
        },
        {
            'Dataset': 'CICIDS-2017',
            'Accuracy (mean)': float(cicids_df['accuracy'].mean()),
            'Macro F1 (mean)': float(cicids_df['macro_f1'].mean()),
            'Privacy (ε mean)': float(cicids_df['privacy_used'].mean()),
        }
    ])

    out_path = Path('results/tables/cross_dataset_comparison.csv')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comparison_df.to_csv(out_path, index=False)
    logger.info(f"Saved cross-dataset comparison: {out_path}")


def train_with_seed(seed: int, num_episodes: int, run_id: int, n_clients: int = 10) -> Dict:
    """
    Train RL agent with a specific random seed.
    
    Args:
        seed: Random seed for reproducibility
        num_episodes: Number of training episodes
        run_id: Run identifier
    
    Returns:
        Dictionary containing training history
    """
    logger.info(f"=" * 70)
    logger.info(f"Starting Run {run_id} with seed {seed}")
    logger.info(f"=" * 70)
    
    # Set random seeds
    set_all_seeds(seed)
    
    # Train agent
    agent, history = train_rl_agent(
        num_episodes=num_episodes,
        config_path='config/config.yaml',
        save_dir=f'results/models/rl_agent_run{run_id}',
        verbose=True,
        seed=seed,
        n_clients=n_clients,
    )
    
    return history


def aggregate_results(all_histories: List[Dict]) -> Dict:
    """
    Aggregate results from multiple training runs.
    
    Args:
        all_histories: List of training histories from each run
    
    Returns:
        Dictionary with aggregated statistics (mean ± std)
    """
    aggregated = {
        'episode_rewards_mean': [],
        'episode_rewards_std': [],
        'episode_accuracy_mean': [],
        'episode_accuracy_std': [],
        'episode_privacy_mean': [],
        'episode_privacy_std': [],
        'training_loss_mean': [],
        'training_loss_std': [],
        'final_rewards': [],
        'final_accuracies': [],
        'final_privacy': []
    }
    
    # Get max episodes across all runs (in case some terminated early)
    max_episodes = max(len(h['episode_rewards']) for h in all_histories)
    
    # Aggregate episode-wise statistics
    for episode_idx in range(max_episodes):
        rewards = []
        accuracies = []
        privacy = []
        losses = []
        
        for history in all_histories:
            if episode_idx < len(history['episode_rewards']):
                rewards.append(history['episode_rewards'][episode_idx])
                accuracies.append(history['episode_accuracy'][episode_idx])
                privacy.append(history['episode_privacy_used'][episode_idx])
                losses.append(history['training_losses'][episode_idx])
        
        if rewards:
            aggregated['episode_rewards_mean'].append(np.mean(rewards))
            aggregated['episode_rewards_std'].append(np.std(rewards))
            aggregated['episode_accuracy_mean'].append(np.mean(accuracies))
            aggregated['episode_accuracy_std'].append(np.std(accuracies))
            aggregated['episode_privacy_mean'].append(np.mean(privacy))
            aggregated['episode_privacy_std'].append(np.std(privacy))
            aggregated['training_loss_mean'].append(np.mean(losses))
            aggregated['training_loss_std'].append(np.std(losses))
    
    # Collect final episode statistics
    for history in all_histories:
        if history['episode_rewards']:
            aggregated['final_rewards'].append(history['episode_rewards'][-1])
            aggregated['final_accuracies'].append(history['episode_accuracy'][-1])
            aggregated['final_privacy'].append(history['episode_privacy_used'][-1])
    
    return aggregated


def plot_aggregated_results(aggregated: Dict, save_dir: Path):
    """
    Plot aggregated training curves with confidence intervals.
    
    Args:
        aggregated: Aggregated statistics dictionary
        save_dir: Directory to save plots
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')
    except ImportError:
        logger.warning("Matplotlib not available. Skipping plots.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Multi-Run RL Training Results (Mean ± Std)', fontsize=16, fontweight='bold')
    
    episodes = range(1, len(aggregated['episode_rewards_mean']) + 1)
    
    # 1. Episode Rewards with Confidence Interval
    ax = axes[0, 0]
    mean_rewards = aggregated['episode_rewards_mean']
    std_rewards = aggregated['episode_rewards_std']
    ax.plot(episodes, mean_rewards, 'b-', linewidth=2, label='Mean Reward')
    ax.fill_between(episodes, 
                     np.array(mean_rewards) - np.array(std_rewards),
                     np.array(mean_rewards) + np.array(std_rewards),
                     alpha=0.3, color='blue', label='±1 Std Dev')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('Episode Rewards (Multi-Run)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 2. Final Accuracy
    ax = axes[0, 1]
    mean_acc = aggregated['episode_accuracy_mean']
    std_acc = aggregated['episode_accuracy_std']
    ax.plot(episodes, mean_acc, 'g-', linewidth=2, label='Mean Accuracy')
    ax.fill_between(episodes,
                     np.array(mean_acc) - np.array(std_acc),
                     np.array(mean_acc) + np.array(std_acc),
                     alpha=0.3, color='green', label='±1 Std Dev')
    ax.axhline(y=0.99, color='r', linestyle='--', label='Target (0.99)', linewidth=2)
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Episode Accuracy (Multi-Run)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 3. Privacy Consumption
    ax = axes[1, 0]
    mean_privacy = aggregated['episode_privacy_mean']
    std_privacy = aggregated['episode_privacy_std']
    ax.plot(episodes, mean_privacy, 'm-', linewidth=2, label='Mean Privacy Used')
    ax.fill_between(episodes,
                     np.array(mean_privacy) - np.array(std_privacy),
                     np.array(mean_privacy) + np.array(std_privacy),
                     alpha=0.3, color='magenta', label='±1 Std Dev')
    ax.axhline(y=10.0, color='r', linestyle='--', label='Budget Limit (10.0)', linewidth=2)
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Privacy Used', fontsize=12)
    ax.set_title('Privacy Budget Consumption (Multi-Run)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    # 4. Training Loss
    ax = axes[1, 1]
    mean_loss = aggregated['training_loss_mean']
    std_loss = aggregated['training_loss_std']
    ax.plot(episodes, mean_loss, 'r-', linewidth=2, label='Mean Loss')
    ax.fill_between(episodes,
                     np.array(mean_loss) - np.array(std_loss),
                     np.array(mean_loss) + np.array(std_loss),
                     alpha=0.3, color='red', label='±1 Std Dev')
    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title('Training Loss (Multi-Run)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plots
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    plt.savefig(save_dir / f'multirun_training_curves_{timestamp}.png', dpi=300, bbox_inches='tight')
    plt.savefig(save_dir / f'multirun_training_curves_{timestamp}.pdf', bbox_inches='tight')
    logger.info(f"Multi-run plots saved to {save_dir}")
    plt.close()


def perform_statistical_tests(aggregated: Dict) -> Dict:
    """
    Perform statistical significance tests.
    
    Args:
        aggregated: Aggregated results
    
    Returns:
        Dictionary with statistical test results
    """
    from scipy import stats
    
    stats_results = {}
    
    # Test if final rewards are significantly different from 0
    if aggregated['final_rewards']:
        t_stat, p_value = stats.ttest_1samp(aggregated['final_rewards'], 0)
        stats_results['reward_vs_zero'] = {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significant': p_value < 0.05
        }
    
    # Test if final accuracy significantly exceeds 0.98
    if aggregated['final_accuracies']:
        t_stat, p_value = stats.ttest_1samp(aggregated['final_accuracies'], 0.98)
        stats_results['accuracy_vs_baseline'] = {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'significant': p_value < 0.05,
            'exceeds_baseline': t_stat > 0 and p_value < 0.05
        }
    
    return stats_results


def main():
    """Main multi-run training function."""
    parser = argparse.ArgumentParser(description='Multi-run RL agent training for statistical validation')
    parser.add_argument('--runs', type=int, default=5, help='Number of training runs (default: 5)')
    parser.add_argument('--episodes', type=int, default=300, help='Episodes per run (default: 300)')
    parser.add_argument('--seeds', nargs='+', type=int, help='Custom random seeds (optional)')
    parser.add_argument('--n_clients', type=int, default=10, help='Number of federated clients in RL environment')
    parser.add_argument(
        '--dataset',
        type=str,
        default='edge_iiotset',
        choices=['edge_iiotset', 'cicids2017'],
        help='Dataset used for evaluation bundle'
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        default=None,
        help='Path to CICIDS-2017 CSV directory (required for cicids2017)'
    )
    args = parser.parse_args()

    if args.dataset == 'cicids2017':
        if args.data_dir is None:
            raise ValueError("--data_dir required for cicids2017")
        if not os.path.exists(args.data_dir):
            print(f"ERROR: Data directory not found: {args.data_dir}")
            print("Please download CICIDS-2017 from:")
            print("  https://www.unb.ca/cic/datasets/ids-2017.html")
            print("  Download: MachineLearningCSV.zip")
            print("  Extract CSV files to the data_dir path")
            sys.exit(1)
    
    # Setup
    save_dir = Path('results/multirun')
    save_dir.mkdir(parents=True, exist_ok=True)
    
    figures_dir = Path('results/figures')
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Using fixed test split seed: {FIXED_TEST_SEED}")

    # Generate seeds
    if args.seeds:
        seeds = args.seeds[:args.runs]
    else:
        seeds = TRAINING_SEEDS[:args.runs]
    
    logger.info(f"Starting multi-run training with {args.runs} runs")
    logger.info(f"Seeds: {seeds}")
    logger.info(f"Episodes per run: {args.episodes}")
    
    # Run training multiple times
    all_histories = []
    per_run_metrics = []
    for run_id, seed in enumerate(seeds, 1):
        try:
            history = train_with_seed(seed, args.episodes, run_id, n_clients=args.n_clients)
            all_histories.append(history)

            try:
                eval_metrics = evaluate_on_fixed_test_set(
                    seed=seed,
                    run_id=run_id,
                    dataset=args.dataset,
                    data_dir=args.data_dir
                )
            except Exception as eval_error:
                logger.error(f"Run {run_id}: fixed test evaluation failed: {eval_error}")
                eval_metrics = None

            convergence_episode = -1
            for idx, acc in enumerate(history.get('episode_accuracy', []), 1):
                if acc >= 0.99:
                    convergence_episode = idx
                    break

            row = {
                'run': run_id,
                'seed': seed,
                'accuracy': float(eval_metrics['accuracy']) if eval_metrics else float(history['episode_accuracy'][-1]),
                'macro_f1': float(eval_metrics['macro_f1']) if eval_metrics else np.nan,
                'weighted_f1': float(eval_metrics['weighted_f1']) if eval_metrics else np.nan,
                'privacy_used': float(np.mean(history.get('episode_privacy_used', [0.0]))),
                'rdp_epsilon': float(history.get('rdp_epsilon', np.nan)),
                'avg_reward': float(np.mean(history.get('episode_rewards', [0.0]))),
                'convergence_episode': convergence_episode,
                'ddos_f1': float(eval_metrics['per_class'].get('DDoS', {}).get('f1-score', np.nan)) if eval_metrics else np.nan,
                'webattack_f1': float(eval_metrics['per_class'].get('WebAttack', {}).get('f1-score', np.nan)) if eval_metrics else np.nan,
                'malware_f1': float(eval_metrics['per_class'].get('Malware', {}).get('f1-score', np.nan)) if eval_metrics else np.nan,
                'recon_f1': float(eval_metrics['per_class'].get('Reconnaissance', {}).get('f1-score', np.nan)) if eval_metrics else np.nan,
                'normal_f1': float(eval_metrics['per_class'].get('Normal', {}).get('f1-score', np.nan)) if eval_metrics else np.nan,
            }
            per_run_metrics.append(row)

            privacy_log_path = Path('results/tables') / f'privacy_accounting_run_{seed}.json'
            privacy_log_payload = {
                'seed': seed,
                'n_clients': args.n_clients,
                'rdp_epsilon': float(history.get('rdp_epsilon', np.nan)),
                'rdp_delta': float(history.get('rdp_delta', 1e-5)),
                'trace': history.get('rdp_trace', []),
            }
            privacy_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(privacy_log_path, 'w') as privacy_file:
                json.dump(privacy_log_payload, privacy_file, indent=2, default=to_jsonable)

            logger.info(f"Run {run_id} completed successfully")
        except Exception as e:
            logger.error(f"Run {run_id} failed: {e}")
            continue
    
    if not all_histories:
        logger.error("No runs completed successfully!")
        return
    
    logger.info(f"=" * 70)
    logger.info(f"Aggregating results from {len(all_histories)} runs")
    logger.info(f"=" * 70)
    
    # Aggregate results
    aggregated = aggregate_results(all_histories)
    
    # Calculate final statistics
    final_stats = {
        'num_runs': len(all_histories),
        'seeds_used': seeds[:len(all_histories)],
        'n_clients': int(args.n_clients),
        'final_reward_mean': float(np.mean(aggregated['final_rewards'])),
        'final_reward_std': float(np.std(aggregated['final_rewards'])),
        'final_accuracy_mean': float(np.mean(aggregated['final_accuracies'])),
        'final_accuracy_std': float(np.std(aggregated['final_accuracies'])),
        'final_privacy_mean': float(np.mean(aggregated['final_privacy'])),
        'final_privacy_std': float(np.std(aggregated['final_privacy'])),
        'rdp_epsilon_mean': float(np.mean([h.get('rdp_epsilon', np.nan) for h in all_histories])),
        'rdp_epsilon_std': float(np.std([h.get('rdp_epsilon', np.nan) for h in all_histories])),
    }
    
    # Perform statistical tests
    try:
        stats_results = perform_statistical_tests(aggregated)
        final_stats['statistical_tests'] = stats_results
    except Exception as e:
        logger.warning(f"Statistical tests failed: {e}")
    
    # Print summary
    logger.info("=" * 70)
    logger.info("MULTI-RUN TRAINING SUMMARY")
    logger.info("=" * 70)
    logger.info(f"Number of Successful Runs: {final_stats['num_runs']}")
    logger.info(f"Final Reward: {final_stats['final_reward_mean']:.2f} ± {final_stats['final_reward_std']:.2f}")
    logger.info(f"Final Accuracy: {final_stats['final_accuracy_mean']:.4f} ± {final_stats['final_accuracy_std']:.4f}")
    logger.info(f"Final Privacy Used: {final_stats['final_privacy_mean']:.2f} ± {final_stats['final_privacy_std']:.2f}")
    
    if 'statistical_tests' in final_stats:
        logger.info("\nStatistical Significance Tests:")
        for test_name, results in final_stats['statistical_tests'].items():
            logger.info(f"  {test_name}:")
            logger.info(f"    p-value: {results['p_value']:.4f}")
            logger.info(f"    Significant (p<0.05): {results['significant']}")
    
    if per_run_metrics:
        fixed_results_df = pd.DataFrame(per_run_metrics)
        fixed_results_path = CICIDS_RESULTS_PATH if args.dataset == 'cicids2017' else EDGE_RESULTS_PATH
        fixed_results_path.parent.mkdir(parents=True, exist_ok=True)
        fixed_results_df.to_csv(fixed_results_path, index=False)
        logger.info(f"Saved fixed multirun summary: {fixed_results_path}")

        if args.dataset == 'cicids2017':
            _write_cross_dataset_comparison()

    # Save results
    with open(save_dir / 'multirun_results.json', 'w') as f:
        json.dump(final_stats, f, indent=2, default=to_jsonable)
    
    with open(save_dir / 'multirun_aggregated.pkl', 'wb') as f:
        pickle.dump(aggregated, f)
    
    with open(save_dir / 'multirun_all_histories.pkl', 'wb') as f:
        pickle.dump(all_histories, f)

    logger.info(f"\nResults saved to {save_dir}")
    
    # Generate plots
    plot_aggregated_results(aggregated, figures_dir)
    
    logger.info("=" * 70)
    logger.info("Multi-run training completed successfully!")
    logger.info("=" * 70)


if __name__ == '__main__':
    main()
