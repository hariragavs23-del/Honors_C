"""
Generate Publication-Quality Plots for IEEE Paper
Includes confidence intervals, multi-run aggregation, and comparison plots
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import pandas as pd
from pathlib import Path
from scipy import stats
import logging
from typing import Dict

# Publication-quality settings
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.figsize'] = (12, 8)

logger = logging.getLogger(__name__)

def load_run_history(run_id: int) -> Dict:
    """Load training history for a specific run"""
    path = Path(f'results/models/rl_agent_run{run_id}/training_history.json')
    with open(path, 'r') as f:
        return json.load(f)

def moving_average(data, window=10):
    """Compute moving average"""
    return np.convolve(data, np.ones(window)/window, mode='valid')

def plot_multi_run_training_curves():
    """Plot training curves with confidence intervals from all 5 runs"""
    print("\n📊 Generating multi-run training curves with confidence intervals...")
    
    # Load all runs
    all_runs = []
    for i in range(1, 6):
        history = load_run_history(i)
        all_runs.append(history)
    
    # Find minimum length for alignment
    min_length = min(len(run['episode_rewards']) for run in all_runs)
    
    # Extract metrics for all runs
    metrics = ['episode_rewards', 'episode_accuracy', 'episode_privacy_used', 'episode_lengths']
    metric_names = ['Reward', 'Accuracy', 'Privacy Usage (ε)', 'Episode Length']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('RL Agent Training Performance (5 Independent Runs)', fontsize=14, fontweight='bold')
    axes = axes.flatten()
    
    for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx]
        
        # Stack all runs
        data = np.array([run[metric][:min_length] for run in all_runs])
        
        # Compute statistics
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        
        # Smooth for visualization
        window = 10
        episodes = np.arange(len(mean))
        
        # Plot individual runs (light)
        for i, run_data in enumerate(data):
            ax.plot(episodes, run_data, alpha=0.2, linewidth=0.8, color='gray')
        
        # Plot mean with confidence interval
        ax.plot(episodes, mean, 'b-', linewidth=2, label='Mean')
        ax.fill_between(episodes, mean - std, mean + std, alpha=0.3, color='blue', label='±1 Std')
        
        ax.set_xlabel('Episode')
        ax.set_ylabel(name)
        ax.set_title(f'{name} Over Training')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    save_path = Path('results/figures/publication_multirun_training.png')
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()

def plot_convergence_analysis():
    """Plot convergence speed analysis"""
    print("\n📊 Generating convergence analysis...")
    
    # Load all runs
    all_runs = [load_run_history(i) for i in range(1, 6)]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Episodes to convergence
    ax = axes[0]
    episodes_to_target = []
    for i, run in enumerate(all_runs):
        accuracies = run['episode_accuracy']
        converged = next((ep for ep, acc in enumerate(accuracies) if acc >= 0.990), len(accuracies))
        episodes_to_target.append(converged)
        ax.scatter(i+1, converged, s=100, alpha=0.6)
    
    ax.axhline(np.mean(episodes_to_target), color='red', linestyle='--', linewidth=2, 
               label=f'Mean: {np.mean(episodes_to_target):.1f}')
    ax.set_xlabel('Run Number')
    ax.set_ylabel('Episodes to Target (0.990 accuracy)')
    ax.set_title('Convergence Speed Across Runs')
    ax.set_xticks(range(1, 6))
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Reward improvement trajectory
    ax = axes[1]
    min_length = min(len(run['episode_rewards']) for run in all_runs)
    
    for i, run in enumerate(all_runs):
        rewards = run['episode_rewards'][:min_length]
        smoothed = moving_average(rewards, 20)
        episodes = np.arange(len(smoothed))
        ax.plot(episodes, smoothed, alpha=0.6, linewidth=1.5, label=f'Run {i+1}')
    
    ax.set_xlabel('Episode')
    ax.set_ylabel('Reward (20-episode moving avg)')
    ax.set_title('Reward Learning Trajectory')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    save_path = Path('results/figures/publication_convergence.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()

def plot_privacy_utility_tradeoff():
    """Plot privacy-utility Pareto frontier"""
    print("\n📊 Generating privacy-utility tradeoff plot...")

    comparison_path = Path('results/tables/method_comparison_table.csv')
    if not comparison_path.exists():
        raise FileNotFoundError(f"Required file not found: {comparison_path}")

    comparison_df = pd.read_csv(comparison_path)
    dp_df = comparison_df[comparison_df['Method'] != 'NoDP'].copy()
    dp_df = dp_df.sort_values('TotalEps_mean')

    fig, ax = plt.subplots(figsize=(10, 7))

    static_df = dp_df[dp_df['Method'].str.startswith('Static_eps_')].copy()
    ours_df = dp_df[dp_df['Method'] == 'DQN_Adaptive (Ours)'].copy()

    ax.plot(
        static_df['TotalEps_mean'],
        static_df['MacroF1_mean'],
        '-^',
        color='firebrick',
        linewidth=2,
        markersize=8,
        label='Static DP baseline'
    )

    if not ours_df.empty:
        row = ours_df.iloc[0]
        ax.errorbar(
            row['TotalEps_mean'],
            row['MacroF1_mean'],
            yerr=row.get('MacroF1_std', 0.0),
            fmt='o',
            color='navy',
            markersize=10,
            capsize=6,
            linewidth=2,
            label='DQN Adaptive (mean ± std)'
        )
        ax.annotate(
            'Ours',
            (row['TotalEps_mean'], row['MacroF1_mean']),
            xytext=(8, 6),
            textcoords='offset points',
            fontsize=9,
            color='navy'
        )

    no_dp_df = comparison_df[comparison_df['Method'] == 'NoDP']
    if not no_dp_df.empty:
        no_dp_macro = no_dp_df.iloc[0]['MacroF1_mean']
        ax.axhline(no_dp_macro, color='darkgreen', linestyle='--', linewidth=1.5, label='NoDP Macro-F1')

    ax.set_xlabel('Total Privacy Budget (ε)', fontsize=12)
    ax.set_ylabel('Macro F1', fontsize=12)
    ax.set_title('Privacy-Utility Tradeoff (Real Baseline Runs)', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    save_path = Path('results/figures/publication_privacy_utility.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()

def plot_epsilon_sensitivity_curve():
    """Plot epsilon sensitivity curve from measured baseline sweeps."""
    print("\n📊 Generating epsilon sensitivity curve...")

    sensitivity_path = Path('results/tables/epsilon_sensitivity.csv')
    if not sensitivity_path.exists():
        raise FileNotFoundError(f"Required file not found: {sensitivity_path}")

    sensitivity_df = pd.read_csv(sensitivity_path).sort_values('epsilon')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    ax = axes[0]
    ax.errorbar(
        sensitivity_df['epsilon'],
        sensitivity_df['mean_macro_f1'],
        yerr=sensitivity_df['std_macro_f1'],
        fmt='o-',
        capsize=5,
        linewidth=2,
        color='teal'
    )
    ax.axvline(2.0, linestyle='--', color='gray', linewidth=1.5, label='Utility threshold ε≈2.0')
    ax.set_xlabel('Static epsilon (ε)')
    ax.set_ylabel('Macro F1')
    ax.set_title('Macro F1 vs Privacy Budget')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right')

    ax = axes[1]
    ax.errorbar(
        sensitivity_df['epsilon'],
        sensitivity_df['mean_accuracy'],
        yerr=sensitivity_df['std_accuracy'],
        fmt='s-',
        capsize=5,
        linewidth=2,
        color='darkorange'
    )
    ax.axvline(2.0, linestyle='--', color='gray', linewidth=1.5)
    ax.set_xlabel('Static epsilon (ε)')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy vs Privacy Budget')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    save_path = Path('results/figures/publication_epsilon_sensitivity.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()

def plot_scalability_comparison():
    """Plot 10-client vs 20-client scalability comparison using measured artifacts."""
    print("\n📊 Generating scalability comparison plot...")

    fixed_path = Path('results/tables/fixed_multirun_results.csv')
    scale_path = Path('results/tables/scalability_20clients.json')
    if not fixed_path.exists():
        raise FileNotFoundError(f"Required file not found: {fixed_path}")
    if not scale_path.exists():
        raise FileNotFoundError(f"Required file not found: {scale_path}")

    fixed_df = pd.read_csv(fixed_path)
    with open(scale_path, 'r') as f:
        scale_data = json.load(f)

    n10_metrics = {
        'accuracy': float(fixed_df['accuracy'].mean()),
        'macro_f1': float(fixed_df['macro_f1'].mean()),
        'privacy_used': float(fixed_df['privacy_used'].mean()),
        'rdp_epsilon': float(fixed_df['rdp_epsilon'].mean()),
    }

    n20_metrics = {
        'accuracy': float(scale_data['accuracy']),
        'macro_f1': float(scale_data['macro_f1']),
        'privacy_used': float(scale_data['privacy_used']),
        'rdp_epsilon': float(scale_data['rdp_epsilon']),
    }

    metric_labels = ['Accuracy', 'Macro F1', 'Naive ε', 'RDP ε']
    n10_values = [n10_metrics['accuracy'], n10_metrics['macro_f1'], n10_metrics['privacy_used'], n10_metrics['rdp_epsilon']]
    n20_values = [n20_metrics['accuracy'], n20_metrics['macro_f1'], n20_metrics['privacy_used'], n20_metrics['rdp_epsilon']]

    x = np.arange(len(metric_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(x - width / 2, n10_values, width, label='10 clients (5-seed mean)', color='steelblue')
    ax.bar(x + width / 2, n20_values, width, label='20 clients (seed 42)', color='slategray')

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_title('Scalability: 10 vs 20 Clients')
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='best')

    for idx, val in enumerate(n10_values):
        ax.text(idx - width / 2, val, f"{val:.3f}", ha='center', va='bottom', fontsize=8)
    for idx, val in enumerate(n20_values):
        ax.text(idx + width / 2, val, f"{val:.3f}", ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    save_path = Path('results/figures/publication_scalability_10_vs_20.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()

def plot_epsilon_selection_heatmap():
    """Plot epsilon selection patterns across episodes"""
    print("\n📊 Generating epsilon selection heatmap...")
    
    # Load representative run
    history = load_run_history(1)
    
    # Map epsilon values to action indices
    epsilon_values = history.get('epsilon_values', [])
    actions = []
    
    # Approximate action mapping (0.1, 0.5, 1.0, 2.0, 5.0)
    for eps in epsilon_values[:200]:  # First 200 episodes
        if eps < 0.3:
            actions.append(0)  # 0.1
        elif eps < 0.75:
            actions.append(1)  # 0.5
        elif eps < 1.5:
            actions.append(2)  # 1.0
        elif eps < 3.5:
            actions.append(3)  # 2.0
        else:
            actions.append(4)  # 5.0
    
    # Create heatmap data (10 bins x 5 actions)
    bins = 10
    bin_size = len(actions) // bins
    heatmap_data = np.zeros((bins, 5))
    
    for i in range(bins):
        start = i * bin_size
        end = (i + 1) * bin_size
        bin_actions = actions[start:end]
        
        for action in bin_actions:
            heatmap_data[i, action] += 1
        
        # Normalize to percentage
        heatmap_data[i] = (heatmap_data[i] / len(bin_actions)) * 100
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sns.heatmap(heatmap_data, annot=True, fmt='.1f', cmap='YlGnBu', 
                cbar_kws={'label': 'Selection Frequency (%)'}, ax=ax,
                xticklabels=['ε=0.1', 'ε=0.5', 'ε=1.0', 'ε=2.0', 'ε=5.0'],
                yticklabels=[f'{i*20}-{(i+1)*20}' for i in range(bins)])
    
    ax.set_xlabel('Privacy Budget (ε)', fontsize=12)
    ax.set_ylabel('Episode Range', fontsize=12)
    ax.set_title('RL Agent Epsilon Selection Pattern Over Training', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    save_path = Path('results/figures/publication_epsilon_heatmap.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()

def plot_performance_summary_table():
    """Create a summary statistics table visualization"""
    print("\n📊 Generating performance summary table...")
    
    with open('results/statistical_analysis.json', 'r') as f:
        stats_data = json.load(f)
    
    desc_stats = stats_data['descriptive_statistics']
    
    # Key metrics for table
    metrics = {
        'Final Reward': desc_stats['final_reward'],
        'Avg Reward': desc_stats['avg_reward'],
        'Final Accuracy': desc_stats['final_accuracy'],
        'Avg Privacy (ε)': desc_stats['avg_privacy'],
        'Avg Episode Length': desc_stats['avg_length'],
        'Convergence Episode': desc_stats['convergence_episode']
    }
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')
    
    # Create table data
    table_data = []
    table_data.append(['Metric', 'Mean', 'Std', '95% CI', 'CV (%)'])
    
    for name, metric in metrics.items():
        row = [
            name,
            f"{metric['mean']:.4f}",
            f"{metric['std']:.4f}",
            f"[{metric['ci_95_lower']:.4f}, {metric['ci_95_upper']:.4f}]",
            f"{metric['cv']:.2f}"
        ]
        table_data.append(row)
    
    table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.25, 0.15, 0.15, 0.30, 0.15])
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(5):
        table[(0, i)].set_facecolor('#4472C4')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(table_data)):
        for j in range(5):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E7E6E6')
    
    plt.title('Statistical Summary: RL Agent Performance (N=5 runs)', 
              fontsize=14, fontweight='bold', pad=20)
    
    save_path = Path('results/figures/publication_summary_table.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.with_suffix('.pdf'), bbox_inches='tight')
    print(f"✅ Saved: {save_path}")
    plt.close()

def write_phase6_figure_report():
    """Generate a concise markdown report of Phase 6 figure artifacts."""
    print("\n📊 Writing Phase 6 figure report...")

    fixed_df = pd.read_csv('results/tables/fixed_multirun_results.csv')
    method_df = pd.read_csv('results/tables/method_comparison_table.csv')
    sensitivity_df = pd.read_csv('results/tables/epsilon_sensitivity.csv').sort_values('epsilon')
    with open('results/tables/scalability_20clients.json', 'r') as f:
        scalability = json.load(f)

    dqn_row = method_df[method_df['Method'] == 'DQN_Adaptive (Ours)'].iloc[0]
    static968 = method_df[method_df['Method'] == 'Static_eps_9.68'].iloc[0]

    sensitivity_rows = ["| epsilon | mean_macro_f1 |", "|---:|---:|"]
    for _, row in sensitivity_df[['epsilon', 'mean_macro_f1']].iterrows():
        sensitivity_rows.append(f"| {row['epsilon']:.1f} | {row['mean_macro_f1']:.4f} |")
    sensitivity_table = "\n".join(sensitivity_rows)

    report_path = Path('results/tables/phase6_figure_report.md')
    report = f"""# Phase 6 Figure Report

Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## Generated publication figures
- `results/figures/publication_multirun_training.png/.pdf`
- `results/figures/publication_convergence.png/.pdf`
- `results/figures/publication_privacy_utility.png/.pdf`
- `results/figures/publication_epsilon_heatmap.png/.pdf`
- `results/figures/publication_summary_table.png/.pdf`
- `results/figures/publication_epsilon_sensitivity.png/.pdf`
- `results/figures/publication_scalability_10_vs_20.png/.pdf`

## Key values used
- DQN adaptive macro-F1 (5-seed mean): {dqn_row['MacroF1_mean']:.4f} at ε={dqn_row['TotalEps_mean']:.3f}
- Static ε=9.68 macro-F1 (5-seed mean): {static968['MacroF1_mean']:.4f}
- Mean corrected RDP epsilon (5-seed Edge-IIoTset runs): {fixed_df['rdp_epsilon'].mean():.4f}
- 20-client scalability RDP epsilon: {scalability['rdp_epsilon']:.4f}

## Epsilon sensitivity summary (mean macro-F1)
{sensitivity_table}
"""

    report_path.write_text(report, encoding='utf-8')
    print(f"✅ Saved: {report_path}")

def main():
    print("=" * 80)
    print("GENERATING PUBLICATION-QUALITY PLOTS")
    print("=" * 80)
    
    # Create output directory
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    
    # Generate all plots
    plot_multi_run_training_curves()
    plot_convergence_analysis()
    plot_privacy_utility_tradeoff()
    plot_epsilon_selection_heatmap()
    plot_performance_summary_table()
    plot_epsilon_sensitivity_curve()
    plot_scalability_comparison()
    write_phase6_figure_report()
    
    print("\n" + "=" * 80)
    print("✅ ALL PLOTS GENERATED SUCCESSFULLY!")
    print("=" * 80)
    print("\nGenerated files:")
    print("  - publication_multirun_training.png/pdf")
    print("  - publication_convergence.png/pdf")
    print("  - publication_privacy_utility.png/pdf")
    print("  - publication_epsilon_heatmap.png/pdf")
    print("  - publication_summary_table.png/pdf")
    print("  - publication_epsilon_sensitivity.png/pdf")
    print("  - publication_scalability_10_vs_20.png/pdf")
    print("  - phase6_figure_report.md")
    print("\nAll files saved in: results/figures/")

if __name__ == '__main__':
    main()
