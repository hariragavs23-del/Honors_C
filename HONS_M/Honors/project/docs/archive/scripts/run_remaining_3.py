"""
Run 3 additional training runs (runs 3-5) for multi-run analysis
"""
import os
import sys
import json
import shutil
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from reinforcement.train_rl import train_rl_agent

def run_training_with_seed(seed, run_id, episodes=200):
    """Run training with specific seed"""
    print("=" * 70)
    print(f"Starting Run {run_id} with seed {seed}")
    print("=" * 70)
    
    # Set random seeds
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    try:
        # Train agent
        save_dir = f'results/models/rl_agent_run{run_id}'
        agent, history = train_rl_agent(
            num_episodes=episodes,
            config_path='config/config.yaml',
            save_dir=save_dir,
            verbose=True
        )
        
        print(f"\n✅ Run {run_id} completed successfully")
        return history
        
    except Exception as e:
        print(f"\n❌ Run {run_id} failed: {e}")
        return None


def main():
    # Seeds for runs 3-5
    seeds = [123, 456, 789]
    run_ids = [3, 4, 5]
    episodes = 200
    
    all_histories = []
    successful_runs = 0
    
    for seed, run_id in zip(seeds, run_ids):
        history = run_training_with_seed(seed, run_id, episodes)
        if history:
            all_histories.append(history)
            successful_runs += 1
        print()
    
    print("=" * 70)
    print(f"COMPLETED: {successful_runs}/{len(seeds)} runs successful")
    print("=" * 70)
    
    if successful_runs > 0:
        # Quick analysis
        final_rewards = [np.mean(h['episode_rewards'][-20:]) for h in all_histories]
        final_accs = [np.mean(h['episode_accuracy'][-20:]) for h in all_histories]
        
        print(f"\n📊 Quick Results (Runs 3-{2+successful_runs}):")
        print(f"  Final Reward:  {np.mean(final_rewards):.2f} ± {np.std(final_rewards):.2f}")
        print(f"  Final Accuracy: {np.mean(final_accs):.4f} ± {np.std(final_accs):.5f}")
        
        print(f"\n✅ Now you have {successful_runs + 2} total runs (including runs 1-2)")
        print("   Run analyze_all_runs.py to see full multi-run analysis")


if __name__ == '__main__':
    main()
