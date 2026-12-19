"""
Complete 3 additional training runs with optimal Config A (lr=0.003)
to reach 5 total runs for statistical validation
"""
import os
import sys
import json
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from reinforcement.train_rl import train_rl_agent

def main():
    print("=" * 80)
    print("FINAL 3 TRAINING RUNS - OPTIMAL CONFIGURATION")
    print("=" * 80)
    print("\nConfiguration:")
    print("  • Learning rate: 0.003 (OPTIMAL)")
    print("  • Scheduler: patience=15, factor=0.8")
    print("  • Target: 5 total runs for IEEE publication\n")
    
    # Seeds for runs 3-5 (replacing failed lr=0.002 runs)
    seeds = [123, 456, 789]
    run_ids = [3, 4, 5]
    
    successful = 0
    results = []
    
    for seed, run_id in zip(seeds, run_ids):
        print("=" * 80)
        print(f"Starting Run {run_id}/5 with seed {seed}")
        print("=" * 80)
        
        # Set seeds
        np.random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        
        try:
            save_dir = f'results/models/rl_agent_run{run_id}'
            agent, history = train_rl_agent(
                num_episodes=200,
                config_path='config/config.yaml',
                save_dir=save_dir,
                verbose=True
            )
            
            # Quick metrics
            final_reward = np.mean(history['episode_rewards'][-20:])
            final_acc = np.mean(history['episode_accuracy'][-20:])
            final_privacy = np.mean(history['episode_privacy_used'][-20:])
            
            print(f"\n✅ Run {run_id} COMPLETED:")
            print(f"   Reward: {final_reward:.2f}")
            print(f"   Accuracy: {final_acc:.4f}")
            print(f"   Privacy: {final_privacy:.2f}\n")
            
            results.append({
                'run_id': run_id,
                'seed': seed,
                'final_reward': final_reward,
                'final_accuracy': final_acc,
                'final_privacy': final_privacy
            })
            successful += 1
            
        except Exception as e:
            print(f"\n❌ Run {run_id} FAILED: {e}\n")
    
    # Summary
    print("=" * 80)
    print(f"FINAL RESULTS: {successful}/3 runs completed")
    print("=" * 80)
    
    if successful > 0:
        print(f"\n📊 Quick Statistics (Runs 3-5):")
        rewards = [r['final_reward'] for r in results]
        accs = [r['final_accuracy'] for r in results]
        privacy = [r['final_privacy'] for r in results]
        
        print(f"  Reward:   {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
        print(f"  Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.5f}")
        print(f"  Privacy:  {np.mean(privacy):.2f} ± {np.std(privacy):.2f}")
        
        print(f"\n✅ Total runs available: {successful + 2}/5")
        print("   Next: Run statistical analysis with all 5 runs")

if __name__ == '__main__':
    main()
