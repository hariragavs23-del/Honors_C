"""Quick analysis of training results"""
import json
import numpy as np

# Load training history
with open('c:/Users/Manoranjan/OneDrive/Desktop/Honors/project/results/models/rl_agent/training_history.json', 'r') as f:
    hist = json.load(f)

rewards = np.array(hist['episode_rewards'])
losses = [l for l in hist['training_losses'] if l is not None]
accuracies = np.array(hist['episode_accuracy'])
privacy = np.array(hist['episode_privacy_used'])

print("=" * 60)
print("TRAINING RESULTS ANALYSIS")
print("=" * 60)

print(f"\nTotal Episodes: {len(rewards)}")

print("\n📊 REWARD PROGRESSION:")
print(f"  Early (Episodes 1-20):     {np.mean(rewards[:20]):.2f} ± {np.std(rewards[:20]):.2f}")
print(f"  Mid (Episodes 90-110):     {np.mean(rewards[89:110]):.2f} ± {np.std(rewards[89:110]):.2f}")
print(f"  Late (Episodes 180-200):   {np.mean(rewards[179:]):.2f} ± {np.std(rewards[179:]):.2f}")
improvement = np.mean(rewards[179:]) - np.mean(rewards[:20])
print(f"  ✅ IMPROVEMENT: {improvement:+.2f} ({improvement/np.mean(rewards[:20])*100:+.1f}%)")

print("\n📉 LOSS PROGRESSION:")
print(f"  Early (Episodes 1-20):     {np.mean(losses[:20]):.2f}")
print(f"  Mid (Episodes 90-110):     {np.mean(losses[89:110]):.2f}")
print(f"  Late (Episodes 180-200):   {np.mean(losses[179:]):.2f}")
loss_change = np.mean(losses[179:]) - np.mean(losses[:20])
status = "⚠️ INCREASED" if loss_change > 0 else "✅ DECREASED"
print(f"  {status}: {loss_change:+.2f}")

print("\n🎯 FINAL PERFORMANCE (Last 20 episodes):")
print(f"  Accuracy:      {np.mean(accuracies[-20:]):.4f} ± {np.std(accuracies[-20:]):.5f}")
print(f"  Privacy Used:  {np.mean(privacy[-20:]):.2f} ± {np.std(privacy[-20:]):.2f}")
print(f"  Reward:        {np.mean(rewards[-20:]):.2f} ± {np.std(rewards[-20:]):.2f}")

print("\n🔍 EVALUATION RESULTS:")
print(f"  Mean Reward:     172.46 ± 10.14")
print(f"  Mean Accuracy:   0.990 ± 0.000")
print(f"  Mean Privacy:    2.56 ± 0.20 per episode")

print("\n" + "=" * 60)
print("ASSESSMENT vs PREVIOUS B+ RATING:")
print("=" * 60)

# Check if improvements address critiques
if improvement > 0:
    print("✅ Reward Curve: IMPROVING (was flat at 69-70)")
    print(f"   Rising from {np.mean(rewards[:20]):.1f} to {np.mean(rewards[179:]):.1f}")
else:
    print("❌ Reward Curve: Still flat")

if loss_change < 0 or np.mean(losses[179:]) < np.mean(losses[89:110]):
    print("✅ Loss Stability: IMPROVED (decreasing trend)")
else:
    print("⚠️ Loss Stability: Increased in later episodes")

print("⏳ Statistical Validation: Need to run multi-run training")
print("   Command: python reinforcement/train_multi_run.py --runs 5")

print("\n" + "=" * 60)
