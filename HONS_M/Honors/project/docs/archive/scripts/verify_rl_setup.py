#!/usr/bin/env python3
"""
Verification Script for RL Module
==================================

This script verifies that all RL components are properly installed and functional.
Run this before training to catch any issues early.

Usage:
    python verify_rl_setup.py
"""

import sys
import os

def print_header(text):
    """Print formatted section header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70)

def print_status(check_name, passed, message=""):
    """Print check result with color coding"""
    status = "✓ PASS" if passed else "✗ FAIL"
    print(f"{status:10} | {check_name:40} | {message}")
    return passed

def check_python_version():
    """Verify Python version >= 3.8"""
    print_header("1. Python Version Check")
    version = sys.version_info
    passed = version.major == 3 and version.minor >= 8
    print_status(
        "Python 3.8+",
        passed,
        f"Current: {version.major}.{version.minor}.{version.micro}"
    )
    return passed

def check_dependencies():
    """Verify all required packages are installed"""
    print_header("2. Dependencies Check")
    
    all_passed = True
    required = {
        'numpy': '1.24.0',
        'pandas': '2.0.0',
        'scikit-learn': '1.3.0',
        'gymnasium': '0.29.1',
        'torch': '2.0.1',
        'tensorboard': '2.14.0'
    }
    
    for package, min_version in required.items():
        try:
            if package == 'scikit-learn':
                import sklearn
                version = sklearn.__version__
            else:
                module = __import__(package)
                version = module.__version__
            
            passed = print_status(package, True, f"v{version}")
            all_passed &= passed
        except ImportError:
            passed = print_status(package, False, "NOT INSTALLED")
            all_passed = False
    
    return all_passed

def check_rl_module_structure():
    """Verify RL module files exist"""
    print_header("3. RL Module Structure Check")
    
    all_passed = True
    required_files = [
        'reinforcement/__init__.py',
        'reinforcement/environment.py',
        'reinforcement/agent.py',
        'reinforcement/train_rl.py',
        'reinforcement/README.md'
    ]
    
    for filepath in required_files:
        exists = os.path.exists(filepath)
        passed = print_status(
            filepath,
            exists,
            f"{'Found' if exists else 'MISSING'}"
        )
        all_passed &= passed
    
    return all_passed

def check_rl_environment():
    """Test RL environment initialization and basic functionality"""
    print_header("4. RL Environment Test")
    
    try:
        from reinforcement.environment import FederatedLearningEnvironment
        
        # Initialize environment
        env = FederatedLearningEnvironment()
        passed = print_status("Environment initialization", True, "Success")
        
        # Test reset
        state, info = env.reset()
        passed &= print_status(
            "Environment reset",
            len(state) == 5,
            f"State shape: {state.shape}"
        )
        
        # Test step
        action = 2  # epsilon = 1.0
        next_state, reward, terminated, truncated, info = env.step(action)
        passed &= print_status(
            "Environment step",
            isinstance(reward, float),
            f"Reward: {reward:.4f}"
        )
        
        # Test action space
        passed &= print_status(
            "Action space",
            env.action_space.n == 5,
            f"Actions: {env.epsilon_values}"
        )
        
        # Test observation space
        passed &= print_status(
            "Observation space",
            env.observation_space.shape[0] == 5,
            f"State dim: {env.observation_space.shape[0]}"
        )
        
        return passed
        
    except Exception as e:
        print_status("Environment test", False, f"Error: {str(e)}")
        return False

def check_dqn_agent():
    """Test DQN agent initialization and functionality"""
    print_header("5. DQN Agent Test")
    
    try:
        from reinforcement.agent import DQNAgent
        import numpy as np
        
        # Initialize agent
        agent = DQNAgent(state_size=5, action_size=5)
        passed = print_status("Agent initialization", True, "Success")
        
        # Test action selection
        state = np.random.rand(5).astype(np.float32)
        action = agent.select_action(state, explore=True)
        passed &= print_status(
            "Action selection (explore)",
            0 <= action < 5,
            f"Action: {action}"
        )
        
        action = agent.select_action(state, explore=False)
        passed &= print_status(
            "Action selection (exploit)",
            0 <= action < 5,
            f"Action: {action}"
        )
        
        # Test transition storage
        next_state = np.random.rand(5).astype(np.float32)
        agent.store_transition(state, action, 1.0, next_state, False)
        passed &= print_status(
            "Transition storage",
            len(agent.replay_buffer) == 1,
            f"Buffer size: {len(agent.replay_buffer)}"
        )
        
        # Test training (need enough samples)
        for _ in range(agent.batch_size):
            agent.store_transition(state, action, 1.0, next_state, False)
        
        loss = agent.train()
        passed &= print_status(
            "Agent training",
            loss is None or loss >= 0,
            f"Loss: {loss if loss else 'N/A'}"
        )
        
        # Test epsilon decay
        initial_epsilon = agent.epsilon
        agent.decay_epsilon()
        passed &= print_status(
            "Epsilon decay",
            agent.epsilon < initial_epsilon,
            f"{initial_epsilon:.4f} → {agent.epsilon:.4f}"
        )
        
        return passed
        
    except Exception as e:
        print_status("Agent test", False, f"Error: {str(e)}")
        return False

def check_training_pipeline():
    """Test training pipeline functions"""
    print_header("6. Training Pipeline Test")
    
    try:
        from reinforcement import train_rl
        
        # Check function existence
        passed = print_status(
            "train_rl_agent function",
            hasattr(train_rl, 'train_rl_agent'),
            "Imported"
        )
        
        passed &= print_status(
            "evaluate_rl_policy function",
            hasattr(train_rl, 'evaluate_rl_policy'),
            "Imported"
        )
        
        passed &= print_status(
            "plot_training_curves function",
            hasattr(train_rl, 'plot_training_curves'),
            "Imported"
        )
        
        return passed
        
    except Exception as e:
        print_status("Training pipeline test", False, f"Error: {str(e)}")
        return False

def check_integration():
    """Test FL integration experiment"""
    print_header("7. FL Integration Test")
    
    try:
        from experiments.run_federated_rl import (
            run_federated_with_rl,
            compare_static_vs_rl
        )
        
        passed = print_status(
            "run_federated_with_rl",
            callable(run_federated_with_rl),
            "Function available"
        )
        
        passed &= print_status(
            "compare_static_vs_rl",
            callable(compare_static_vs_rl),
            "Function available"
        )
        
        return passed
        
    except Exception as e:
        print_status("Integration test", False, f"Error: {str(e)}")
        return False

def check_config():
    """Verify RL configuration in config.yaml"""
    print_header("8. Configuration Check")
    
    try:
        import yaml
        
        with open('config/config.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        passed = print_status(
            "config.yaml exists",
            config is not None,
            "Loaded"
        )
        
        has_rl = 'reinforcement_learning' in config
        passed &= print_status(
            "RL section exists",
            has_rl,
            "Found" if has_rl else "MISSING"
        )
        
        if has_rl:
            rl_config = config['reinforcement_learning']
            
            required_keys = [
                'enabled', 'num_episodes', 'learning_rate',
                'epsilon_values', 'hidden_layers'
            ]
            
            for key in required_keys:
                exists = key in rl_config
                passed &= print_status(
                    f"  {key}",
                    exists,
                    f"{rl_config.get(key, 'MISSING')}"
                )
        
        return passed
        
    except Exception as e:
        print_status("Config check", False, f"Error: {str(e)}")
        return False

def check_directories():
    """Verify required directories exist or can be created"""
    print_header("9. Directory Structure Check")
    
    all_passed = True
    required_dirs = [
        'results/models/rl_agent',
        'results/tables',
        'logs/rl_training'
    ]
    
    for dirpath in required_dirs:
        try:
            os.makedirs(dirpath, exist_ok=True)
            passed = print_status(dirpath, True, "Ready")
            all_passed &= passed
        except Exception as e:
            passed = print_status(dirpath, False, f"Error: {str(e)}")
            all_passed = False
    
    return all_passed

def check_pytorch_device():
    """Check PyTorch device availability"""
    print_header("10. PyTorch Device Check")
    
    try:
        import torch
        
        # Check CUDA
        cuda_available = torch.cuda.is_available()
        print_status(
            "CUDA available",
            cuda_available,
            f"{'GPU' if cuda_available else 'CPU only'}"
        )
        
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            print_status("GPU device", True, device_name)
        
        # Test tensor creation
        device = torch.device('cuda' if cuda_available else 'cpu')
        x = torch.randn(1, 5).to(device)
        passed = print_status(
            "Tensor creation",
            x.shape == (1, 5),
            f"Device: {device}"
        )
        
        return passed
        
    except Exception as e:
        print_status("PyTorch device check", False, f"Error: {str(e)}")
        return False

def run_quick_integration_test():
    """Run a quick end-to-end test with 1 episode"""
    print_header("11. Quick Integration Test (1 Episode)")
    
    try:
        from reinforcement.environment import FederatedLearningEnvironment
        from reinforcement.agent import DQNAgent
        import numpy as np
        
        print("Running 1 training episode with 10 rounds...")
        
        env = FederatedLearningEnvironment(max_rounds=10)
        agent = DQNAgent(state_size=5, action_size=5)
        
        state, info = env.reset()
        episode_reward = 0
        step_count = 0
        
        for step in range(10):
            action = agent.select_action(state, explore=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            
            agent.store_transition(state, action, reward, next_state, terminated)
            
            if len(agent.replay_buffer) >= agent.batch_size:
                loss = agent.train()
            
            episode_reward += reward
            state = next_state
            step_count += 1
            
            if terminated or truncated:
                break
        
        passed = print_status(
            "Episode completion",
            step_count > 0,
            f"{step_count} steps, reward={episode_reward:.2f}"
        )
        
        passed &= print_status(
            "Final accuracy",
            info['accuracy'] > 0,
            f"{info['accuracy']:.4f}"
        )
        
        passed &= print_status(
            "Privacy tracking",
            info['privacy_used'] > 0,
            f"{info['privacy_used']:.2f}"
        )
        
        return passed
        
    except Exception as e:
        print_status("Integration test", False, f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all verification checks"""
    print("\n" + "#"*70)
    print("#" + " "*20 + "RL MODULE VERIFICATION" + " "*27 + "#")
    print("#"*70)
    
    results = {}
    
    # Run all checks
    results['Python Version'] = check_python_version()
    results['Dependencies'] = check_dependencies()
    results['Module Structure'] = check_rl_module_structure()
    results['RL Environment'] = check_rl_environment()
    results['DQN Agent'] = check_dqn_agent()
    results['Training Pipeline'] = check_training_pipeline()
    results['FL Integration'] = check_integration()
    results['Configuration'] = check_config()
    results['Directories'] = check_directories()
    results['PyTorch Device'] = check_pytorch_device()
    results['Quick Integration'] = run_quick_integration_test()
    
    # Summary
    print_header("SUMMARY")
    
    passed_count = sum(1 for v in results.values() if v)
    total_count = len(results)
    
    for check_name, passed in results.items():
        status = "✓" if passed else "✗"
        print(f"  {status} {check_name}")
    
    print("\n" + "="*70)
    print(f"  Results: {passed_count}/{total_count} checks passed")
    print("="*70)
    
    if passed_count == total_count:
        print("\n✓ ALL CHECKS PASSED! Ready to train RL agent.")
        print("\nNext steps:")
        print("  1. python reinforcement/train_rl.py")
        print("  2. python experiments/run_federated_rl.py")
        return 0
    else:
        print("\n✗ SOME CHECKS FAILED! Please fix issues before training.")
        print("\nCommon fixes:")
        print("  - Install missing packages: pip install -r requirements.txt")
        print("  - Check file paths and module imports")
        print("  - Verify config/config.yaml has RL section")
        return 1

if __name__ == '__main__':
    sys.exit(main())
