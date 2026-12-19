"""
Setup verification script - checks if all components are properly installed.
"""

import sys
from pathlib import Path

def check_dependencies():
    """Check if all required packages are installed."""
    print("="*60)
    print("Checking Dependencies...")
    print("="*60)
    
    required_packages = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'sklearn': 'scikit-learn',
        'yaml': 'pyyaml',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn'
    }
    
    optional_packages = {
        'tensorflow': 'tensorflow',
        'flwr': 'flwr (Flower)',
        'tenseal': 'tenseal'
    }
    
    missing = []
    optional_missing = []
    
    # Check required
    for module, name in required_packages.items():
        try:
            __import__(module)
            print(f"✓ {name}")
        except ImportError:
            print(f"✗ {name} - REQUIRED")
            missing.append(name)
    
    # Check optional
    print("\nOptional packages:")
    for module, name in optional_packages.items():
        try:
            __import__(module)
            print(f"✓ {name}")
        except ImportError:
            print(f"⚠ {name} - Optional (some features may not work)")
            optional_missing.append(name)
    
    if missing:
        print(f"\n✗ Missing required packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    if optional_missing:
        print(f"\n⚠ Optional packages missing: {', '.join(optional_missing)}")
        print("Some advanced features may not work (FL, autoencoder)")
    
    print("\n✓ All required dependencies installed!")
    return True


def check_project_structure():
    """Verify project directory structure."""
    print("\n" + "="*60)
    print("Checking Project Structure...")
    print("="*60)
    
    required_dirs = [
        'data/raw',
        'data/processed',
        'models',
        'federated',
        'privacy',
        'experiments',
        'utils',
        'config',
        'results/models',
        'results/figures',
        'results/tables',
        'logs'
    ]
    
    required_files = [
        'data/load_dataset.py',
        'data/preprocess.py',
        'models/local_model.py',
        'models/autoencoder.py',
        'models/threat_detector.py',
        'federated/client.py',
        'federated/server.py',
        'federated/aggregation.py',
        'privacy/differential_privacy.py',
        'privacy/secure_aggregation.py',
        'experiments/run_baseline.py',
        'experiments/run_federated.py',
        'experiments/evaluate.py',
        'utils/metrics.py',
        'utils/visualization.py',
        'config/config.yaml',
        'config/experiment_config.py',
        'main.py',
        'requirements.txt',
        'README.md'
    ]
    
    all_ok = True
    
    # Check directories
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"✓ {dir_path}/")
        else:
            print(f"✗ {dir_path}/ - MISSING")
            all_ok = False
    
    print("\nChecking files...")
    for file_path in required_files:
        path = Path(file_path)
        if path.exists():
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} - MISSING")
            all_ok = False
    
    if all_ok:
        print("\n✓ Project structure is complete!")
    else:
        print("\n✗ Some files or directories are missing!")
    
    return all_ok


def test_imports():
    """Test importing project modules."""
    print("\n" + "="*60)
    print("Testing Module Imports...")
    print("="*60)
    
    modules = [
        'data.load_dataset',
        'data.preprocess',
        'models.local_model',
        'config.experiment_config',
        'utils.metrics',
        'utils.visualization',
        'privacy.differential_privacy',
        'federated.aggregation'
    ]
    
    all_ok = True
    for module in modules:
        try:
            __import__(module)
            print(f"✓ {module}")
        except Exception as e:
            print(f"✗ {module} - Error: {e}")
            all_ok = False
    
    if all_ok:
        print("\n✓ All modules can be imported!")
    else:
        print("\n✗ Some modules have import errors!")
    
    return all_ok


def main():
    """Run all verification checks."""
    print("\n")
    print("#"*60)
    print("# IIoT Federated Learning - Setup Verification")
    print("#"*60)
    print()
    
    results = {
        'dependencies': check_dependencies(),
        'structure': check_project_structure(),
        'imports': test_imports()
    }
    
    print("\n" + "="*60)
    print("VERIFICATION SUMMARY")
    print("="*60)
    
    for check, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{check.upper():20s}: {status}")
    
    if all(results.values()):
        print("\n" + "🎉 "*15)
        print("✓ Setup verification complete!")
        print("✓ System is ready to run!")
        print("\nNext steps:")
        print("  1. Run: python main.py --mode full")
        print("  2. Or see QUICKSTART.md for detailed instructions")
        print("🎉 "*15)
        return 0
    else:
        print("\n⚠ Some checks failed. Please fix the issues above.")
        print("\nTroubleshooting:")
        print("  - Install dependencies: pip install -r requirements.txt")
        print("  - Check file locations match project structure")
        print("  - Ensure you're in the project root directory")
        return 1


if __name__ == "__main__":
    sys.exit(main())
