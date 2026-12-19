# Quick Start Guide

## Installation (5 minutes)

```powershell
# 1. Navigate to project
cd project

# 2. Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

## Running the System (30 minutes)

### Option 1: Full Pipeline (Recommended)
```powershell
python main.py --mode full
```

This will:
1. ✅ Generate and preprocess synthetic IIoT data (10 clients)
2. ✅ Run centralized and local-only baselines
3. ✅ Run federated learning (50 rounds)
4. ✅ Run federated learning with differential privacy
5. ✅ Generate comprehensive evaluation and plots

### Option 2: Step-by-Step

**Step 1: Prepare Data**
```powershell
python main.py --mode data
```

**Step 2: Run Baselines**
```powershell
python main.py --mode baseline
```

**Step 3: Run Federated Learning**
```powershell
python main.py --mode federated
```

**Step 4: Evaluate Results**
```powershell
python main.py --mode evaluate
```

## Viewing Results

After execution, check:
- **`results/tables/summary_comparison.csv`** - All metrics
- **`results/figures/`** - IEEE-quality plots
- **`results/evaluation_report.txt`** - Full report

## Quick Test Individual Components

```powershell
# Test data loading
python data/load_dataset.py

# Test model training
python models/local_model.py

# Test privacy mechanisms
python privacy/differential_privacy.py

# Test visualization
python utils/visualization.py
```

## Configuration

Edit `config/config.yaml` to customize:
- Number of clients: `dataset.num_clients`
- Privacy budget: `privacy.epsilon`
- Training rounds: `federated.num_rounds`

## Expected Results

| Metric | Target | Typical |
|--------|--------|---------|
| Accuracy (Federated) | >95% | ~94-96% |
| Accuracy (FL+Privacy) | >93% | ~93-95% |
| Training Time | <60 min | ~30-45 min |
| Privacy Budget (ε) | 1.0 | 1.0 |

## Troubleshooting

**Issue**: Import errors
**Fix**: `$env:PYTHONPATH = "."; python main.py`

**Issue**: Out of memory
**Fix**: Reduce `model.n_estimators` to 50 in config.yaml

**Issue**: TensorFlow warnings
**Fix**: `$env:TF_CPP_MIN_LOG_LEVEL = "2"`

## Next Steps

1. ✅ Review generated plots in `results/figures/`
2. ✅ Read `results/evaluation_report.txt`
3. ✅ Customize config and re-run experiments
4. ✅ Use results for IEEE paper

## Support

- Check README.md for full documentation
- Test individual modules first if issues occur
- All modules have standalone `main()` functions for testing
