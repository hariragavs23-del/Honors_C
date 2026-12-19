"""Quick script to check the Edge-IIoTset dataset."""
import pandas as pd
import numpy as np

print("Loading Edge-IIoTset dataset...")
df = pd.read_csv('data/raw/Edge-IIoTset.csv', low_memory=False)

print(f"\nDataset Shape: {df.shape}")
print(f"Total Samples: {len(df)}")
print(f"Total Features: {len(df.columns)}")

if 'Attack_type' in df.columns:
    print(f"\nAttack Type Distribution:")
    print(df['Attack_type'].value_counts())
    print(f"\nUnique Attack Types: {df['Attack_type'].nunique()}")
    
    # Check for classes with too few samples
    counts = df['Attack_type'].value_counts()
    print(f"\nSmallest class: {counts.min()} samples ({counts.idxmin()})")
    print(f"\nClasses with < 10 samples:")
    print(counts[counts < 10])
else:
    print("\nNo 'Attack_type' column found!")
    print(f"Available columns: {df.columns.tolist()[:20]}")
