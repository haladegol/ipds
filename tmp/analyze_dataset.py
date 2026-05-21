import pandas as pd
import numpy as np
import os

filepath = r'c:\Users\asus\Downloads\hades2\uploads\2_20260319_165255_CSE-CIC-IDS-2018-V2.csv'

if not os.path.exists(filepath):
    print(f"File not found: {filepath}")
    exit(1)

print(f"Analyzing {filepath}...")

# Sample the dataset
try:
    df_sample = pd.read_csv(filepath, nrows=100000)
    print("Sample Loaded Successfully (100,000 rows)")
    
    # Check labels
    labels = df_sample['label'].unique()
    print("\nUnique Labels Found in Sample:")
    for label in labels:
        count = (df_sample['label'] == label).sum()
        print(f" - {label}: {count}")
    
    # Check features
    features = [c for c in df_sample.columns if c != 'label']
    print(f"\nNumber of features: {len(features)}")
    
    # Check for NaN/Inf
    print("\nChecking for Missing/Infinite Values...")
    # Replacing inf with nan for easier checking
    sample_numeric = df_sample[features].select_dtypes(include=[np.number])
    inf_count = np.isinf(sample_numeric).values.sum()
    nan_count = sample_numeric.isna().values.sum()
    print(f" - Infinite values: {inf_count}")
    print(f" - Missing values (NaN): {nan_count}")

except Exception as e:
    print(f"Error: {e}")
