"""
Generate a synthetic credit card fraud dataset similar to the Kaggle dataset.
The real dataset is at: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
"""
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

np.random.seed(42)

print("Generating synthetic credit card fraud dataset...")
print("This mimics the real Kaggle dataset structure.")

# Create synthetic data with similar characteristics
# 31 features: Time, V1-V28, Amount, Class
n_samples = 284807  # Same as real dataset
n_features = 30

# Create imbalanced dataset (~0.17% fraud like real data)
n_fraud = 492
n_legit = n_samples - n_fraud

print(f"Total samples: {n_samples:,}")
print(f"Legitimate: {n_legit:,} ({n_legit/n_samples*100:.2f}%)")
print(f"Fraud: {n_fraud} ({n_fraud/n_samples*100:.4f}%)")

# Generate features
X, y = make_classification(
    n_samples=n_samples,
    n_features=n_features,
    n_informative=15,
    n_redundant=10,
    n_clusters_per_class=2,
    weights=[0.9983, 0.0017],
    flip_y=0.01,
    random_state=42
)

# Create DataFrame with proper column names
columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
df = pd.DataFrame(X, columns=columns)
df['Class'] = y

# Make it more realistic
# Scale Amount to realistic range (0-25000)
df['Amount'] = np.abs(df['Amount'] * 500 + 100)

# Scale Time to seconds over ~48 hours
df['Time'] = np.random.uniform(0, 172800, n_samples)

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save
df.to_csv('data/creditcard.csv', index=False)
print(f"\nDataset saved to data/creditcard.csv")
print(f"Shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())
