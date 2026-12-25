
# ==========================================
# Step 1: Inspect CHT simulation data
# ==========================================

import pandas as pd

from project_paths import DATA_DIR


# Read CFD simulation data
file_path = DATA_DIR / "outputs-gpt.csv"
df = pd.read_csv(file_path)


# Display dataset information
print("\n--- Dataset Preview ---")
print(df.head())

print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Statistical Summary ---")
print(df.describe())
