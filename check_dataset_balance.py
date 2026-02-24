import pandas as pd

# Path to the balanced dataset CSV
CSV_FILE = "balanced_train.csv"  # Update if different

# Load the dataset
df = pd.read_csv(CSV_FILE)

# Print class distribution
print("✅ Balanced Class Distribution:")
print(df["diagnosis"].value_counts())
