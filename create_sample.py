import pandas as pd

# 1. Load the full 284,807-row dataset
df = pd.read_csv("creditcard.csv")

# 2. Pick 400 random Fraud rows (Class == 1) and 600 random Legitimate rows (Class == 0)
fraud_sample = df[df["Class"] == 1].sample(n=400, random_state=42)
legit_sample = df[df["Class"] == 0].sample(n=600, random_state=42)

# 3. Combine and shuffle them so frauds aren't all grouped at the top
sample_1000 = pd.concat([fraud_sample, legit_sample]).sample(frac=1, random_state=42).reset_index(drop=True)

# 4. Save to a new 1,000-row CSV file
sample_1000.to_csv("test_sample_1000.csv", index=False)

print("Done! Saved test_sample_1000.csv with shape:", sample_1000.shape)
print(sample_1000["Class"].value_counts())