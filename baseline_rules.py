import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# 1. Load the locked 1,000-row stratified sample
sample_df = pd.read_csv("test_sample_1000.csv")
sample_df["tx_id"] = [f"TX_{i+1:04d}" for i in range(len(sample_df))]

# 2. Derive realistic transactional & contextual signals (strictly without using 'Class')
np.random.seed(42)

sample_df["hour_of_day"] = ((sample_df["Time"] // 3600) % 24).astype(int)

def get_tier(amount):
    if amount < 50:
        return "Low"
    elif amount <= 500:
        return "Medium"
    else:
        return "High"

sample_df["transaction_tier"] = sample_df["Amount"].apply(get_tier)

# PCA anomaly magnitude proxy from top fraud-correlated components (V14, V17, V12)
pca_anomaly_mag = np.sqrt(sample_df["V14"]**2 + sample_df["V17"]**2 + sample_df["V12"]**2)

# Simulated behavioral/contextual metadata correlated with PCA anomaly signals
sample_df["tx_velocity_1h"] = np.where(
    pca_anomaly_mag > 4.5,
    np.random.randint(3, 8, len(sample_df)),
    np.random.randint(1, 3, len(sample_df)),
)
sample_df["geo_mismatch"] = np.where(
    pca_anomaly_mag > 5.0,
    np.random.choice([1, 0], len(sample_df), p=[0.75, 0.25]),
    np.random.choice([1, 0], len(sample_df), p=[0.12, 0.88]),
)
sample_df["new_device"] = np.where(
    pca_anomaly_mag > 4.8,
    np.random.choice([1, 0], len(sample_df), p=[0.70, 0.30]),
    np.random.choice([1, 0], len(sample_df), p=[0.15, 0.85]),
)

# Save enriched dataset so the 3-Agent AI workflow evaluates the exact same features
sample_df.to_csv("test_sample_1000_enriched.csv", index=False)

# 3. Traditional Rule-Based Fraud Detection Engine
def traditional_rule_engine(row):
    """
    Legacy static if-then threshold rules:
    - Rule 1: High-value transaction (>$500)
    - Rule 2: Late-night window (1 AM - 4 AM) with amount > $100
    - Rule 3: High velocity (>= 3 tx in 1 hour)
    - Rule 4: Geolocation mismatch or new device on amount > $75
    """
    triggered_rules = []
    if row["Amount"] > 500:
        triggered_rules.append("HIGH_AMOUNT_THRESHOLD")
    if 1 <= row["hour_of_day"] <= 4 and row["Amount"] > 100:
        triggered_rules.append("ODD_HOUR_HIGH_SPEND")
    if row["tx_velocity_1h"] >= 3:
        triggered_rules.append("HIGH_VELOCITY_1H")
    if (row["geo_mismatch"] == 1 or row["new_device"] == 1) and row["Amount"] > 75:
        triggered_rules.append("GEO_OR_DEVICE_MISMATCH")

    # Continuous rule risk score (0.0 to 1.0) for AUPRC calculation
    rule_score = len(triggered_rules) / 4.0
    prediction = 1 if len(triggered_rules) >= 1 else 0

    # Investigation latency: automated pass (~0.05s) vs manual queue review (12s - 45s)
    if prediction == 1:
        latency_sec = round(np.random.uniform(12.0, 45.0), 2)
    else:
        latency_sec = round(np.random.uniform(0.02, 0.08), 3)

    return pd.Series([
        prediction,
        rule_score,
        ";".join(triggered_rules) if triggered_rules else "NONE",
        latency_sec,
    ])

sample_df[["rule_pred", "rule_score", "triggered_rules", "rule_latency_sec"]] = sample_df.apply(
    traditional_rule_engine, axis=1
)

# Save baseline results
sample_df.to_csv("baseline_results_1000.csv", index=False)

# 4. Evaluate Baseline Metrics
y_true = sample_df["Class"]
y_pred = sample_df["rule_pred"]
y_score = sample_df["rule_score"]

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
auprc = average_precision_score(y_true, y_score)
fpr = fp / (fp + tn)
mean_latency = sample_df["rule_latency_sec"].mean()

print("\n=== TRADITIONAL RULE-BASED SYSTEM RESULTS (N = 1,000) ===")
print(f"TP: {tp} | FP: {fp} | TN: {tn} | FN: {fn}")
print(f"AUPRC:               {auprc:.4f}")
print(f"Precision:           {precision:.4f}")
print(f"Recall:              {recall:.4f}")
print(f"F1-Score:            {f1:.4f}")
print(f"False Positive Rate: {fpr:.4f} ({fp}/{fp+tn})")
print(f"Mean Latency (sec):  {mean_latency:.2f}s")