import glob
import numpy as np
import pandas as pd
from scipy.stats import binomtest

# 1. Show all CSVs in this folder so we know the exact baseline filename
csv_files = glob.glob("*.csv")
print("CSV files in folder:", csv_files)

# 2. Load both CSVs (change baseline filename below if yours is named differently)
df_agent = pd.read_csv("agentic_results_1000.csv")
df_base = pd.read_csv("baseline_results_1000.csv")  # <-- update if needed

# Merge on tx_id so System A and System B line up transaction-for-transaction
df = df_agent.merge(df_base[["tx_id", "rule_pred"]], on="tx_id", how="inner")
print(f"Matched rows: {len(df)}")

y_true = df["Class"].astype(int).values
pred_a = df["rule_pred"].astype(int).values
pred_b = (df["agent_score"] >= 0.29).astype(int).values

# ==========================================================
# TEST 1: Paired McNemar's Test for FPR (600 legitimate rows)
# ==========================================================
legit_mask = (y_true == 0)
a_legit = pred_a[legit_mask]
b_legit = pred_b[legit_mask]

n_legit = len(a_legit)
fp_a = int(a_legit.sum())
fp_b = int(b_legit.sum())

b_fpr = int(((a_legit == 1) & (b_legit == 0)).sum())  # A FP, B TN
c_fpr = int(((a_legit == 0) & (b_legit == 1)).sum())  # A TN, B FP
disc_fpr = b_fpr + c_fpr

chi2_fpr = (abs(b_fpr - c_fpr) - 1) ** 2 / disc_fpr if disc_fpr > 0 else 0.0
p_fpr = binomtest(min(b_fpr, c_fpr), disc_fpr, 0.5).pvalue if disc_fpr > 0 else 1.0

print("\n--- 1. PAIRED McNEMAR TEST (FPR, LEGITIMATE ONLY) ---")
print(f"n_legit = {n_legit}, FP_A = {fp_a} ({fp_a/n_legit:.2%}), FP_B = {fp_b} ({fp_b/n_legit:.2%})")
print(f"b (A FP, B TN) = {b_fpr}")
print(f"c (A TN, B FP) = {c_fpr}")
print(f"Discordant pairs = {disc_fpr}")
print(f"Continuity-corrected chi2(1) = {chi2_fpr:.4f}")
print(f"Exact two-sided binomial p-value = {p_fpr:.6e}")

# ==========================================================
# TEST 2: Paired Stratified Bootstrap for Precision Diff
# (10,000 replicates, preserving 600 legit / 400 fraud)
# ==========================================================
rng = np.random.default_rng(42)
n_boot = 10000

legit_idx = np.where(y_true == 0)[0]
fraud_idx = np.where(y_true == 1)[0]

diffs = []
skipped_undefined = 0

for _ in range(n_boot):
    sample_legit = rng.choice(legit_idx, size=len(legit_idx), replace=True)
    sample_fraud = rng.choice(fraud_idx, size=len(fraud_idx), replace=True)
    idx = np.concatenate([sample_legit, sample_fraud])

    yt = y_true[idx]
    pa = pred_a[idx]
    pb = pred_b[idx]

    denom_a = pa.sum()
    denom_b = pb.sum()

    if denom_a == 0 or denom_b == 0:
        skipped_undefined += 1
        continue

    prec_a = ((pa == 1) & (yt == 1)).sum() / denom_a
    prec_b = ((pb == 1) & (yt == 1)).sum() / denom_b
    diffs.append(prec_b - prec_a)

diffs = np.array(diffs)
obs_prec_a = ((pred_a == 1) & (y_true == 1)).sum() / pred_a.sum()
obs_prec_b = ((pred_b == 1) & (y_true == 1)).sum() / pred_b.sum()
obs_diff = obs_prec_b - obs_prec_a
ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])

print("\n--- 2. PAIRED STRATIFIED BOOTSTRAP (PRECISION: B - A) ---")
print(f"Observed Precision A = {obs_prec_a:.4%} | B = {obs_prec_b:.4%}")
print(f"Observed Diff (B - A) = {obs_diff:+.4%}")
print(f"Valid replicates = {len(diffs)} / {n_boot} (skipped undefined = {skipped_undefined})")
print(f"95% Percentile CI = [{ci_low:+.4%}, {ci_high:+.4%}]")
print(f"Significant at alpha=0.05? {'YES (CI excludes 0)' if (ci_low > 0 or ci_high < 0) else 'NO (CI includes 0)'}")