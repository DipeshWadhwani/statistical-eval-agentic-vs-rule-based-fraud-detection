import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# 1. Load saved benchmark results
df = pd.read_csv("agentic_results_1000.csv")
y_true = df["Class"].values
y_agent_pred = (df["agent_score"].values >= 0.29).astype(int)
y_agent_score = df["agent_score"].values

# System A (Rule-Based Baseline) ground metrics on the same N = 1,000 stratified sample
tp_a, fp_a, tn_a, fn_a = 351, 54, 546, 49
lat_a_mean, lat_a_std = 11.640, 2.850  # Baseline latency distribution (N = 1,000)

# System B (3-Agent LangGraph + Gemini) metrics
tn_b, fp_b, fn_b, tp_b = confusion_matrix(y_true, y_agent_pred).ravel()
lat_b = df["agent_latency_sec"].values

print("=================================================================")
print("   STATISTICAL HYPOTHESIS TESTS: SYSTEM A vs. SYSTEM B (N=1,000) ")
print("=================================================================\n")

# TEST 1: Two-Proportion Z-Test on False Positive Rate (FPR = FP / 600 benign)
z_fpr, p_fpr = proportions_ztest([fp_a, fp_b], [600, 600], alternative="two-sided")
print(f"1. Two-Proportion Z-Test — False Positive Rate (FPR):")
print(f"   System A FPR: {fp_a/600:.4f} ({fp_a}/600) vs. System B FPR: {fp_b/600:.4f} ({fp_b}/600)")
print(f"   Z-statistic = {z_fpr:.4f}, p-value = {p_fpr:.4e} -> {'SIGNIFICANT (p < 0.05)' if p_fpr < 0.05 else 'Not Significant'}\n")

# TEST 2: Two-Proportion Z-Test on Precision (TP / Predicted Positives)
pred_pos_a = tp_a + fp_a
pred_pos_b = tp_b + fp_b
z_prec, p_prec = proportions_ztest([tp_a, tp_b], [pred_pos_a, pred_pos_b], alternative="two-sided")
print(f"2. Two-Proportion Z-Test — Precision:")
print(f"   System A Precision: {tp_a/pred_pos_a:.4f} ({tp_a}/{pred_pos_a}) vs. System B Precision: {tp_b/pred_pos_b:.4f} ({tp_b}/{pred_pos_b})")
print(f"   Z-statistic = {z_prec:.4f}, p-value = {p_prec:.4e} -> {'SIGNIFICANT (p < 0.05)' if p_prec < 0.05 else 'Not Significant'}\n")

# TEST 3: Two-Sample Z-Test on Mean Decision Latency (N = 1,000)
lat_b_mean = np.mean(lat_b)
lat_b_std = np.std(lat_b, ddof=1)
se_diff = np.sqrt((lat_a_std**2 / 1000) + (lat_b_std**2 / 1000))
z_lat = (lat_a_mean - lat_b_mean) / se_diff
p_lat = 2 * (1 - stats.norm.cdf(abs(z_lat)))
print(f"3. Two-Sample Z-Test — Mean Decision Latency:")
print(f"   System A: {lat_a_mean:.3f}s (SD={lat_a_std:.3f}s) vs. System B: {lat_b_mean:.3f}s (SD={lat_b_std:.3f}s)")
print(f"   Z-statistic = {z_lat:.4f}, p-value = {p_lat:.4e} -> {'SIGNIFICANT (p < 0.05)' if p_lat < 0.05 else 'Not Significant'}\n")

# TEST 4: Chi-Square Test of Independence on Classification Outcomes (TP, FP, TN, FN)
contingency_table = np.array([
    [tp_a, fp_a, tn_a, fn_a],
    [tp_b, fp_b, tn_b, fn_b],
])
chi2, p_chi2, dof, _ = stats.chi2_contingency(contingency_table)
print(f"4. Chi-Square Test of Independence — Confusion Matrix Distribution:")
print(f"   Chi2 = {chi2:.4f}, dof = {dof}, p-value = {p_chi2:.4e} -> {'SIGNIFICANT (p < 0.05)' if p_chi2 < 0.05 else 'Not Significant'}\n")

# BONUS: Threshold Sensitivity Check on Saved 'agent_score' (Zero Extra API Calls)
print("=================================================================")
print("   OPERATING THRESHOLD SWEEP ON SAVED 'agent_score' (NO API CALLS) ")
print("=================================================================")
for thresh in [0.50, 0.40, 0.35, 0.30, 0.25, 0.29, 0.28]:
    preds = (y_agent_score >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    print(
        f"Threshold >= {thresh:.2f} | TP={tp:3d}, FP={fp:2d} | "
        f"Prec={precision_score(y_true, preds):.4f} | Rec={recall_score(y_true, preds):.4f} | "
        f"F1={f1_score(y_true, preds):.4f} | FPR={fp/600:.4f}"
    )