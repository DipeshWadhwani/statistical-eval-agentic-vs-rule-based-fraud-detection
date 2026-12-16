import os
import time
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from agentic_workflow import fraud_graph  # Imports the 3-agent LangGraph pipeline

# 1. Load the 1,000-row dataset (strictly NO 'Class' column passed to agents)
df = pd.read_csv("test_sample_1000_enriched.csv")
STATS = {
    "v14_mean": df["V14"].mean(), "v14_std": df["V14"].std(),
    "v17_mean": df["V17"].mean(), "v17_std": df["V17"].std(),
    "v12_mean": df["V12"].mean(), "v12_std": df["V12"].std(),
    "amt_mean": df["Amount"].mean(), "amt_std": df["Amount"].std(),
}

CHECKPOINT_FILE = "agentic_checkpoint.csv"
OUTPUT_FILE = "agentic_results_1000.csv"

# 2. Resume automatically if a checkpoint exists
if os.path.exists(CHECKPOINT_FILE):
    completed_df = pd.read_csv(CHECKPOINT_FILE)
    completed_ids = set(completed_df["tx_id"])
    records = completed_df.to_dict("records")
    print(f"Resuming from checkpoint: {len(records)}/1000 transactions already completed.")
else:
    completed_ids = set()
    records = []

total = len(df)
llm_calls_made = 0

# 3. Execute the 3-agent workflow across all 1,000 transactions
for _, row in df.iterrows():
    if row["tx_id"] in completed_ids:
        continue

    t0 = time.perf_counter()
    output = fraud_graph.invoke({
        "tx_id": row["tx_id"],
        "amount": float(row["Amount"]),
        "hour_of_day": int(row["hour_of_day"]),
        "transaction_tier": str(row["transaction_tier"]),
        "tx_velocity_1h": int(row["tx_velocity_1h"]),
        "geo_mismatch": int(row["geo_mismatch"]),
        "new_device": int(row["new_device"]),
        "v14": float(row["V14"]),
        "v17": float(row["V17"]),
        "v12": float(row["V12"]),
        "stats": STATS,
    })
    elapsed = round(time.perf_counter() - t0, 3)

    row_result = row.to_dict()
    row_result.update({
        "agent_pred": output["is_fraud"],
        "agent_score": output["final_risk_score"],
        "agent1_anomaly": output["anomaly_score"],
        "agent1_escalated": output["escalated"],
        "agent2_context_score": output["context_risk_score"],
        "agent2_reasoning": output["context_reasoning"],
        "agent3_rationale": output["final_rationale"],
        "agent_latency_sec": elapsed,
    })
    records.append(row_result)

    if output["escalated"]:
        llm_calls_made += 1
        time.sleep(1.5)

    if len(records) % 25 == 0 or len(records) == total:
        pd.DataFrame(records).to_csv(CHECKPOINT_FILE, index=False)
        print(f"Progress: {len(records)}/{total} rows processed | Escalated LLM pipelines run: {llm_calls_made}")

# 4. Save final results & evaluate against 'Class' answer key
results_df = pd.DataFrame(records)
results_df.to_csv(OUTPUT_FILE, index=False)

y_true = results_df["Class"]
y_pred = results_df["agent_pred"]
y_score = results_df["agent_score"]

tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
auprc = average_precision_score(y_true, y_score)
fpr = fp / (fp + tn)
mean_latency = results_df["agent_latency_sec"].mean()

print("\n=== 3-AGENT LANGGRAPH + GEMINI WORKFLOW RESULTS (N = 1,000) ===")
print(f"TP: {tp} | FP: {fp} | TN: {tn} | FN: {fn}")
print(f"AUPRC:               {auprc:.4f}")
print(f"Precision:           {precision:.4f}")
print(f"Recall:              {recall:.4f}")
print(f"F1-Score:            {f1:.4f}")
print(f"False Positive Rate: {fpr:.4f} ({fp}/{fp+tn})")
print(f"Mean Latency (sec):  {mean_latency:.3f}s")
print(f"Escalation Rate:     {results_df['agent1_escalated'].mean()*100:.1f}%")