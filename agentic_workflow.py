import os
import time
from typing import TypedDict
import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

# 1. Load API key from .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError("Missing GEMINI_API_KEY in .env file!")

# 2. Initialize Gemini 2.5 Flash
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    temperature=0,
)

# 3. Structured Output Schemas
class ContextAssessment(BaseModel):
    context_risk_score: float = Field(
        description="Behavioral risk score between 0.0 (completely normal) and 1.0 (highly suspicious)"
    )
    behavioral_flags: list[str] = Field(
        description="Short tags explaining behavioral anomalies or benign explanations"
    )
    reasoning: str = Field(
        description="One-sentence explanation of whether the transaction context makes sense"
    )

class FinalDecision(BaseModel):
    is_fraud: int = Field(description="1 if fraudulent, 0 if legitimate")
    final_risk_score: float = Field(description="Calibrated fraud probability between 0.0 and 1.0")
    rationale: str = Field(description="Concise final justification combining statistical and contextual evidence")

context_llm = llm.with_structured_output(ContextAssessment)
decision_llm = llm.with_structured_output(FinalDecision)

# Exponential backoff retry wrapper for 429 rate limits
def invoke_with_retry(chain, prompt: str, max_retries: int = 6):
    delay = 4.0
    for attempt in range(max_retries):
        try:
            return chain.invoke(prompt)
        except Exception as e:
            err_msg = str(e)
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "Rate" in err_msg:
                print(f"   [Rate Limit 429] Waiting {delay:.1f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(delay)
                delay = min(delay * 2, 65.0)
            elif attempt < max_retries - 1:
                print(f"   [API Warning] {err_msg[:80]}... Retrying in {delay:.1f}s")
                time.sleep(delay)
            else:
                raise

# 4. Shared LangGraph State
class FraudState(TypedDict):
    tx_id: str
    amount: float
    hour_of_day: int
    transaction_tier: str
    tx_velocity_1h: int
    geo_mismatch: int
    new_device: int
    v14: float
    v17: float
    v12: float
    stats: dict
    anomaly_score: float
    escalated: bool
    context_risk_score: float
    context_reasoning: str
    is_fraud: int
    final_risk_score: float
    final_rationale: str

# ==============================================================================
# AGENT 1: ANOMALY DETECTOR AGENT (Unsupervised Statistical Gatekeeper)
# ==============================================================================
def anomaly_detector_node(state: FraudState) -> dict:
    stats = state["stats"]
    z_v14 = abs((state["v14"] - stats["v14_mean"]) / stats["v14_std"])
    z_v17 = abs((state["v17"] - stats["v17_mean"]) / stats["v17_std"])
    z_v12 = abs((state["v12"] - stats["v12_mean"]) / stats["v12_std"])
    z_amt = max(0.0, (state["amount"] - stats["amt_mean"]) / stats["amt_std"])

    raw_z = (0.40 * z_v14) + (0.30 * z_v17) + (0.20 * z_v12) + (0.10 * z_amt)
    anomaly_score = round(float(np.clip(raw_z / 2.2, 0.0, 1.0)), 4)

    # Count converging behavioral red flags (avoids false alarms on single benign events)
    red_flags = (
        int(state["geo_mismatch"] == 1)
        + int(state["new_device"] == 1)
        + int(state["tx_velocity_1h"] >= 4)
        + int(state["hour_of_day"] in [0, 1, 2, 3, 4])
    )

    # Escalate only if strong statistical anomaly (>= 0.25) OR 2+ behavioral flags converge
    escalated = (anomaly_score >= 0.25) or (red_flags >= 2)

    if not escalated:
        return {
            "anomaly_score": anomaly_score,
            "escalated": False,
            "context_risk_score": 0.0,
            "context_reasoning": "BYPASSED_LOW_ANOMALY",
            "is_fraud": 0,
            "final_risk_score": round(anomaly_score * 0.4, 4),
            "final_rationale": "Cleared automatically by Agent 1 statistical & behavioral gatekeeper.",
        }

    return {"anomaly_score": anomaly_score, "escalated": True}

def route_after_anomaly(state: FraudState) -> str:
    return "context_verifier" if state["escalated"] else END 



# ==============================================================================
# AGENT 2: CONTEXT-VERIFICATION AGENT (LLM Behavioral Reasoner)
# ==============================================================================
def context_verifier_node(state: FraudState) -> dict:
    prompt = f"""You are a Senior Banking Context-Verification Agent.
Evaluate whether this flagged credit card transaction has coherent behavioral context or signs of account takeover/fraud.
Note: A single high-value daytime purchase on a known device with normal velocity is often a legitimate customer (avoid false positives). Multiple converging anomalies (geo mismatch + new device + high velocity + odd hour) strongly indicate fraud.

Transaction Details:
- Amount: ${state['amount']:.2f} (Tier: {state['transaction_tier']})
- Hour of Day (0-23): {state['hour_of_day']}
- 1-Hour Transaction Velocity: {state['tx_velocity_1h']} tx/hr
- Geolocation Mismatch: {bool(state['geo_mismatch'])}
- Unrecognized New Device: {bool(state['new_device'])}
- Agent 1 Statistical Anomaly Score (0-1): {state['anomaly_score']}
"""
    result: ContextAssessment = invoke_with_retry(context_llm, prompt)
    return {
        "context_risk_score": round(result.context_risk_score, 4),
        "context_reasoning": f"{result.reasoning} | Flags: {', '.join(result.behavioral_flags)}",
    }

# ==============================================================================
# AGENT 3: DECISION AGENT (LLM Autonomous Arbiter)
# ==============================================================================
def decision_agent_node(state: FraudState) -> dict:
    prompt = f"""You are the Final Fraud Decision Agent. Synthesize the statistical evidence from Agent 1 and behavioral context from Agent 2 to issue a final verdict.

Evidence Summary:
- Transaction: ${state['amount']:.2f} at hour {state['hour_of_day']} (Velocity: {state['tx_velocity_1h']}/hr, Geo Mismatch: {bool(state['geo_mismatch'])}, New Device: {bool(state['new_device'])})
- Agent 1 Statistical Anomaly Score: {state['anomaly_score']} (0.0 = normal, 1.0 = extreme outlier)
- Agent 2 Context Risk Score: {state['context_risk_score']}
- Agent 2 Analysis: {state['context_reasoning']}

Decide whether is_fraud = 1 (block) or 0 (approve) and provide a calibrated final_risk_score (0.0 to 1.0).
"""
    decision: FinalDecision = invoke_with_retry(decision_llm, prompt)
    return {
        "is_fraud": decision.is_fraud,
        "final_risk_score": round(decision.final_risk_score, 4),
        "final_rationale": decision.rationale,
    }

# ==============================================================================
# COMPILE & EXPORT LANGGRAPH PIPELINE
# ==============================================================================
builder = StateGraph(FraudState)
builder.add_node("anomaly_detector", anomaly_detector_node)
builder.add_node("context_verifier", context_verifier_node)
builder.add_node("decision_agent", decision_agent_node)

builder.add_edge(START, "anomaly_detector")
builder.add_conditional_edges("anomaly_detector", route_after_anomaly)
builder.add_edge("context_verifier", "decision_agent")
builder.add_edge("decision_agent", END)

fraud_graph = builder.compile()