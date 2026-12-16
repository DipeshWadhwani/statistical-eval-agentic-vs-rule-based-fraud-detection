import os
import time
import numpy as np
from typing import TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
)


def invoke_with_retry(chain, prompt: str, max_retries: int = 6):
    delay = 4.0
    for attempt in range(max_retries):
        try:
            return chain.invoke(prompt)
        except Exception as e:
            err_msg = str(e)
            if "403" in err_msg or "404" in err_msg or "NOT_FOUND" in err_msg or "PERMISSION_DENIED" in err_msg:
                raise
            if attempt == max_retries - 1:
                raise RuntimeError(f"API quota/rate limit exhausted after {max_retries} retries: {err_msg}") from e
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg or "Rate" in err_msg:
                print(f"   [Rate Limit 429] Waiting {delay:.1f}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(delay)
                delay = min(delay * 2, 65.0)
            else:
                print(f"   [API Warning] {err_msg[:80]}... Retrying in {delay:.1f}s")
                time.sleep(delay)


class ContextOutput(BaseModel):
    context_risk_score: float = Field(description="Risk score from 0.0 (clearly benign) to 1.0 (clearly fraudulent)")
    context_reasoning: str = Field(description="Concise 1-sentence behavioral and statistical risk rationale")


class DecisionOutput(BaseModel):
    is_fraud: int = Field(description="1 for fraud (block), 0 for legitimate (approve)")
    final_risk_score: float = Field(description="Calibrated final fraud probability between 0.0 and 1.0")
    final_rationale: str = Field(description="Concise 1-sentence audit rationale for final decision")


context_chain = llm.with_structured_output(ContextOutput)
decision_chain = llm.with_structured_output(DecisionOutput)


class FraudState(TypedDict):
    tx_id: int
    amount: float
    v14: float
    v17: float
    v12: float
    hour_of_day: int
    tx_velocity_1h: int
    geo_mismatch: int
    new_device: int
    stats: dict
    z_v14: float
    z_v17: float
    z_v12: float
    z_amt: float
    anomaly_score: float
    escalated: bool
    route: str
    context_risk_score: float
    context_reasoning: str
    is_fraud: int
    final_risk_score: float
    final_rationale: str


# AGENT 1: 3-Zone Unsupervised Statistical & Behavioral Gatekeeper (Pattern A)
def anomaly_detector_node(state: FraudState) -> dict:
    stats = state["stats"]
    z_v14 = round(abs((state["v14"] - stats["v14_mean"]) / stats["v14_std"]), 2)
    z_v17 = round(abs((state["v17"] - stats["v17_mean"]) / stats["v17_std"]), 2)
    z_v12 = round(abs((state["v12"] - stats["v12_mean"]) / stats["v12_std"]), 2)
    z_amt = round(max(0.0, (state["amount"] - stats["amt_mean"]) / stats["amt_std"]), 2)

    raw_z = (0.40 * z_v14) + (0.30 * z_v17) + (0.20 * z_v12) + (0.10 * z_amt)
    anomaly_score = round(float(np.clip(raw_z / 2.2, 0.0, 1.0)), 4)

    red_flags = (
        int(state["geo_mismatch"] == 1)
        + int(state["new_device"] == 1)
        + int(state["tx_velocity_1h"] >= 4)
        + int(state["hour_of_day"] in [0, 1, 2, 3, 4])
    )

    # ZONE 3: Extreme outlier + converging behavioral red flags -> Auto-Block ($0 LLM cost)
    if anomaly_score >= 0.75 and red_flags >= 2:
        return {
            "z_v14": z_v14, "z_v17": z_v17, "z_v12": z_v12, "z_amt": z_amt,
            "anomaly_score": anomaly_score,
            "escalated": False,
            "route": "auto_block",
            "context_risk_score": 0.95,
            "context_reasoning": "AUTO_BLOCKED_EXTREME_OUTLIER",
            "is_fraud": 1,
            "final_risk_score": round(max(0.90, anomaly_score), 4),
            "final_rationale": "Auto-blocked by Agent 1: extreme statistical outlier with converging behavioral flags.",
        }

    # ZONE 2: Gray-zone anomaly OR strong single PCA outlier (>= 2.2σ) OR 2+ behavioral flags -> LLM Review
    if (anomaly_score >= 0.22) or (max(z_v14, z_v17, z_v12) >= 2.2) or (red_flags >= 2):
        return {
            "z_v14": z_v14, "z_v17": z_v17, "z_v12": z_v12, "z_amt": z_amt,
            "anomaly_score": anomaly_score,
            "escalated": True,
            "route": "llm_review",
        }

    # ZONE 1: Low risk -> Auto-Clear ($0 LLM cost)
    return {
        "z_v14": z_v14, "z_v17": z_v17, "z_v12": z_v12, "z_amt": z_amt,
        "anomaly_score": anomaly_score,
        "escalated": False,
        "route": "auto_clear",
        "context_risk_score": 0.0,
        "context_reasoning": "BYPASSED_LOW_ANOMALY",
        "is_fraud": 0,
        "final_risk_score": round(anomaly_score * 0.4, 4),
        "final_rationale": "Auto-cleared by Agent 1 statistical & behavioral gatekeeper.",
    }


def route_after_anomaly(state: FraudState) -> str:
    return "context_verifier" if state["route"] == "llm_review" else END


# AGENT 2: Context Verifier with Static Prefix Caching (Pattern C) & Short-Circuiting (Pattern B)
CONTEXT_SYSTEM_PREFIX = """You are a senior financial fraud analyst evaluating gray-zone credit card transactions.
Analyze the statistical Z-scores (standard deviations from normal) alongside behavioral context.
Rules:
- High V14, V17, or V12 Z-scores (>2.0σ) strongly indicate anomalous card behavior even when dollar Amount is small.
- Benign single-flag activity (e.g., new device during daytime with normal velocity and low Z-scores) is usually legitimate.
- Output context_risk_score from 0.0 (clearly legitimate) to 1.0 (clearly fraudulent)."""


def context_verifier_node(state: FraudState) -> dict:
    prompt = (
        f"{CONTEXT_SYSTEM_PREFIX}\n\n"
        f"Transaction Telemetry:\n"
        f"- Amount: ${state['amount']:.2f} (Z={state['z_amt']}σ)\n"
        f"- PCA Z-Scores: V14={state['z_v14']}σ, V17={state['z_v17']}σ, V12={state['z_v12']}σ\n"
        f"- Blended Anomaly Score: {state['anomaly_score']}\n"
        f"- Hour of Day (0-23): {state['hour_of_day']}\n"
        f"- 1-Hour Tx Velocity: {state['tx_velocity_1h']}\n"
        f"- Geo Mismatch: {state['geo_mismatch']} | New Device: {state['new_device']}"
    )
    res: ContextOutput = invoke_with_retry(context_chain, prompt)
    score = round(float(np.clip(res.context_risk_score, 0.0, 1.0)), 4)

    # Pattern B: Short-circuit Agent 3 when Agent 2 has high certainty (< 0.15 or > 0.85)
    if score < 0.15:
        return {
            "context_risk_score": score,
            "context_reasoning": res.context_reasoning,
            "is_fraud": 0,
            "final_risk_score": score,
            "final_rationale": f"Short-circuited approve by Agent 2: {res.context_reasoning}",
        }
    if score > 0.85:
        return {
            "context_risk_score": score,
            "context_reasoning": res.context_reasoning,
            "is_fraud": 1,
            "final_risk_score": score,
            "final_rationale": f"Short-circuited block by Agent 2: {res.context_reasoning}",
        }

    return {
        "context_risk_score": score,
        "context_reasoning": res.context_reasoning,
    }


def route_after_context(state: FraudState) -> str:
    if state["context_risk_score"] < 0.15 or state["context_risk_score"] > 0.85:
        return END
    return "decision_agent"


# AGENT 3: Autonomous Decision Arbiter for Borderline Cases (0.15 <= score <= 0.85)
DECISION_SYSTEM_PREFIX = """You are the final autonomous fraud decision arbiter resolving borderline transactions.
Weigh statistical Z-scores against Agent 2's behavioral verification to minimize false customer declines while catching true fraud.
Decision rule: Set is_fraud = 1 (block) when combined evidence indicates probable fraud (calibrated risk >= 0.35 or strong >2.2σ PCA spikes with suspicious context); otherwise set is_fraud = 0 (approve)."""


def decision_agent_node(state: FraudState) -> dict:
    prompt = (
        f"{DECISION_SYSTEM_PREFIX}\n\n"
        f"Case Summary:\n"
        f"- Amount: ${state['amount']:.2f} (Z={state['z_amt']}σ)\n"
        f"- PCA Z-Scores: V14={state['z_v14']}σ, V17={state['z_v17']}σ, V12={state['z_v12']}σ\n"
        f"- Blended Anomaly Score: {state['anomaly_score']}\n"
        f"- Behavioral Flags: geo_mismatch={state['geo_mismatch']}, new_device={state['new_device']}, velocity_1h={state['tx_velocity_1h']}, hour={state['hour_of_day']}\n"
        f"- Agent 2 Context Risk Score: {state['context_risk_score']}\n"
        f"- Agent 2 Reasoning: {state['context_reasoning']}"
    )
    decision: DecisionOutput = invoke_with_retry(decision_chain, prompt)
    return {
        "is_fraud": int(decision.is_fraud),
        "final_risk_score": round(float(np.clip(decision.final_risk_score, 0.0, 1.0)), 4),
        "final_rationale": decision.final_rationale,
    }


builder = StateGraph(FraudState)
builder.add_node("anomaly_detector", anomaly_detector_node)
builder.add_node("context_verifier", context_verifier_node)
builder.add_node("decision_agent", decision_agent_node)

builder.add_edge(START, "anomaly_detector")
builder.add_conditional_edges("anomaly_detector", route_after_anomaly)
builder.add_conditional_edges("context_verifier", route_after_context)
builder.add_edge("decision_agent", END)

fraud_graph = builder.compile()