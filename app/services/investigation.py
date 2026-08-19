from __future__ import annotations


def build_investigation_summary(transaction: dict, risk_score: float, findings: list[dict], policy: list[dict]) -> dict:
    level = "critical" if risk_score >= 0.85 else "high" if risk_score >= 0.65 else "medium" if risk_score >= 0.4 else "low"
    reasons = [item["reason"] for item in findings] or ["No deterministic monitoring rule was triggered"]
    action = "escalate_for_human_review" if risk_score >= 0.65 else "continue_monitoring"
    return {
        "risk_level": level,
        "summary": f"Transaction {transaction['transaction_id']} received a {level} risk rating. " + " ".join(reasons),
        "recommended_action": action,
        "policy_evidence": policy,
        "human_approval_required": True,
        "disclaimer": "Decision support only. No allegation of wrongdoing is made by this system.",
    }

