from __future__ import annotations


HIGH_RISK_COUNTRIES = {"IR", "KP", "SY"}


def evaluate_rules(transaction: dict) -> list[dict]:
    findings = []

    def add(code: str, severity: str, reason: str, weight: float):
        findings.append({"code": code, "severity": severity, "reason": reason, "weight": weight})

    amount = float(transaction.get("amount", 0))
    one_hour = int(transaction.get("transactions_1h", 0))
    one_day = int(transaction.get("transactions_24h", 0))
    ratio = float(transaction.get("amount_to_average", 0))

    if 8_500 <= amount < 10_000 and one_day >= 7:
        add("STRUCTURING", "high", "Repeated activity just below a monitoring threshold", 0.30)
    if one_hour >= 8 or one_day >= 25:
        add("VELOCITY", "high", "Transaction frequency is significantly above normal", 0.25)
    if transaction.get("is_new_beneficiary") and amount >= 15_000:
        add("NEW_BENEFICIARY", "medium", "Large transfer to a new beneficiary", 0.20)
    if transaction.get("country") in HIGH_RISK_COUNTRIES:
        add("HIGH_RISK_CORRIDOR", "critical", "Transaction involves a high-risk corridor in this demo policy", 0.35)
    if int(transaction.get("device_age_days", 999)) <= 2 and amount >= 10_000:
        add("NEW_DEVICE", "high", "High-value activity from a newly observed device", 0.25)
    if ratio >= 8:
        add("AMOUNT_DEVIATION", "medium", "Amount is far above the account's recent average", 0.15)
    if int(transaction.get("hour", 12)) in {0, 1, 2, 3, 4} and amount >= 12_000:
        add("UNUSUAL_TIME", "medium", "High-value transaction occurred at an unusual hour", 0.10)
    return findings


def combined_risk(model_probability: float, findings: list[dict]) -> float:
    rule_score = min(1.0, sum(item["weight"] for item in findings))
    return round(min(1.0, 0.72 * model_probability + 0.28 * rule_score), 4)

