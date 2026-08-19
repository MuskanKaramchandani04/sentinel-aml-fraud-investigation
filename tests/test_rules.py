from app.services.rules import combined_risk, evaluate_rules


def test_high_risk_transaction_triggers_multiple_rules():
    transaction = {
        "amount": 25_000,
        "transactions_1h": 10,
        "transactions_24h": 35,
        "amount_to_average": 12,
        "is_new_beneficiary": 1,
        "country": "AE",
        "device_age_days": 1,
        "hour": 2,
    }
    findings = evaluate_rules(transaction)
    codes = {item["code"] for item in findings}
    assert {"VELOCITY", "NEW_BENEFICIARY", "NEW_DEVICE", "AMOUNT_DEVIATION", "UNUSUAL_TIME"}.issubset(codes)
    assert combined_risk(0.9, findings) >= 0.8


def test_normal_transaction_has_no_findings():
    transaction = {
        "amount": 500,
        "transactions_1h": 1,
        "transactions_24h": 3,
        "amount_to_average": 1.1,
        "is_new_beneficiary": 0,
        "country": "AE",
        "device_age_days": 300,
        "hour": 14,
    }
    assert evaluate_rules(transaction) == []

