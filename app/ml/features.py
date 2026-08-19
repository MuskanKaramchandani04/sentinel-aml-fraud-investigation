FEATURE_COLUMNS = [
    "amount",
    "is_new_beneficiary",
    "device_age_days",
    "transactions_1h",
    "transactions_24h",
    "avg_amount_30d",
    "account_age_days",
    "hour",
    "amount_to_average",
    "transaction_type",
    "channel",
    "country",
]

NUMERIC_FEATURES = [
    "amount",
    "is_new_beneficiary",
    "device_age_days",
    "transactions_1h",
    "transactions_24h",
    "avg_amount_30d",
    "account_age_days",
    "hour",
    "amount_to_average",
]

CATEGORICAL_FEATURES = ["transaction_type", "channel", "country"]


def prepare_features(df):
    result = df.copy()
    if "hour" not in result:
        result["hour"] = result["timestamp"].dt.hour
    if "amount_to_average" not in result:
        result["amount_to_average"] = result["amount"] / result["avg_amount_30d"].clip(lower=1)
    return result[FEATURE_COLUMNS]

