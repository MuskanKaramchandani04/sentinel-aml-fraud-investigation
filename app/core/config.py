from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    model_path: str = os.getenv("MODEL_PATH", "artifacts/fraud_model.joblib")
    metrics_path: str = os.getenv("METRICS_PATH", "artifacts/model_metrics.json")
    transactions_path: str = os.getenv(
        "TRANSACTIONS_PATH", "data/generated/transactions.csv"
    )
    alert_threshold: float = float(os.getenv("ALERT_THRESHOLD", "0.65"))
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))


settings = Settings()

