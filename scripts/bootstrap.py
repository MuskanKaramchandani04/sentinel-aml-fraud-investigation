from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.data.generator import generate_transactions
from app.ml.train import train_and_save


if __name__ == "__main__":
    frame = generate_transactions(12_000, settings.random_seed, settings.transactions_path)
    metrics = train_and_save(frame, settings.model_path, settings.metrics_path, settings.random_seed)
    print("SentinelAML bootstrap complete")
    print(metrics)
