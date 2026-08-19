from __future__ import annotations

import joblib
import pandas as pd

from app.ml.features import prepare_features


class FraudScorer:
    def __init__(self, model_path: str):
        payload = joblib.load(model_path)
        self.pipeline = payload["pipeline"]
        self.model_name = payload["model_name"]
        self.threshold = payload.get("threshold", 0.65)

    def score(self, frame: pd.DataFrame) -> list[float]:
        return self.pipeline.predict_proba(prepare_features(frame))[:, 1].tolist()

    def explain(self, frame: pd.DataFrame, top_n: int = 5) -> list[dict]:
        """Return global model importance as a stable, dependency-light explanation.

        Production systems should add local SHAP values; this fallback remains
        honest and always works for the included models.
        """
        preprocess = self.pipeline.named_steps["preprocess"]
        model = self.pipeline.named_steps["model"]
        names = preprocess.get_feature_names_out()
        if hasattr(model, "feature_importances_"):
            values = model.feature_importances_
        else:
            values = abs(model.coef_[0])
        ranked = sorted(zip(names, values), key=lambda item: item[1], reverse=True)[:top_n]
        return [{"feature": str(name), "importance": round(float(value), 4)} for name, value in ranked]

