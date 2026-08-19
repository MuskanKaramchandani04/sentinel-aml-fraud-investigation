from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.ml.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_features


def _preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])


def train_and_save(df: pd.DataFrame, model_path: str, metrics_path: str, seed: int = 42) -> dict:
    X = prepare_features(df)
    y = df["label"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=220, max_depth=14, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
    }
    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocess", _preprocessor()), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        probability = pipeline.predict_proba(X_test)[:, 1]
        prediction = (probability >= 0.5).astype(int)
        report = classification_report(y_test, prediction, output_dict=True, zero_division=0)
        results[name] = {
            "precision": round(report["1"]["precision"], 4),
            "recall": round(report["1"]["recall"], 4),
            "f1": round(report["1"]["f1-score"], 4),
            "pr_auc": round(average_precision_score(y_test, probability), 4),
            "roc_auc": round(roc_auc_score(y_test, probability), 4),
            "confusion_matrix": confusion_matrix(y_test, prediction).tolist(),
        }
        fitted[name] = pipeline

    best_name = max(results, key=lambda name: results[name]["pr_auc"])
    payload = {
        "pipeline": fitted[best_name],
        "model_name": best_name,
        "threshold": 0.65,
        "feature_columns": list(X.columns),
    }
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, model_path)
    metrics = {"selected_model": best_name, "models": results, "test_rows": len(X_test), "positive_rate": round(float(y.mean()), 4)}
    Path(metrics_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics

