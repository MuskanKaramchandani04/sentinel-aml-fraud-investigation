from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd
from fastapi import FastAPI, HTTPException

from app.api.schemas import CaseDecision, TransactionInput
from app.core.config import settings
from app.data.generator import generate_transactions
from app.ml.scoring import FraudScorer
from app.ml.train import train_and_save
from app.services.graph import account_network
from app.services.investigation import build_investigation_summary
from app.services.policy_retrieval import PolicyRetriever
from app.services.rules import combined_risk, evaluate_rules

app = FastAPI(title="SentinelAML", version="1.0.0", description="Explainable fraud and AML investigation API using synthetic data")
scorer = None
transactions = pd.DataFrame()
alerts: dict[str, dict] = {}
cases: dict[str, dict] = {}
telemetry = {"requests": 0, "errors": 0, "total_latency_ms": 0.0}


@app.on_event("startup")
def startup() -> None:
    global scorer, transactions
    data_path = Path(settings.transactions_path)
    if not data_path.exists():
        transactions = generate_transactions(12_000, settings.random_seed, str(data_path))
    else:
        transactions = pd.read_csv(data_path, parse_dates=["timestamp"])
    if not Path(settings.model_path).exists():
        train_and_save(transactions, settings.model_path, settings.metrics_path, settings.random_seed)
    scorer = FraudScorer(settings.model_path)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": scorer.model_name if scorer else None, "transactions_loaded": len(transactions)}


@app.post("/transactions/score")
def score_transaction(payload: TransactionInput) -> dict:
    started = perf_counter()
    telemetry["requests"] += 1
    try:
        record = payload.model_dump()
        record["hour"] = payload.timestamp.hour
        record["amount_to_average"] = payload.amount / max(payload.avg_amount_30d, 1)
        frame = pd.DataFrame([record])
        probability = float(scorer.score(frame)[0])
        findings = evaluate_rules(record)
        risk_score = combined_risk(probability, findings)
        query = " ".join(item["reason"] for item in findings) or "transaction monitoring human decision"
        policy = PolicyRetriever().retrieve(query)
        investigation = build_investigation_summary(record, risk_score, findings, policy)
        response = {
            "transaction_id": payload.transaction_id,
            "model_probability": round(probability, 4),
            "combined_risk_score": risk_score,
            "rules": findings,
            "model_explanation": scorer.explain(frame),
            "investigation": investigation,
        }
        if risk_score >= settings.alert_threshold:
            alerts[payload.transaction_id] = response
            cases.setdefault(payload.transaction_id, {"status": "pending_review", "history": []})
        return response
    except Exception as exc:
        telemetry["errors"] += 1
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        telemetry["total_latency_ms"] += (perf_counter() - started) * 1000


@app.get("/alerts")
def list_alerts() -> list[dict]:
    return list(alerts.values())


@app.get("/alerts/{transaction_id}")
def get_alert(transaction_id: str) -> dict:
    if transaction_id not in alerts:
        raise HTTPException(status_code=404, detail="Alert not found")
    return alerts[transaction_id]


@app.get("/accounts/{account_id}/network")
def get_network(account_id: str, hops: int = 1) -> dict:
    return account_network(transactions, account_id, min(max(hops, 1), 2))


@app.post("/cases/{transaction_id}/decision")
def decide_case(transaction_id: str, decision: CaseDecision) -> dict:
    if transaction_id not in cases:
        raise HTTPException(status_code=404, detail="Case not found")
    entry = {**decision.model_dump(), "timestamp": datetime.now(timezone.utc).isoformat()}
    cases[transaction_id]["status"] = decision.decision
    cases[transaction_id]["history"].append(entry)
    return {"transaction_id": transaction_id, **cases[transaction_id]}


@app.get("/monitoring/metrics")
def monitoring_metrics() -> dict:
    model_metrics = json.loads(Path(settings.metrics_path).read_text()) if Path(settings.metrics_path).exists() else {}
    requests = telemetry["requests"]
    return {
        "runtime": {
            **telemetry,
            "average_latency_ms": round(telemetry["total_latency_ms"] / requests, 2) if requests else 0,
            "alerts_created": len(alerts),
            "cases_pending": sum(case["status"] == "pending_review" for case in cases.values()),
        },
        "model": model_metrics,
    }

