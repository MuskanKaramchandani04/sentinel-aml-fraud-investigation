import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="SentinelAML", page_icon="🛡️", layout="wide")
API = st.sidebar.text_input("API URL", os.getenv("API_URL", "http://localhost:8000"))
st.title("SentinelAML - Fraud & AML Investigation")
st.caption("Portfolio demonstration using synthetic data. Human review is mandatory.")

tab1, tab2, tab3 = st.tabs(["Score transaction", "Model performance", "About"])

with tab1:
    sample = {
        "transaction_id": "TXN-DEMO-001",
        "timestamp": "2026-08-19T01:30:00Z",
        "account_id": "ACC-00042",
        "beneficiary_id": "BEN-00999",
        "amount": 24500,
        "currency": "AED",
        "transaction_type": "transfer",
        "channel": "web",
        "country": "AE",
        "is_new_beneficiary": 1,
        "device_age_days": 1,
        "transactions_1h": 10,
        "transactions_24h": 31,
        "avg_amount_30d": 850,
        "account_age_days": 800,
    }
    text = st.text_area("Transaction JSON", json.dumps(sample, indent=2), height=370)
    if st.button("Analyze transaction", type="primary"):
        try:
            response = requests.post(f"{API}/transactions/score", json=json.loads(text), timeout=30)
            response.raise_for_status()
            result = response.json()
            a, b, c = st.columns(3)
            a.metric("Combined risk", result["combined_risk_score"])
            b.metric("Model probability", result["model_probability"])
            c.metric("Decision", result["investigation"]["recommended_action"])
            st.subheader("Investigation summary")
            st.write(result["investigation"]["summary"])
            st.subheader("Rule findings")
            st.dataframe(pd.DataFrame(result["rules"]), use_container_width=True)
            st.subheader("Model explanation")
            st.dataframe(pd.DataFrame(result["model_explanation"]), use_container_width=True)
            with st.expander("Full response"):
                st.json(result)
        except Exception as exc:
            st.error(f"Start the API first. Details: {exc}")

with tab2:
    path = Path("artifacts/model_metrics.json")
    if path.exists():
        metrics = json.loads(path.read_text())
        rows = [{"model": name, **values} for name, values in metrics["models"].items()]
        frame = pd.DataFrame(rows)
        st.dataframe(frame.drop(columns=["confusion_matrix"]), use_container_width=True)
        melted = frame.melt(id_vars="model", value_vars=["precision", "recall", "f1", "pr_auc"])
        st.plotly_chart(px.bar(melted, x="variable", y="value", color="model", barmode="group"), use_container_width=True)
    else:
        st.info("Run `python scripts/bootstrap.py` to generate model metrics.")

with tab3:
    st.markdown("This system combines supervised ML, deterministic AML rules, policy retrieval, graph analysis, FastAPI, human approval and monitoring. It does not make autonomous compliance decisions.")
