"""Streamlit monitoring dashboard: latency, cost per 1k requests, feature drift, feedback.

Run:  streamlit run monitoring/dashboard.py
"""
import json
import sqlite3

import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import ks_2samp

from churn.config import log_db_path, reference_path

st.set_page_config(page_title="Churn Service Monitor", layout="wide")
st.title("Churn Service Monitor")

db = log_db_path()
if not db.exists():
    st.warning(f"No log database at {db}. Send some /predict requests first.")
    st.stop()

with sqlite3.connect(db) as conn:
    preds = pd.read_sql("SELECT * FROM predictions", conn)
    fb = pd.read_sql("SELECT * FROM feedback", conn)

if preds.empty:
    st.info("No predictions logged yet.")
    st.stop()

# ---- Latency & volume
c1, c2, c3, c4 = st.columns(4)
c1.metric("Requests", len(preds))
c2.metric("p50 latency (ms)", f"{np.percentile(preds.latency_ms, 50):.1f}")
c3.metric("p95 latency (ms)", f"{np.percentile(preds.latency_ms, 95):.1f}")
c4.metric("Predicted churn rate", f"{preds.prediction.mean():.1%}")

preds["time"] = pd.to_datetime(preds.ts, unit="s")
st.subheader("Latency over time")
st.line_chart(preds.set_index("time")["latency_ms"])

# ---- Cost per 1,000 requests (simple estimate)
st.subheader("Cost estimate")
hourly_cost = st.number_input("Service cost per hour (USD) - your assumption", value=0.03,
                              step=0.01, format="%.3f")
hours = max((preds.ts.max() - preds.ts.min()) / 3600, 1.0)
cost_per_1k = hourly_cost * hours / len(preds) * 1000
st.metric("Estimated cost per 1,000 requests", f"${cost_per_1k:.2f}")
st.caption(f"Based on {len(preds)} requests over {hours:.1f} h (minimum 1 h).")

# ---- Feature drift: live data vs training reference sample (Kolmogorov-Smirnov test)
st.subheader("Feature drift (live vs training)")
ref_file = reference_path()
if not ref_file.exists():
    st.warning(f"Reference sample not found at {ref_file}.")
else:
    ref = pd.read_csv(ref_file)
    live = pd.json_normalize(preds["features"].map(json.loads))
    rows = []
    for col in ["tenure", "MonthlyCharges"]:
        if len(live) >= 30:
            stat, p = ks_2samp(ref[col], live[col])
            rows.append({"feature": col, "KS statistic": round(stat, 3),
                         "p-value": round(p, 4), "drift": "YES" if p < 0.05 else "no"})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("Need at least 30 live requests for a drift test.")
    left, right = st.columns(2)
    left.write("tenure: training mean vs live mean")
    left.write(f"{ref['tenure'].mean():.1f} vs {live['tenure'].mean():.1f}")
    right.write("MonthlyCharges: training mean vs live mean")
    right.write(f"{ref['MonthlyCharges'].mean():.1f} vs {live['MonthlyCharges'].mean():.1f}")

# ---- Feedback accuracy
st.subheader("Feedback")
if fb.empty:
    st.info("No feedback received yet.")
else:
    joined = fb.merge(preds, left_on="prediction_id", right_on="id")
    accuracy = (joined.actual_churn == joined.prediction).mean()
    st.metric("Accuracy on labelled feedback", f"{accuracy:.1%}")
    st.caption(f"{len(joined)} labelled predictions")
