"""Predict for a synthetic customer and monitor batches and model quality."""

import os

import pandas as pd
import requests
import streamlit as st


st.set_page_config(page_title="Practice 7 | Credit default scoring", layout="wide")
st.title("Credit default scoring")
api_url = os.getenv("API_URL", "http://localhost:8000")
tracking_url = os.getenv("MLFLOW_UI_URL", "http://localhost:5000")


def show_prediction():
    st.subheader("Predict a new customer")
    st.write("Score one synthetic customer at a time. A successful request saves the prediction to PostgreSQL.")
    if st.button("Predict next customer", type="primary"):
        with st.spinner("Scoring customer…"):
            try:
                if "pending_customer" not in st.session_state:
                    response = requests.get(f"{api_url}/synthetic/next", timeout=5)
                    response.raise_for_status()
                    customer = response.json()["customer"]
                    if customer is None:
                        st.info("All synthetic customers have been scored.")
                    else:
                        st.session_state.pending_customer = customer
                if "pending_customer" in st.session_state:
                    response = requests.post(
                        f"{api_url}/predict", json=st.session_state.pending_customer, timeout=25
                    )
                    response.raise_for_status()
                    st.session_state.prediction_result = response.json()
                    del st.session_state.pending_customer
            except requests.HTTPError as error:
                try:
                    detail = error.response.json().get("detail", "")
                except ValueError:
                    detail = ""
                st.error(f"Prediction request failed ({error.response.status_code}). {detail}")
            except requests.RequestException:
                st.error("Prediction service unavailable. Click again to retry the same customer.")

    result = st.session_state.get("prediction_result")
    if result:
        probability, label = st.columns(2)
        probability.metric("Default probability", f'{result["prediction"]:.1%}')
        label.metric("Predicted class", "Default" if result["predicted_default"] else "No default")
        st.caption(f'Customer {result["id"]} · Threshold {result["decision_threshold"]:.1%}')
        if result["mlflow_trace_id"]:
            st.caption("MLflow trace ID")
            st.code(result["mlflow_trace_id"], language=None)
            st.link_button("Open MLflow traces", tracking_url)
        else:
            st.warning("Prediction saved. The MLflow trace could not be confirmed.")


@st.fragment(run_every=30)
def show_monitoring():
    try:
        response = requests.get(f"{api_url}/summary", timeout=5)
        response.raise_for_status()
        summary = response.json()
    except requests.RequestException:
        st.error("The monitoring API is unavailable. This page retries every 30 seconds.")
        return

    runs = summary["batch_runs"]
    quality = summary["quality_history"]
    current_quality = quality[0]["metrics"] if quality else {}
    ready, scored, status, auc = st.columns(4)
    ready.metric("Input snapshots", f'{summary["input_rows"]:,}')
    scored.metric("Scored by current model", f'{summary["scored_rows"]:,}')
    status.metric("Latest batch", runs[0]["status"].title() if runs else "Waiting")
    auc_value = current_quality.get("roc_auc")
    auc.metric("Observed ROC-AUC", f"{auc_value:.3f}" if auc_value is not None else "Pending")
    if summary["model_version"]:
        st.caption(f'Model version {summary["model_version"]}')

    st.subheader("Batch health")
    if runs:
        recent = pd.DataFrame(runs).drop(columns=["model_version"])
        recent["finished_at"] = pd.to_datetime(recent["finished_at"], utc=True, format="mixed")
        recent = recent.rename(columns={
            "finished_at": "Finished (UTC)", "rows_scored": "Rows scored",
            "duration_seconds": "Duration (s)", "error_type": "Error type", "status": "Status",
        })
        st.bar_chart(recent.sort_values("Finished (UTC)"), x="Finished (UTC)", y="Rows scored")
        st.dataframe(recent, hide_index=True)
    else:
        st.info("Batch runs will appear after the worker scores its first snapshots.")

    st.subheader("Quality after outcomes arrive")
    if quality:
        history = pd.DataFrame(
            [{"Evaluated (UTC)": entry["evaluated_at"], **entry["metrics"]} for entry in quality]
        ).rename(columns={
            "labeled_rows": "Labeled rows", "roc_auc": "ROC-AUC", "brier_score": "Brier score",
            "label_coverage": "Label coverage", "defaults_captured": "Defaults captured",
            "precision_at_10pct": "Precision at 10%", "recall_at_10pct": "Recall at 10%",
            "average_precision": "Average precision", "reviewed": "Reviewed",
        })
        history["Evaluated (UTC)"] = pd.to_datetime(history["Evaluated (UTC)"], utc=True, format="mixed")
        series = [name for name in ["ROC-AUC", "Brier score"] if name in history]
        if len(history) > 1:
            st.line_chart(history.sort_values("Evaluated (UTC)"), x="Evaluated (UTC)", y=series)
        st.dataframe(history, hide_index=True)
    else:
        st.info("Quality metrics will appear when observed defaults can be matched to predictions.")

    st.link_button("Open MLflow experiments", tracking_url)


prediction_tab, monitoring_tab = st.tabs(["Predict", "Monitoring"])
with prediction_tab:
    show_prediction()
with monitoring_tab:
    show_monitoring()
