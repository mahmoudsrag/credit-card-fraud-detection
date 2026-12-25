"""Streamlit interface for the credit-card fraud models.

Run:
    streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = Path("models")
TARGET = "Class"

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")


@st.cache_resource
def load_model(name: str):
    """Load a fitted pipeline from models/ (train.py writes them there)."""
    path = MODEL_DIR / f"{name}.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


def score_frame(model, name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Return the input frame with a fraud probability column added."""
    features = df.drop(columns=[c for c in (TARGET,) if c in df.columns])
    if name == "isolation_forest":
        probability = -model.decision_function(features)
        # Map the raw anomaly score into a 0-1 range for display only.
        probability = (probability - probability.min()) / (
            np.ptp(probability) or 1.0
        )
    else:
        probability = model.predict_proba(features)[:, 1]
    out = df.copy()
    out["fraud_probability"] = probability
    return out


st.title("💳 Credit Card Fraud Detection")
st.caption(
    "Upload transactions in the same shape as creditcard.csv (V1-V28, Amount, optionally Class) "
    "and score them with a model trained by train.py."
)

with st.sidebar:
    st.header("Model")
    model_name = st.selectbox(
        "Choose a model",
        ["random_forest", "logistic_regression", "isolation_forest"],
    )
    threshold = st.slider("Decision threshold", 0.01, 0.99, 0.50, 0.01)
    st.caption("Models are loaded from models/. Run `python train.py --data data/creditcard.csv` first.")

model = load_model(model_name)

uploaded = st.file_uploader("Transactions CSV", type=["csv"])
if uploaded is not None:
    data = pd.read_csv(uploaded)
    st.write(f"Loaded **{len(data)}** rows and **{data.shape[1]}** columns.")
    st.dataframe(data.head(10), use_container_width=True)

    if model is None:
        st.error("No trained model found. Run train.py first.")
    elif st.button("Score transactions"):
        scored = score_frame(model, model_name, data)
        scored["is_fraud"] = (scored["fraud_probability"] >= threshold).astype(int)
        flagged = int(scored["is_fraud"].sum())

        left, right = st.columns(2)
        left.metric("Transactions scored", len(scored))
        right.metric(f"Flagged at threshold {threshold:.2f}", flagged)

        st.dataframe(
            scored.sort_values("fraud_probability", ascending=False),
            use_container_width=True,
        )
        st.download_button(
            "Download scored CSV",
            scored.to_csv(index=False).encode("utf-8"),
            file_name="scored_transactions.csv",
            mime="text/csv",
        )
else:
    st.info("Upload a CSV to start. The public dataset is available on Kaggle: mlg-ulb/creditcardfraud.")

st.divider()
st.subheader("How it works")
st.markdown(
    """
1. `train.py` cleans the data, trains three models and writes `models/*.joblib`.
2. This app loads the chosen model and scores uploaded transactions.
3. The threshold slider trades precision for recall: lower means more transactions are flagged.
"""
)
