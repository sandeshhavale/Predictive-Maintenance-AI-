# app.py — Machine Health Dashboard
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Predictive Maintenance AI", page_icon="🔧", layout="centered"
)

st.title("🔧 Predictive Maintenance AI")
st.caption("Predicts machine failure from live sensor readings")

# Load the trained model
model = joblib.load("model.pkl")

st.header("Enter current sensor readings")

col1, col2 = st.columns(2)
with col1:
    air_temp = st.slider("Air temperature [K]", 290.0, 310.0, 298.0, 0.1)
    proc_temp = st.slider("Process temperature [K]", 300.0, 315.0, 308.0, 0.1)
    rpm = st.slider("Rotational speed [rpm]", 1100, 2900, 1500, 10)
with col2:
    torque = st.slider("Torque [Nm]", 3.0, 80.0, 40.0, 0.1)
    tool_wear = st.slider("Tool wear [min]", 0, 260, 20, 1)

# Predict
input_df = pd.DataFrame(
    [[air_temp, proc_temp, rpm, torque, tool_wear]],
    columns=[
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]",
    ],
)

prediction = model.predict(input_df)[0]
failure_prob = model.predict_proba(input_df)[0][1]  # chance of failure

# Show machine health
st.header("Machine Health")
if prediction == 1:
    st.error("❌ FAILURE PREDICTED — schedule maintenance now!")
else:
    st.success("✅ Machine is HEALTHY")

# Risk gauge
st.metric("Failure risk", f"{failure_prob * 100:.1f}%")
st.progress(min(failure_prob, 1.0))

st.divider()

# Batch check: upload a CSV of many machines
st.header("📂 Batch check (upload CSV)")
uploaded = st.file_uploader("Upload a CSV with the 5 sensor columns", type="csv")
if uploaded is not None:
    batch = pd.read_csv(uploaded)
    preds = model.predict(batch)
    batch["Prediction"] = ["❌ Failure" if p == 1 else "✅ Healthy" for p in preds]
    st.dataframe(batch)
    st.download_button(
        "Download results",
        batch.to_csv(index=False).encode(),
        "predictions.csv",
        "text/csv",
    )
