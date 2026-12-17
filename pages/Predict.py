import pandas as pd
import streamlit as st

from utils import (
    DATA_PATH,
    RETENTION_STRATEGIES,
    make_gauge,
    page_config,
    predict_customer,
    render_sidebar,
    report_download,
    risk_label,
    section_header,
    train_artifacts,
)


page_config("Predict")
render_sidebar()

with st.spinner("Loading prediction engine..."):
    artifacts = train_artifacts(str(DATA_PATH))

clean = artifacts["clean"]
X_template = artifacts["prepared"]["X_raw"]

section_header(
    "Prediction Studio",
    "Score a customer churn risk",
    "Enter a customer profile and generate a probability, confidence signal, risk segment, and downloadable retention report.",
)

if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None

left, right = st.columns([1.1, 0.9], gap="large")

with left:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("Customer Profile")
    with st.form("prediction_form"):
        inputs = {}
        cols = st.columns(2)
        for idx, col in enumerate(X_template.columns):
            target_col = cols[idx % 2]
            with target_col:
                series = X_template[col]
                if pd.api.types.is_numeric_dtype(series) and pd.api.types.is_integer_dtype(series):
                    inputs[col] = st.number_input(
                        col.replace("_", " ").title(),
                        min_value=int(series.min()),
                        max_value=int(series.max()),
                        value=int(series.median()),
                        step=1,
                    )
                elif pd.api.types.is_numeric_dtype(series):
                    min_val = float(series.min())
                    max_val = float(series.max())
                    default = float(series.median())
                    step = max((max_val - min_val) / 100, 0.01)
                    inputs[col] = st.number_input(col.replace("_", " ").title(), min_value=min_val, max_value=max_val, value=default, step=step)
                else:
                    options = sorted(series.dropna().astype(str).unique().tolist())
                    inputs[col] = st.selectbox(col.replace("_", " ").title(), options=options)

        submitted = st.form_submit_button("Predict Churn Risk", width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

if submitted:
    try:
        input_df = pd.DataFrame([inputs])
        probability, prediction = predict_customer(input_df, artifacts)
        st.session_state.last_prediction = {
            "probability": probability,
            "prediction": prediction,
            "inputs": inputs,
        }
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with right:
    result = st.session_state.last_prediction
    st.markdown('<div class="glass-card result-card">', unsafe_allow_html=True)
    if result is None:
        st.info("Submit the form to generate a churn risk profile.")
        st.progress(0)
    else:
        probability = result["probability"]
        label = risk_label(probability)
        st.plotly_chart(make_gauge(probability), width="stretch")
        if probability >= 0.5:
            st.error(f"{label}: this customer needs a retention intervention.")
        else:
            st.success(f"{label}: the customer is currently below the churn threshold.")
        st.progress(min(max(probability, 0.0), 1.0), text=f"Prediction confidence: {max(probability, 1-probability):.1%}")
        st.markdown(f"**Recommended action:** {RETENTION_STRATEGIES[label]}")
        st.download_button(
            "Download Prediction Report",
            data=report_download(probability, result["inputs"]),
            file_name="churniq_prediction_report.txt",
            mime="text/plain",
            width="stretch",
        )
    st.markdown("</div>", unsafe_allow_html=True)
