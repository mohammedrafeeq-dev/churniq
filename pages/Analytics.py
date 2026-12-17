import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import DATA_PATH, dark_template, model_health_summary, page_config, render_sidebar, section_header, train_artifacts


page_config("Model Analytics")
render_sidebar()

with st.spinner("Loading model analytics..."):
    artifacts = train_artifacts(str(DATA_PATH))

results = artifacts["results_df"].reset_index().rename(columns={"index": "Model"})
comparison = artifacts["comparison_summary"].reset_index().rename(columns={"index": "Model"})

section_header(
    "Model Observatory",
    "Performance analytics",
    "Compare notebook models, inspect confusion matrices, and review the strongest churn drivers.",
)

for item in model_health_summary(artifacts):
    st.markdown(f'<span class="status-pill">{item}</span>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Model Comparison", "Confusion Matrix", "Feature Importance"])

with tab1:
    baseline = artifacts["baseline"]
    accuracy_view = results[["Model", "Accuracy"]].copy()
    accuracy_view["Majority baseline"] = baseline["accuracy"]
    fig = px.bar(
        accuracy_view,
        x="Model",
        y=["Accuracy", "Majority baseline"],
        barmode="group",
        title=f"Accuracy against the majority-class baseline on the {baseline['n_test']}-customer holdout",
    )
    fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_range=[0, 1])
    st.plotly_chart(fig, width="stretch")

    fig = px.bar(
        results,
        x="Model",
        y=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
        barmode="group",
        title="Test-set performance by model",
    )
    fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_range=[0, 1])
    st.plotly_chart(fig, width="stretch")

    fig = px.scatter(
        comparison,
        x="Gap",
        y="Combined_Score",
        size="Test ROC-AUC",
        color="Model",
        title="Model stability map",
    )
    fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(comparison.round(4), width="stretch")

with tab2:
    selected_model = st.selectbox("Select model", list(artifacts["confusion_matrices"].keys()))
    cm = artifacts["confusion_matrices"][selected_model]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted 0", "Predicted 1"],
            y=["Actual 0", "Actual 1"],
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
        )
    )
    fig.update_layout(template=dark_template(), title=f"{selected_model} confusion matrix", height=430, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")

with tab3:
    model = artifacts["best_model"]
    feature_names = artifacts["prepared"]["feature_names"]
    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({"feature": feature_names, "importance": model.feature_importances_})
    elif hasattr(model, "coef_"):
        importance = pd.DataFrame({"feature": feature_names, "importance": np.abs(model.coef_[0])})
    else:
        importance = pd.DataFrame({"feature": feature_names, "importance": np.zeros(len(feature_names))})

    top_features = importance.sort_values("importance", ascending=False).head(20)
    fig = px.bar(
        top_features.sort_values("importance"),
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top feature drivers for {artifacts['best_model_name']}",
        color="importance",
        color_continuous_scale=["#35d0ba", "#48cae4", "#ff477e"],
    )
    fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=650)
    st.plotly_chart(fig, width="stretch")
