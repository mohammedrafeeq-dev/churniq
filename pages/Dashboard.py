import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import DATA_PATH, dark_template, kpi_card, page_config, render_sidebar, section_header, train_artifacts


page_config("Dashboard")
render_sidebar()

with st.spinner("Preparing customer intelligence charts..."):
    artifacts = train_artifacts(str(DATA_PATH))

clean = artifacts["clean"]
profiles = artifacts["customer_profiles"]
data = clean.copy()
data["churn_probability"] = profiles["churn_probability"].values
data["segment_label"] = profiles["segment_label"].values

section_header(
    "Business Intelligence",
    "Churn dashboard",
    "Interactive retention analytics built from the cleaned notebook dataset and model-scored customer profiles.",
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Churn rate", f"{data['churn'].mean():.1%}", "Actual target", "pink")
with c2:
    kpi_card("Predicted high risk", f"{profiles['high_risk'].mean():.1%}", "Model portfolio", "orange")
with c3:
    revenue_col = "total_spent" if "total_spent" in data.columns else data.select_dtypes(include=np.number).columns[0]
    kpi_card("Total revenue", f"${data[revenue_col].sum():,.0f}", revenue_col, "green")
with c4:
    sat = data["satisfaction_score"].mean() if "satisfaction_score" in data.columns else 0
    kpi_card("Avg satisfaction", f"{sat:.2f}", "Median-filled", "cyan")

tab1, tab2, tab3 = st.tabs(["Churn Analytics", "Customer Segments", "Correlation Lab"])

with tab1:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        fig = px.histogram(
            data,
            x="churn_probability",
            color="churn",
            nbins=30,
            barmode="overlay",
            color_discrete_sequence=["#35d0ba", "#ff477e"],
            title="Predicted churn probability distribution",
        )
        fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_title="Customers")
        st.plotly_chart(fig, width="stretch")
    with right:
        if "total_spent" in data.columns and "satisfaction_score" in data.columns:
            fig = px.scatter(
                data,
                x="satisfaction_score",
                y="total_spent",
                color="churn_probability",
                size="churn_probability",
                color_continuous_scale=["#35d0ba", "#ffd166", "#ff477e"],
                title="Satisfaction vs spend risk map",
            )
            fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, width="stretch")

    numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
    selected = st.multiselect("Revenue and behavior fields", numeric_cols, default=[c for c in ["total_spent", "total_visits", "avg_session_time", "spend_per_visit"] if c in numeric_cols])
    if selected:
        agg = data.groupby("churn")[selected].mean().reset_index()
        fig = px.bar(agg, x="churn", y=selected, barmode="group", title="Average behavior by churn class")
        fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")

with tab2:
    left, right = st.columns(2, gap="large")
    with left:
        counts = data["segment_label"].value_counts().reset_index()
        counts.columns = ["segment_label", "customers"]
        fig = px.pie(
            counts,
            values="customers",
            names="segment_label",
            hole=0.58,
            color="segment_label",
            color_discrete_map={"Critical Risk": "#ff477e", "High Risk": "#ff9f43", "Moderate Risk": "#ffd166", "Low Risk": "#35d0ba"},
            title="Customer risk segments",
        )
        fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.box(
            data,
            x="segment_label",
            y="churn_probability",
            color="segment_label",
            color_discrete_map={"Critical Risk": "#ff477e", "High Risk": "#ff9f43", "Moderate Risk": "#ffd166", "Low Risk": "#35d0ba"},
            title="Churn probability by segment",
        )
        fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
        st.plotly_chart(fig, width="stretch")

    st.dataframe(
        data.groupby("segment_label").mean(numeric_only=True).round(3),
        width="stretch",
    )

with tab3:
    numeric = data.select_dtypes(include=np.number)
    corr = numeric.corr()
    fig = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns, y=corr.columns, colorscale="RdBu", zmid=0))
    fig.update_layout(template=dark_template(), title="Correlation heatmap", height=720, paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, width="stretch")
