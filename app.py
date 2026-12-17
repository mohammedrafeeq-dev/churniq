import pandas as pd
import plotly.express as px
import streamlit as st

from utils import DATA_PATH, TARGET_COLUMN, kpi_card, page_config, render_sidebar, section_header, train_artifacts


page_config("Home")
render_sidebar()

with st.spinner("Loading the AI churn intelligence workspace..."):
    artifacts = train_artifacts(str(DATA_PATH))

raw = artifacts["raw"]
clean = artifacts["clean"]
profiles = artifacts["customer_profiles"]
comparison = artifacts["comparison_summary"]

hero_left, hero_right = st.columns([1.35, 1], gap="large")

with hero_left:
    st.markdown(
        """
        <div class="hero-panel">
            <span class="hero-pill">AI Retention Command Center</span>
            <h1>Customer churn prediction that feels like a commercial SaaS product.</h1>
            <p>
                A polished Streamlit intelligence layer for your Colab ML project: churn modeling,
                model scoring, segmentation, recommendations, and business analytics in one dashboard.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with hero_right:
    st.markdown('<div class="glass-card hero-score">', unsafe_allow_html=True)
    st.caption("Production Model")
    st.metric(artifacts["best_model_name"], f"{comparison.iloc[0]['Combined_Score']:.3f}", "Combined ROC-AUC")
    fig = px.area(
        pd.DataFrame(
            {
                "Customer": range(len(profiles)),
                "Churn Probability": profiles["churn_probability"].sort_values().values,
            }
        ),
        x="Customer",
        y="Churn Probability",
        color_discrete_sequence=["#48cae4"],
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=220,
        margin=dict(l=0, r=0, t=20, b=0),
        yaxis_tickformat=".0%",
    )
    st.plotly_chart(fig, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown('<div class="metric-grid">', unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("Customers", f"{len(raw):,}", "Active profiles", "cyan")
with c2:
    kpi_card("Observed churn", f"{clean[TARGET_COLUMN].mean():.1%}", "Dataset baseline", "pink")
with c3:
    kpi_card("High-risk accounts", f"{profiles['high_risk'].sum():,}", "Model scored", "orange")
with c4:
    kpi_card("Avg. churn probability", f"{profiles['churn_probability'].mean():.1%}", "Portfolio risk", "green")
st.markdown("</div>", unsafe_allow_html=True)

section_header(
    "Overview",
    "One workflow from raw marketing data to retention decisions",
    "The app keeps your notebook pipeline intact and wraps it with executive analytics, customer-level predictions, and explainable retention recommendations.",
)

cards = st.columns(4)
card_content = [
    ("Dashboard", "Interactive Plotly business intelligence views for churn, spend, satisfaction, segments, and correlations."),
    ("Prediction", "A premium form that validates customer inputs, scores churn risk, visualizes probability, and exports a report."),
    ("Recommendations", "Cosine-similarity customer matching with segment-aware retention strategy guidance."),
    ("Model Analytics", "Model comparison, ROC-AUC stability, confusion matrices, feature importance, and XGBoost diagnostics."),
]
for col, (title, body) in zip(cards, card_content):
    with col:
        st.markdown(f'<div class="overview-card"><h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)

st.markdown(
    """
    <footer>
        <strong>ChurnIQ</strong> • Streamlit ML dashboard generated from the Applied ML final project.
    </footer>
    """,
    unsafe_allow_html=True,
)
