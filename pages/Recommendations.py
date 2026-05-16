import plotly.express as px
import streamlit as st

from utils import (
    DATA_PATH,
    RETENTION_STRATEGIES,
    RISK_COLORS,
    dark_template,
    get_similar_customers,
    page_config,
    render_sidebar,
    section_header,
    train_artifacts,
)


page_config("Recommendations")
render_sidebar()

with st.spinner("Building customer similarity workspace..."):
    artifacts = train_artifacts(str(DATA_PATH))

profiles = artifacts["customer_profiles"]

section_header(
    "Recommendation Engine",
    "Find similar customers and retention actions",
    "The recommendation layer uses the notebook cosine-similarity matrix over scaled encoded customer features.",
)

top = st.columns([0.7, 0.3], gap="large")
with top[0]:
    customer_idx = st.slider("Customer index", min_value=0, max_value=len(profiles) - 1, value=0)
with top[1]:
    top_n = st.number_input("Similar customers", min_value=3, max_value=20, value=5, step=1)

row = profiles.iloc[customer_idx]
label = row["segment_label"]
similar = get_similar_customers(customer_idx, artifacts, int(top_n))

c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Churn Probability", f"{row['churn_probability']:.1%}")
with c2:
    st.metric("Risk Segment", label)
with c3:
    st.metric("Similar Customers", len(similar))

st.markdown(
    f"""
    <div class="recommendation-card" style="border-color:{RISK_COLORS.get(label, '#48cae4')}">
        <h3>{label} Strategy</h3>
        <p>{RETENTION_STRATEGIES[label]}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.05, 0.95], gap="large")
with left:
    fig = px.bar(
        similar,
        x="customer_index",
        y="similarity_score",
        color="segment_label",
        color_discrete_map=RISK_COLORS,
        title="Top similar customer similarity scores",
    )
    fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", yaxis_range=[0, 1])
    st.plotly_chart(fig, width="stretch")

with right:
    search_segment = st.multiselect(
        "Filter segment",
        sorted(similar["segment_label"].unique().tolist()),
        default=sorted(similar["segment_label"].unique().tolist()),
    )
    filtered = similar[similar["segment_label"].isin(search_segment)]
    st.dataframe(
        filtered.style.format({"similarity_score": "{:.3f}", "churn_probability": "{:.1%}"}),
        width="stretch",
    )

with st.expander("Customer profile details", expanded=False):
    st.dataframe(profiles.iloc[[customer_idx]].T.astype(str), width="stretch")
