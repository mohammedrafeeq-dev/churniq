from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from imblearn.over_sampling import SMOTE
except Exception:  # pragma: no cover - optional dependency fallback
    SMOTE = None

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional dependency fallback
    XGBClassifier = None

try:
    import joblib
except Exception:  # pragma: no cover - local runtime fallback
    joblib = None


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dataset.csv"
MODEL_DIR = ROOT / "model"
STYLE_PATH = ROOT / "assets" / "style.css"

TARGET_COLUMN = "Churn"

DATASET_SOURCE = (
    "UCI Machine Learning Repository, Iranian Churn dataset (ID 563): 3,150 customers "
    "collected from an Iranian telecom company over 12 months, CC BY 4.0"
)

# Coded categoricals in the published dataset, mapped to readable labels.
CATEGORICAL_LABELS = {
    "Tariff Plan": {1: "Pay as you go", 2: "Contractual"},
    "Status": {1: "Active", 2: "Inactive"},
}

RETENTION_STRATEGIES = {
    "Critical Risk": (
        "Immediate senior account outreach, premium loyalty reward, exclusive 20-30% "
        "discount, and a satisfaction recovery call within 48 hours."
    ),
    "High Risk": (
        "Launch a win-back campaign with a time-limited 10-15% coupon, loyalty-program "
        "invite, and product highlights matched to prior behavior."
    ),
    "Moderate Risk": (
        "Enroll in a re-engagement journey with personalized product recommendations, "
        "monthly content, and small anniversary or birthday incentives."
    ),
    "Low Risk": (
        "Maintain engagement through product updates, referral rewards, early access, "
        "and lightweight loyalty recognition."
    ),
}

RISK_COLORS = {
    "Critical Risk": "#ff477e",
    "High Risk": "#ff9f43",
    "Moderate Risk": "#ffd166",
    "Low Risk": "#35d0ba",
}

def inject_css() -> None:
    """Load the custom dark dashboard stylesheet."""
    if STYLE_PATH.exists():
        st.markdown(f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def page_config(title: str) -> None:
    st.set_page_config(
        page_title=f"ChurnIQ | {title}",
        page_icon=str(ROOT / "assets" / "logo.png"),
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()


def render_sidebar() -> None:
    with st.sidebar:
        st.image(str(ROOT / "assets" / "logo.png"), width=76)
        st.markdown("### ChurnIQ")
        st.caption("Enterprise churn intelligence")
        st.divider()
        st.markdown(
            """
            **Model stack**
            - Logistic Regression
            - Random Forest
            - XGBoost
            - SMOTE balancing
            - Cosine similarity
            """
        )


@st.cache_data(show_spinner=False)
def load_dataset(path: str = str(DATA_PATH)) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalise the Iranian Churn schema: tidy the column names and label the coded fields."""
    data = raw_df.copy()
    data.columns = [" ".join(str(col).split()) for col in data.columns]

    for column, mapping in CATEGORICAL_LABELS.items():
        if column in data.columns:
            data[column] = data[column].map(mapping).fillna(data[column].astype(str))

    return data


def prepare_features(data: pd.DataFrame, fit_positions: np.ndarray | None = None) -> dict[str, Any]:
    """Clean, encode and scale the feature matrix.

    The one-hot encoder and the standard scaler are fitted on ``fit_positions``
    only, so a train/test split never leaks test rows into the transformers.
    Every row is then transformed with those fitted transformers.
    """
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"The dataset must include a '{TARGET_COLUMN}' target column.")

    X = data.drop(TARGET_COLUMN, axis=1).copy()
    y = data[TARGET_COLUMN].astype(int)

    # No outlier capping here: the usage fields (seconds of use, frequency, SMS) are
    # heavy-tailed, and pulling everything beyond 1.5 IQR back to the median would
    # erase the signal those fields carry. The scaler handles the linear models.

    string_cols = X.select_dtypes(include="object").columns.tolist()
    numeric_cols = [col for col in X.columns if col not in string_cols]
    numeric_df = X.drop(columns=string_cols).reset_index(drop=True)

    rows = np.arange(len(X)) if fit_positions is None else np.asarray(fit_positions, dtype=int)

    if string_cols:
        try:
            encoder = OneHotEncoder(drop=None, sparse_output=False, dtype=int, handle_unknown="ignore")
        except TypeError:
            encoder = OneHotEncoder(drop=None, sparse=False, dtype=int, handle_unknown="ignore")
        encoder.fit(X[string_cols].iloc[rows])
        encoded_array = encoder.transform(X[string_cols])
        feature_names = encoder.get_feature_names_out(string_cols)
        encoded_df = pd.DataFrame(encoded_array, columns=feature_names, dtype=int)
        data_encoded = pd.concat([numeric_df, encoded_df], axis=1)
    else:
        encoder = None
        data_encoded = numeric_df

    scaler = StandardScaler()
    scaler.fit(data_encoded.iloc[rows])
    data_encoded_scaled = scaler.transform(data_encoded)

    return {
        "X_raw": X,
        "y": y,
        "string_cols": string_cols,
        "numeric_cols": numeric_cols,
        "encoded": data_encoded,
        "scaled": data_encoded_scaled,
        "scaler": scaler,
        "encoder": encoder,
        "feature_names": data_encoded.columns.tolist(),
    }


def _build_models(scale_pos_weight: float) -> dict[str, Any]:
    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric="logloss",
        )
    return models


def _evaluate_model(model: Any, X_train: np.ndarray, y_train: pd.Series, X_test: np.ndarray, y_test: pd.Series) -> tuple[dict[str, float], np.ndarray]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return (
        {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1 Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
        },
        confusion_matrix(y_test, y_pred),
    )


def _cv_pipeline(model: Any, string_cols: list[str], numeric_cols: list[str]) -> Any:
    """Encoder, scaler and SMOTE that are fitted inside every CV fold only."""
    transformers: list[tuple[str, Any, list[str]]] = []
    if string_cols:
        try:
            encoder = OneHotEncoder(drop=None, sparse_output=False, dtype=int, handle_unknown="ignore")
        except TypeError:
            encoder = OneHotEncoder(drop=None, sparse=False, dtype=int, handle_unknown="ignore")
        transformers.append(("categorical", encoder, string_cols))
    if numeric_cols:
        transformers.append(("numeric", StandardScaler(), numeric_cols))

    steps: list[tuple[str, Any]] = [("preprocess", ColumnTransformer(transformers, remainder="drop"))]
    if SMOTE is not None:
        from imblearn.pipeline import Pipeline as ImbalancedPipeline

        steps.append(("smote", SMOTE(random_state=42)))
        steps.append(("model", model))
        return ImbalancedPipeline(steps)
    steps.append(("model", model))
    return Pipeline(steps)


@st.cache_resource(show_spinner="Training churn intelligence models...")
def train_artifacts(path: str = str(DATA_PATH)) -> dict[str, Any]:
    raw_df = load_dataset(path)
    clean_df = clean_data(raw_df)
    y_all = clean_df[TARGET_COLUMN].astype(int)

    stratify = y_all.to_numpy() if y_all.nunique() > 1 and y_all.value_counts().min() >= 2 else None
    train_positions, test_positions = train_test_split(
        np.arange(len(clean_df)),
        test_size=0.2,
        stratify=stratify,
        random_state=42,
    )

    prepared = prepare_features(clean_df, fit_positions=train_positions)
    X = prepared["scaled"]
    y = prepared["y"]
    X_train, X_test = X[train_positions], X[test_positions]
    y_train, y_test = y.iloc[train_positions], y.iloc[test_positions]

    if SMOTE is not None and y_train.value_counts().min() >= 2:
        X_train_fit, y_train_fit = SMOTE(random_state=42).fit_resample(X_train, y_train)
    else:
        X_train_fit, y_train_fit = X_train, y_train

    positives = max(int((y_train == 1).sum()), 1)
    scale_pos_weight = max(int((y_train == 0).sum()), 1) / positives
    models = _build_models(scale_pos_weight)

    results: dict[str, dict[str, float]] = {}
    cms: dict[str, np.ndarray] = {}
    fitted_models: dict[str, Any] = {}

    for name, model in models.items():
        metrics, cm = _evaluate_model(model, X_train_fit, y_train_fit, X_test, y_test)
        results[name] = metrics
        cms[name] = cm
        fitted_models[name] = model

    results_df = pd.DataFrame(results).T.sort_values(by="ROC-AUC", ascending=False)

    majority_class = int(y_test.mode().iloc[0])
    baseline = {
        "label": f"Majority class (always predict {'churn' if majority_class == 1 else 'no churn'})",
        "accuracy": float((y_test == majority_class).mean()),
        "roc_auc": 0.5,
        "n_test": int(len(y_test)),
        "positive_rate": float(y_test.mean()),
    }

    cv = StratifiedKFold(n_splits=min(5, int(y.value_counts().min())), shuffle=True, random_state=42)
    cv_results = {}
    if cv.n_splits >= 2:
        for name, model in _build_models(scale_pos_weight).items():
            pipeline = _cv_pipeline(model, prepared["string_cols"], prepared["numeric_cols"])
            cv_results[name] = cross_val_score(
                pipeline,
                prepared["X_raw"],
                y,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1,
            ).mean()
    else:
        cv_results = {name: results[name]["ROC-AUC"] for name in models}
    comparison_summary = pd.DataFrame(
        {
            "Test ROC-AUC": results_df["ROC-AUC"],
            "CV ROC-AUC": pd.Series(cv_results),
        }
    )
    comparison_summary["Combined_Score"] = (
        comparison_summary["Test ROC-AUC"] + comparison_summary["CV ROC-AUC"]
    ) / 2
    comparison_summary["Gap"] = (
        comparison_summary["Test ROC-AUC"] - comparison_summary["CV ROC-AUC"]
    ).abs()
    comparison_summary["Test Accuracy"] = results_df["Accuracy"]
    comparison_summary["vs majority baseline"] = (
        comparison_summary["Test Accuracy"] - baseline["accuracy"]
    )
    comparison_summary = comparison_summary.sort_values(by="Combined_Score", ascending=False)

    best_model_name = comparison_summary.index[0]
    best_model = fitted_models[best_model_name]
    churn_prob = best_model.predict_proba(X)[:, 1]
    similarity_matrix = cosine_similarity(X)

    customer_profiles = prepared["encoded"].copy()
    customer_profiles["churn_probability"] = churn_prob
    customer_profiles["high_risk"] = (churn_prob >= 0.5).astype(int)
    customer_profiles = _add_segments(customer_profiles, clean_df, X)

    MODEL_DIR.mkdir(exist_ok=True)
    dump_artifact(best_model, MODEL_DIR / "trained_model.pkl")
    dump_artifact(prepared["scaler"], MODEL_DIR / "scaler.pkl")
    dump_artifact(similarity_matrix, MODEL_DIR / "similarity_matrix.pkl")

    return {
        "raw": raw_df,
        "clean": clean_df,
        "prepared": prepared,
        "models": fitted_models,
        "best_model_name": best_model_name,
        "best_model": best_model,
        "results_df": results_df,
        "comparison_summary": comparison_summary,
        "confusion_matrices": cms,
        "baseline": baseline,
        "customer_profiles": customer_profiles,
        "similarity_matrix": similarity_matrix,
    }


def _add_segments(customer_profiles: pd.DataFrame, clean_df: pd.DataFrame, X_scaled: np.ndarray) -> pd.DataFrame:
    from sklearn.cluster import KMeans

    n_clusters = min(4, max(2, len(customer_profiles) // 25))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    customer_profiles["segment"] = kmeans.fit_predict(X_scaled)

    data_seg = clean_df.copy()
    data_seg["segment"] = customer_profiles["segment"].values
    data_seg["churn_probability"] = customer_profiles["churn_probability"].values

    segment_profiles = data_seg.groupby("segment")["churn_probability"].mean().sort_values(ascending=False)
    ordered_labels = ["Critical Risk", "High Risk", "Moderate Risk", "Low Risk"]
    label_map = {
        segment: ordered_labels[min(position, len(ordered_labels) - 1)]
        for position, segment in enumerate(segment_profiles.index.tolist())
    }
    customer_profiles["segment_label"] = customer_profiles["segment"].map(label_map)
    return customer_profiles


def dump_artifact(obj: Any, path: Path) -> None:
    if joblib is not None:
        joblib.dump(obj, path)
        return
    with path.open("wb") as file:
        pickle.dump(obj, file)


def encode_prediction_input(input_df: pd.DataFrame, artifacts: dict[str, Any]) -> pd.DataFrame:
    prepared = artifacts["prepared"]
    clean_input = clean_data(input_df)
    X = clean_input.drop(columns=[TARGET_COLUMN], errors="ignore")

    for col in prepared["X_raw"].columns:
        if col not in X.columns:
            X[col] = np.nan
    X = X[prepared["X_raw"].columns]

    numeric_cols = X.select_dtypes(include=np.number).columns
    for col in numeric_cols:
        X[col] = X[col].fillna(prepared["X_raw"][col].median())

    string_cols = prepared["string_cols"]
    for col in string_cols:
        X[col] = X[col].fillna(str(prepared["X_raw"][col].mode()[0]))

    numeric_df = X.drop(columns=string_cols).reset_index(drop=True)
    if string_cols and prepared["encoder"] is not None:
        encoded = prepared["encoder"].transform(X[string_cols])
        encoded_df = pd.DataFrame(encoded, columns=prepared["encoder"].get_feature_names_out(string_cols))
        final = pd.concat([numeric_df, encoded_df], axis=1)
    else:
        final = numeric_df

    final = final.reindex(columns=prepared["feature_names"], fill_value=0)
    scaled = prepared["scaler"].transform(final)
    return pd.DataFrame(scaled, columns=prepared["feature_names"])


def predict_customer(input_df: pd.DataFrame, artifacts: dict[str, Any]) -> tuple[float, int]:
    encoded = encode_prediction_input(input_df, artifacts)
    probability = float(artifacts["best_model"].predict_proba(encoded)[:, 1][0])
    return probability, int(probability >= 0.5)


def risk_label(probability: float) -> str:
    if probability >= 0.75:
        return "Critical Risk"
    if probability >= 0.5:
        return "High Risk"
    if probability >= 0.25:
        return "Moderate Risk"
    return "Low Risk"


def get_similar_customers(customer_idx: int, artifacts: dict[str, Any], top_n: int = 5) -> pd.DataFrame:
    similarity = artifacts["similarity_matrix"]
    scores = similarity[customer_idx]
    similar_indices = scores.argsort()[::-1]
    similar_indices = similar_indices[similar_indices != customer_idx][:top_n]
    profiles = artifacts["customer_profiles"].iloc[similar_indices][
        ["churn_probability", "high_risk", "segment_label"]
    ].copy()
    profiles.insert(0, "customer_index", similar_indices)
    profiles.insert(1, "similarity_score", scores[similar_indices].round(4))
    return profiles.reset_index(drop=True)


def kpi_card(label: str, value: str, delta: str | None = None, tone: str = "cyan") -> None:
    delta_html = f"<span>{delta}</span>" if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card kpi-{tone}">
            <p>{label}</p>
            <h2>{value}</h2>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(eyebrow: str, title: str, body: str = "") -> None:
    st.markdown(
        f"""
        <div class="section-heading">
            <span>{eyebrow}</span>
            <h1>{title}</h1>
            <p>{body}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def dark_template() -> str:
    return "plotly_dark"


def make_gauge(probability: float) -> go.Figure:
    label = risk_label(probability)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 38}},
            title={"text": f"{label}", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": RISK_COLORS[label]},
                "bgcolor": "rgba(255,255,255,0.08)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 25], "color": "rgba(53,208,186,0.25)"},
                    {"range": [25, 50], "color": "rgba(255,209,102,0.25)"},
                    {"range": [50, 75], "color": "rgba(255,159,67,0.28)"},
                    {"range": [75, 100], "color": "rgba(255,71,126,0.28)"},
                ],
            },
        )
    )
    fig.update_layout(template=dark_template(), paper_bgcolor="rgba(0,0,0,0)", height=330, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def report_download(probability: float, input_data: dict[str, Any]) -> bytes:
    label = risk_label(probability)
    buffer = io.StringIO()
    buffer.write("ChurnIQ Prediction Report\n")
    buffer.write("=========================\n\n")
    buffer.write(f"Churn probability: {probability:.1%}\n")
    buffer.write(f"Risk segment: {label}\n")
    buffer.write(f"Recommended strategy: {RETENTION_STRATEGIES[label]}\n\n")
    buffer.write("Input profile\n")
    for key, value in input_data.items():
        buffer.write(f"- {key}: {value}\n")
    return buffer.getvalue().encode("utf-8")


def safe_pct(value: float) -> str:
    return f"{value:.1%}"


def model_health_summary(artifacts: dict[str, Any]) -> list[str]:
    comparison = artifacts["comparison_summary"]
    if artifacts["best_model_name"] in comparison.index:
        summary = comparison.loc[artifacts["best_model_name"]]
    else:
        summary = comparison.iloc[0]
    baseline = artifacts["baseline"]
    best_accuracy = float(artifacts["results_df"].loc[artifacts["best_model_name"], "Accuracy"])
    return [
        f"Best production candidate: {artifacts['best_model_name']}",
        f"Combined ROC-AUC: {summary['Combined_Score']:.3f}",
        f"Generalization gap: {summary['Gap']:.3f}",
        f"{baseline['label']}: {baseline['accuracy']:.1%} accuracy on the {baseline['n_test']}-customer holdout",
        f"Best model accuracy {best_accuracy:.1%} ({best_accuracy - baseline['accuracy']:+.1%} vs baseline)",
    ]
