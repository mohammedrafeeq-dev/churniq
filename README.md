# ChurnIQ

**Customer churn intelligence for prediction, analytics, and retention strategy.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_App-00B4D8?style=for-the-badge&logo=streamlit&logoColor=white)](https://churniq-ai.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-ML_Model-FF6600?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-Analytics-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

ChurnIQ is a polished Streamlit machine learning application that turns customer churn data into actionable business intelligence. It predicts churn risk, explains customer behavior, compares model performance, and recommends retention actions through a multi-page dashboard experience.

**Live app:** [https://churniq-ai.streamlit.app/](https://churniq-ai.streamlit.app/)

## Why It Matters

Customer churn is expensive, but raw model predictions are not enough. Teams need a clear way to understand who is at risk, why the risk exists, and what action to take next.

ChurnIQ combines predictive modeling, segmentation, visual analytics, and similarity-based recommendations into one decision-ready interface.

## Highlights

- **Churn prediction:** Estimate customer churn probability from behavioral, sales, and satisfaction signals.
- **Interactive dashboard:** Explore churn patterns, revenue behavior, satisfaction trends, and customer segments.
- **Model analytics:** Compare Logistic Regression, Random Forest, and XGBoost across key evaluation metrics.
- **Retention recommendations:** Find similar customers with cosine similarity and map risk groups to practical actions.
- **Business-ready UI:** Dark SaaS-style Streamlit interface with custom CSS, responsive cards, and Plotly visuals.
- **Deployment-ready structure:** Organized for Streamlit Community Cloud with `requirements.txt` and clear app entry point.

## App Pages

| Page | Purpose |
| --- | --- |
| **Home** | Executive overview with KPIs, model summary, and product positioning. |
| **Dashboard** | Churn distribution, customer segmentation, revenue trends, satisfaction behavior, and correlation analysis. |
| **Predict** | Guided single-customer churn prediction with probability gauge, risk label, and downloadable report. |
| **Recommendations** | Similar-customer discovery and retention strategy suggestions. |
| **Model Analytics** | Model comparison, cross-validation stability, confusion matrix, and feature importance insights. |

## Machine Learning Workflow

1. Load customer sales and marketing data.
2. Clean missing and invalid values in gender, age, satisfaction score, and total spent.
3. Engineer behavioral features such as `spend_per_visit` and `total_time_spent`.
4. Treat numerical outliers with IQR-based replacement.
5. Encode categorical fields and scale numerical features.
6. Balance churn classes with SMOTE.
7. Train and compare Logistic Regression, Random Forest, and XGBoost.
8. Evaluate models with Accuracy, Precision, Recall, F1 Score, ROC-AUC, CV ROC-AUC, and stability gap.
9. Build a cosine-similarity matrix for customer recommendations.
10. Segment customers with KMeans and assign retention strategy labels.

## Tech Stack

| Layer | Tools |
| --- | --- |
| App | Streamlit, custom CSS |
| Data | Pandas, NumPy |
| Machine Learning | Scikit-learn, Imbalanced-learn, XGBoost |
| Visualization | Plotly |
| Persistence | Joblib model artifacts |
| Deployment | Streamlit Community Cloud |

## Project Structure

```text
.
|-- app.py
|-- utils.py
|-- requirements.txt
|-- README.md
|-- .streamlit/
|   `-- config.toml
|-- assets/
|   |-- style.css
|   |-- logo.png
|   `-- background.png
|-- data/
|   `-- dataset.csv
|-- model/
|   |-- README.md
|   |-- trained_model.pkl
|   |-- scaler.pkl
|   `-- similarity_matrix.pkl
`-- pages/
    |-- Dashboard.py
    |-- Predict.py
    |-- Recommendations.py
    `-- Analytics.py
```

## Run Locally

Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

Start the Streamlit app:

```bash
streamlit run app.py
```

Open the local app:

```text
http://localhost:8501
```

If port `8501` is already in use:

```bash
streamlit run app.py --server.port 8502
```

## Dataset

The included `data/dataset.csv` is a demo dataset with the expected churn schema. To use your own data, replace that file while keeping the same filename.

The target column must be:

```text
churn
```

## Model Artifacts

Generated model files live in `model/`:

- `trained_model.pkl`
- `scaler.pkl`
- `similarity_matrix.pkl`

If the dataset changes, rerun the app so the model artifacts are regenerated from the latest data.

## Deployment

This project is ready for Streamlit Community Cloud.

1. Push the repository to GitHub.
2. Open [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Create a new app from this repository.
4. Select the target branch.
5. Set the app entry file to `app.py`.
6. Deploy.

## Repository Topics

```text
streamlit, machine-learning, churn-prediction, xgboost, plotly, customer-analytics, recommendation-system, data-science, dashboard
```

## License

This project is released under the MIT License.
