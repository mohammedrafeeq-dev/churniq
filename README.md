# ChurnIQ - Customer Churn Intelligence Platform

ChurnIQ is a professional Streamlit web application for customer churn prediction, model analytics, and retention recommendations. It transforms an Applied Machine Learning final project notebook into a polished, multi-page business intelligence product with a modern dark SaaS dashboard interface.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Churn_Model-FF6600?style=for-the-badge)
![Plotly](https://img.shields.io/badge/Plotly-Interactive_Analytics-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

## Overview

This project predicts customer churn, compares multiple machine learning models, explains customer risk segments, and recommends retention actions using similarity-based customer matching.

The app is designed to look and feel like an enterprise AI dashboard rather than a default Streamlit prototype.

## Key Features

- Modern dark dashboard UI with custom CSS, glass-style cards, gradients, and responsive layouts.
- Multi-page Streamlit app with Home, Dashboard, Prediction, Recommendations, and Model Analytics pages.
- End-to-end ML pipeline based on the original notebook logic.
- Customer churn prediction with probability gauge and downloadable prediction report.
- Interactive Plotly charts for churn distribution, segmentation, revenue behavior, correlations, and model performance.
- Model comparison across Logistic Regression, Random Forest, and XGBoost.
- SMOTE-based training balance for imbalanced churn classes.
- Cosine-similarity recommendation engine for similar customer discovery.
- KMeans segmentation with business-friendly retention strategy labels.
- Cached data/model loading for faster app interaction.
- Streamlit Cloud-ready project structure.

## Machine Learning Workflow

The app preserves the notebook's core logic:

1. Load customer sales and marketing data.
2. Drop customer metadata and low-signal marketing columns.
3. Clean missing and invalid values in gender, age, satisfaction score, and total spent.
4. Engineer:
   - `spend_per_visit`
   - `total_time_spent`
5. Handle numerical outliers with IQR replacement.
6. One-hot encode categorical fields.
7. Scale features with `StandardScaler`.
8. Train and evaluate:
   - Logistic Regression
   - Random Forest
   - XGBoost
9. Compare models with Accuracy, Precision, Recall, F1 Score, ROC-AUC, CV ROC-AUC, and stability gap.
10. Build a cosine-similarity matrix for recommendation matching.
11. Segment customers with KMeans and assign retention strategies.

## Project Structure

```text
.
├── app.py
├── utils.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── assets/
│   ├── style.css
│   ├── logo.png
│   └── background.png
├── data/
│   └── dataset.csv
├── model/
│   ├── README.md
│   ├── trained_model.pkl
│   ├── scaler.pkl
│   └── similarity_matrix.pkl
└── pages/
    ├── Dashboard.py
    ├── Predict.py
    ├── Recommendations.py
    └── Analytics.py
```

## Pages

### Home

Landing dashboard with a hero section, business KPIs, project overview cards, and a model score preview.

### Dashboard

Interactive analytics for churn behavior, predicted risk, customer segments, spend behavior, satisfaction, and correlation analysis.

### Predict

Premium prediction interface with validated inputs, churn probability gauge, confidence signal, risk classification, retention action, and downloadable report.

### Recommendations

Customer recommendation engine using cosine similarity, similar-customer cards, similarity score charts, segment filters, and strategy explanations.

### Model Analytics

Model observatory with performance comparison charts, cross-validation stability, confusion matrix, and feature importance analytics.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

If port `8501` is busy:

```bash
streamlit run app.py --server.port 8502
```

## Dataset

The included `data/dataset.csv` is a demo dataset with the expected customer churn schema. For real use, replace it with your original customer dataset and keep the filename as:

```text
data/dataset.csv
```

The target column must be:

```text
churn
```

## Model Artifacts

The app writes generated artifacts into `model/`:

- `trained_model.pkl`
- `scaler.pkl`
- `similarity_matrix.pkl`

These are created from the active dataset. If you replace the dataset, rerun the app so the artifacts reflect the new data.

## Streamlit Cloud Deployment

1. Push this repository to GitHub.
2. Go to [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Create a new app.
4. Select the repository and branch.
5. Set the entry file to:

```text
app.py
```

6. Deploy.

Streamlit Cloud will install dependencies from `requirements.txt`.

## Recommended Repository Details

Repository name:

```text
churniq-streamlit-ml-dashboard
```

Repository description:

```text
Enterprise-style Streamlit dashboard for customer churn prediction, XGBoost analytics, and cosine-similarity retention recommendations.
```

Suggested topics:

```text
streamlit, machine-learning, churn-prediction, xgboost, plotly, customer-analytics, recommendation-system, data-science, dashboard
```

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Plotly
- Custom CSS

## License

This project is released under the MIT License.
