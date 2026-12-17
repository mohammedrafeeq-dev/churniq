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

1. Load the 3,150-row Iranian Churn file and tidy the column names.
2. Map the coded fields (tariff plan, status) to readable labels.
3. Split 80/20, stratified on the target, `random_state=42`: 2,520 training rows, 630 held out.
4. Fit the one-hot encoder and the standard scaler on the training rows only, then transform both parts.
5. Apply SMOTE to the training rows only, so no synthetic row reaches the holdout.
6. Train and compare Logistic Regression, Random Forest and XGBoost with class weighting.
7. Evaluate on the holdout: accuracy, precision, recall, F1, ROC-AUC and confusion matrices.
8. Score the same three models with 5-fold stratified cross-validation that refits preprocessing and SMOTE inside every fold.
9. Compare every model against the majority-class baseline on the same holdout.
10. Rank by combined test and CV ROC-AUC, build a cosine-similarity matrix for customer recommendations, and segment customers with KMeans.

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

`data/dataset.csv` is the UCI Machine Learning Repository **Iranian Churn** dataset (ID 563): 3,150 customers of an Iranian telecom company, collected over 12 months, published under CC BY 4.0. 495 of them churned (15.7%). Thirteen input columns: call failures, complaints, subscription length, charge amount, seconds of use, frequency of use, frequency of SMS, distinct called numbers, age group, tariff plan, status, age and customer value. The target column is `Churn`.

Source: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset

Two coded fields are mapped to words before modelling: `Tariff Plan` 1/2 to pay as you go / contractual, and `Status` 1/2 to active / inactive. Nothing is imputed, because the published file has no missing values, and no outliers are capped: the usage fields are heavy-tailed, and pulling everything past 1.5 IQR back to the median would erase the signal they carry.

To use your own data, replace the file with the same columns and target.

## Results

Measured on the 630-customer holdout (99 churners), from the app's own training run on the committed file, with preprocessing and SMOTE fitted on the training rows only:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 0.9635 | 0.8333 | 0.9596 | 0.8920 | 0.9911 | 0.9876 |
| Random Forest | 0.9540 | 0.7966 | 0.9495 | 0.8664 | 0.9853 | 0.9850 |
| Logistic Regression | 0.8381 | 0.4913 | 0.8586 | 0.6250 | 0.9247 | 0.9336 |
| Majority class (always "no churn") | 0.8429 | 0.000 | 0.000 | 0.000 | 0.500 | — |

XGBoost catches 95 of the 99 churners and raises 19 false alarms (confusion matrix `[[512, 19], [4, 95]]`, rows actual non-churn/churn). The majority-class baseline gets 84.3% accuracy by never predicting churn, so accuracy alone is not evidence: XGBoost is 12.1 points above it, and logistic regression sits 0.5 points *below* it while catching 86% of churners. That is why the page leads with ROC-AUC and recall and shows the baseline next to every model.

The split is 80/20, stratified, `random_state=42`; cross-validation is 5-fold stratified and refits the encoder, scaler and SMOTE inside each fold. The run is deterministic, so these numbers reproduce on every start.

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
