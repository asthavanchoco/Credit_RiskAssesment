# Explainable Credit Risk Assessment using SHAP

An end-to-end machine learning web application for predicting loan default risk and explaining individual credit decisions using **SHAP (SHapley Additive exPlanations)**.

## Overview
Financial lending models often operate as black boxes, making it difficult to understand why a specific borrower is approved or flagged for default risk. This project builds an interpretable credit risk scoring pipeline—comparing a balanced **Logistic Regression** baseline against a tuned **XGBoost** classifier—paired with decision threshold optimization (`best_threshold.pkl`) and a web interface (`main.py` + `static/`) for real-time risk assessment.

## Dataset Features
The model is trained on `credit_risk_dataset.csv`, which evaluates 11 borrower and loan attributes to predict default status (`loan_status`):
- **Applicant Profile:** `person_age`, `person_income`, `person_home_ownership`, `person_emp_length`
- **Loan Details:** `loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`
- **Credit Bureau History:** `cb_person_default_on_file`, `cb_person_cred_hist_length`

## Machine Learning Pipeline (`Credit_Risk.ipynb`)
1. **Exploratory Data Analysis & Validation:** Analyzed feature distributions, default rates, and handled data anomalies and outliers.
2. **Preprocessing Pipelines:** Built automated `ColumnTransformer` pipelines using median imputation and `StandardScaler` for numerical features alongside constant-value imputation and `OneHotEncoder` for categorical variables.
3. **Class Imbalance & Validation:** Applied class weighting (`class_weight="balanced"` / `scale_pos_weight`) and **Stratified Cross-Validation** to evaluate models reliably.
4. **Model Training & Threshold Tuning:** Benchmarked Logistic Regression against hyperparameter-tuned **XGBoost**, then calibrated the probability cutoff (`best_threshold.pkl`) to optimize precision-recall trade-offs.
5. **SHAP Explainability:** Used SHAP values to surface both global feature importance and per-applicant risk drivers.

## Project Structure
```text
Credit_RiskAssesment/
├── Credit_Risk.ipynb          # Full EDA, preprocessing, model benchmarking & SHAP analysis
├── credit_risk_dataset.csv    # Loan applicant dataset
├── credit_risk_model.pkl      # Serialized best-performing classification model
├── best_threshold.pkl         # Optimized classification probability threshold
├── main.py                    # Backend web server and prediction API
├── static/                    # Frontend HTML/CSS/JS assets
├── requirements.txt           # Python dependencies
├── runtime.txt                # Python runtime version
└── render.yaml                # Render cloud deployment configuration
