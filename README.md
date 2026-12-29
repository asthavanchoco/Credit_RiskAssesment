# Credit Risk Assessment ML System

An end-to-end, production-ready Machine Learning system that predicts whether a loan applicant represents a Low Risk or High Risk of default. Built with XGBoost, probability calibration, SHAP explainability, FastAPI, and a static frontend UI deployed on Render.

## Key Highlights

• Imbalanced Data Handling: Uses class weighting (scale_pos_weight) and stratified 5-fold cross-validation to prevent majority-class bias.
• Hyperparameter Tuning: Optimizes XGBoost parameters via RandomizedSearchCV over 150 iterations.
• Probability Calibration: Applies sigmoid calibration (CalibratedClassifierCV) so predicted probabilities accurately reflect real-world default risk.
• Threshold Optimization: Selects the optimal classification cutoff (~0.69) by maximizing the F1 score rather than relying on the default 0.50 threshold.
• Model Explainability (SHAP): Provides global feature importance (Summary Plot) and local applicant-level explanations (Waterfall Plot).
• Full-Stack Deployment: Wraps the trained pipeline in a FastAPI backend using lifespan model loading, serves a static HTML/CSS/JS frontend, and deploys to Render.

## Project Workflow (Step-by-Step)

1. Data Loading & EDA: Loads the 32,581-row credit risk dataset from Hugging Face and inspects data types, missing values, target imbalance, outliers, and feature correlations.
2. Data Validation & Cleaning: Removes duplicate records, filters unrealistic ages (< 18 or > 100), removes invalid employment lengths (> age or > 60), and validates positive income/loan amounts.
3. Preprocessing Pipelines: Uses ColumnTransformer and Pipeline to prevent data leakage—applying median imputation and standard scaling to numeric features for the baseline Logistic Regression model, and median/constant imputation with one-hot encoding for XGBoost.
4. Model Training & Cross-Validation: Evaluates a balanced Logistic Regression baseline against a class-weighted XGBoost classifier using 5-fold StratifiedKFold cross-validation.
5. Hyperparameter Tuning: Tunes n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight, and gamma using RandomizedSearchCV.
6. Probability Calibration & Threshold Tuning: Calibrates the tuned XGBoost estimator with CalibratedClassifierCV(method="sigmoid", cv=5) and computes the optimal decision threshold from the Precision-Recall curve.
7. SHAP Interpretability & Error Analysis: Generates global and local SHAP plots to inspect feature contributions and reviews False Positives and False Negatives.
8. Model Serialization: Exports the calibrated pipeline (credit_risk_model.pkl) and optimal threshold (best_threshold.pkl) via joblib.
9. FastAPI Backend & Frontend UI: Builds a /predict endpoint with Pydantic input validation (LoanApplication) and mounts static HTML, CSS, and JS files to serve the web interface.

## Project Structure

## Step-by-Step Setup & Local Execution


### Step 1: Clone the Repository

```bash
git clone  https://github.com/asthavanchoco/Credit_RiskAssesment.git
cd Credit-Risk-Assesment-using-SHAP
```

### Step 2: Create and Activate a Virtual Environment

• Windows
```bash
python -m venv venv
.\venv\Scripts\activate
```
• macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the FastAPI Server

Start the local development server using Uvicorn:
```bash
uvicorn main:app --reload
```

### Step 5: Test the Application

• Web UI: Open http://127.0.0.1:8000 in your browser to fill out an applicant profile and assess credit risk.
• Interactive API Docs: Open http://127.0.0 to test the POST /predict endpoint directly via Swagger UI.

## Deployment on Render (Step-by-Step)

1. Push your project files (including .pkl artifacts, requirements.txt, runtime.txt, and render.yaml) to a GitHub repository.
2. Log in to Render and create a New Web Service connected to your repository.
3. Set the Python version environment variable (PYTHON_VERSION = 3.12.4) if needed to match your local environment.
4. Set the start command to:
```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```
5. Click Deploy Web Service and wait for the build to go live.

## Tech Stack

• Machine Learning & Data: Python, NumPy, Pandas, Scikit-Learn, XGBoost, SciPy, Joblib
• Explainability & Visualization: SHAP, Matplotlib, Seaborn
• Backend & API: FastAPI, Uvicorn, Pydantic
• Frontend & Hosting: HTML5, CSS3, JavaScript, Render