# AI-Powered Loan Approval & Fraud Risk Assessment System

This project is an offline, production-style decision-support application for evaluating loan applications.

## Features
- Loan approval prediction
- Fraud risk classification (Low, Medium, High)
- Explainability using SHAP-style insights
- Bulk CSV prediction
- Local prediction history and reporting
- Fully offline and API-free

## Tech Stack
- Python
- pandas
- numpy
- scikit-learn
- XGBoost
- SHAP
- joblib
- plotly
- streamlit

## Local Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the app:
   ```bash
   streamlit run app.py
   ```

## Notes
This application provides decision-support recommendations only. Final loan approval should be confirmed by a human loan officer.
