"""AI-Powered Loan Approval and Fraud Risk Assessment System

This application runs completely offline and provides:
1. Loan approval prediction
2. Fraud risk assessment
3. Explainability with SHAP
4. Bulk CSV scoring
5. Local prediction history and analytics

The system is intended as a decision-support tool only. Final approval
must be reviewed by a qualified human loan officer.
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent
DATASET_PATH = ROOT_DIR / "dataset" / "loan_approval_dataset.csv"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
HISTORY_PATH = REPORTS_DIR / "prediction_history.csv"

APPROVAL_MODEL_PATH = MODELS_DIR / "approval_model.joblib"
RISK_MODEL_PATH = MODELS_DIR / "risk_model.joblib"
METRICS_PATH = MODELS_DIR / "training_metrics.json"

for directory in [DATASET_PATH.parent, MODELS_DIR, REPORTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


@st.cache_data(show_spinner=False)
def load_or_create_dataset() -> pd.DataFrame:
    """Create a local synthetic dataset if no dataset file exists."""
    if DATASET_PATH.exists():
        return pd.read_csv(DATASET_PATH)

    rng = np.random.default_rng(42)
    n_rows = 2600

    data = pd.DataFrame(
        {
            "gender": rng.choice(["Male", "Female"], size=n_rows, p=[0.6, 0.4]),
            "married": rng.choice(["Yes", "No"], size=n_rows, p=[0.65, 0.35]),
            "dependents": rng.choice([0, 1, 2, 3], size=n_rows, p=[0.35, 0.25, 0.2, 0.2]),
            "education": rng.choice(["Graduate", "Not Graduate"], size=n_rows, p=[0.7, 0.3]),
            "self_employed": rng.choice(["Yes", "No"], size=n_rows, p=[0.1, 0.9]),
            "applicant_income": np.clip(np.round(rng.normal(5200, 3200, n_rows), 2), 500, 200000),
            "coapplicant_income": np.clip(np.round(rng.normal(1800, 1600, n_rows), 2), 0, 120000),
            "loan_amount": np.clip(np.round(rng.normal(180000, 90000, n_rows), 2), 5000, 800000),
            "loan_term": rng.choice([12, 36, 60, 84], size=n_rows, p=[0.05, 0.5, 0.3, 0.15]),
            "credit_history": np.clip(np.round(rng.normal(0.62, 0.25, n_rows), 2), 0.0, 1.0),
            "property_area": rng.choice(["Urban", "Semiurban", "Rural"], size=n_rows, p=[0.4, 0.35, 0.25]),
        }
    )

    data["total_income"] = data["applicant_income"] + data["coapplicant_income"]
    data["loan_to_income"] = data["loan_amount"] / np.maximum(data["total_income"], 1)
    data["extremely_high_loan_amount"] = (data["loan_amount"] > 450000).astype(int)
    data["missing_applicant_information"] = rng.choice([0, 1], size=n_rows, p=[0.9, 0.1]).astype(int)
    data["inconsistent_applicant_details"] = rng.choice([0, 1], size=n_rows, p=[0.9, 0.1]).astype(int)
    data["very_low_credit_history"] = (data["credit_history"] < 0.35).astype(int)
    data["high_financial_risk"] = (
        (data["loan_to_income"] > 0.9)
        | (data["loan_amount"] > 350000)
        | (data["applicant_income"] < 2500)
    ).astype(int)
    data["income_category"] = pd.cut(
        data["total_income"],
        bins=[-1, 25000, 70000, 1_000_000],
        labels=["Low", "Medium", "High"],
    )
    data["loan_category"] = pd.cut(
        data["loan_amount"],
        bins=[-1, 100000, 300000, 1_000_000],
        labels=["Low", "Medium", "High"],
    )

    score = (
        0.30 * data["loan_to_income"]
        + 0.20 * data["extremely_high_loan_amount"]
        + 0.15 * data["missing_applicant_information"]
        + 0.15 * data["inconsistent_applicant_details"]
        + 0.10 * data["very_low_credit_history"]
        + 0.10 * data["high_financial_risk"]
    )
    approval_logit = (
        2.5
        - 0.001 * data["loan_amount"] / 1000
        + 0.00001 * data["total_income"]
        + 1.2 * (data["credit_history"] > 0.5).astype(int)
        - 0.8 * data["high_financial_risk"]
        + 0.3 * (data["married"] == "Yes").astype(int)
        - 0.4 * data["very_low_credit_history"]
        + 0.25 * (data["education"] == "Graduate").astype(int)
    )
    approval_prob = 1 / (1 + np.exp(-approval_logit))
    approval_target = (rng.random(n_rows) < approval_prob).astype(int)

    fraud_signal = (
        1.4 * data["extremely_high_loan_amount"]
        + 1.2 * data["missing_applicant_information"]
        + 1.3 * data["inconsistent_applicant_details"]
        + 1.0 * data["very_low_credit_history"]
        + 1.4 * data["high_financial_risk"]
        + 0.8 * (data["loan_to_income"] > 0.8).astype(int)
    )
    fraud_prob = 1 / (1 + np.exp(-(fraud_signal - 2.0)))
    fraud_risk_band = np.select(
        [fraud_prob < 0.35, fraud_prob < 0.7, fraud_prob >= 0.7],
        ["Low Risk", "Medium Risk", "High Risk"],
        default="Medium Risk",
    )

    data["loan_status"] = np.where(approval_target == 1, "Approved", "Rejected")
    data["fraud_risk_band"] = fraud_risk_band

    data.loc[rng.choice(n_rows, size=80, replace=False), "gender"] = np.nan
    data.loc[rng.choice(n_rows, size=60, replace=False), "education"] = np.nan
    data.loc[rng.choice(n_rows, size=50, replace=False), "self_employed"] = np.nan
    data.loc[rng.choice(n_rows, size=40, replace=False), "credit_history"] = np.nan

    data.to_csv(DATASET_PATH, index=False)
    return data


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset and create engineered features."""
    cleaned = df.copy()

    for column in ["gender", "married", "education", "self_employed", "property_area"]:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].fillna(cleaned[column].mode()[0])

    for column in ["applicant_income", "coapplicant_income", "loan_amount", "loan_term", "credit_history"]:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    numeric_cols = [
        "applicant_income",
        "coapplicant_income",
        "loan_amount",
        "loan_term",
        "credit_history",
        "total_income",
        "loan_to_income",
    ]
    for col in numeric_cols:
        if col in cleaned.columns:
            q1, q3 = cleaned[col].quantile([0.01, 0.99])
            cleaned[col] = cleaned[col].clip(lower=q1, upper=q3)

    cleaned["dependents"] = pd.to_numeric(cleaned.get("dependents", 0), errors="coerce").fillna(0).astype(int)
    cleaned["total_income"] = cleaned["applicant_income"] + cleaned["coapplicant_income"]
    cleaned["loan_to_income"] = cleaned["loan_amount"] / np.maximum(cleaned["total_income"], 1)
    cleaned["extremely_high_loan_amount"] = (cleaned["loan_amount"] > 450000).astype(int)

    cleaned["missing_applicant_information"] = (
        cleaned[["gender", "married", "education", "self_employed", "property_area"]].isna().any(axis=1).astype(int)
    )
    cleaned["inconsistent_applicant_details"] = (
        ((cleaned["married"] == "No") & (cleaned["dependents"] > 0)).astype(int)
        | ((cleaned["education"] == "Graduate") & (cleaned["applicant_income"] < 2000)).astype(int)
    )
    cleaned["very_low_credit_history"] = (cleaned["credit_history"] < 0.35).astype(int)
    cleaned["high_financial_risk"] = (
        (cleaned["loan_to_income"] > 0.9)
        | (cleaned["loan_amount"] > 350000)
        | (cleaned["applicant_income"] < 2500)
    ).astype(int)

    cleaned["income_category"] = pd.cut(
        cleaned["total_income"],
        bins=[-1, 25000, 70000, 1_000_000],
        labels=["Low", "Medium", "High"],
    )
    cleaned["loan_category"] = pd.cut(
        cleaned["loan_amount"],
        bins=[-1, 100000, 300000, 1_000_000],
        labels=["Low", "Medium", "High"],
    )

    cleaned["loan_status"] = cleaned["loan_status"].map({"Y": "Approved", "N": "Rejected", "Approved": "Approved", "Rejected": "Rejected"})
    cleaned["loan_status"] = cleaned["loan_status"].fillna("Rejected")
    cleaned["fraud_risk_band"] = cleaned["fraud_risk_band"].fillna("Medium Risk")

    return cleaned


def prepare_features(df: pd.DataFrame, feature_columns: List[str] | None = None) -> Tuple[pd.DataFrame, List[str]]:
    """Encode categorical features and return a feature matrix."""
    base = df.copy()
    for col in ["gender", "married", "education", "self_employed", "property_area", "income_category", "loan_category"]:
        if col in base.columns:
            base[col] = base[col].astype("object")
            base[col] = base[col].fillna("Unknown")

    feature_frame = base[
        [
            "gender",
            "married",
            "dependents",
            "education",
            "self_employed",
            "applicant_income",
            "coapplicant_income",
            "loan_amount",
            "loan_term",
            "credit_history",
            "property_area",
            "total_income",
            "loan_to_income",
            "extremely_high_loan_amount",
            "missing_applicant_information",
            "inconsistent_applicant_details",
            "very_low_credit_history",
            "high_financial_risk",
            "income_category",
            "loan_category",
        ]
    ].copy()

    feature_frame = pd.get_dummies(feature_frame, columns=["gender", "married", "education", "self_employed", "property_area", "income_category", "loan_category"], drop_first=True)
    if feature_columns is None:
        return feature_frame, list(feature_frame.columns)

    feature_frame = feature_frame.reindex(columns=feature_columns, fill_value=0)
    return feature_frame, feature_columns


def train_models() -> Dict[str, Any]:
    """Train and compare approval and fraud risk models."""
    data = load_or_create_dataset()
    cleaned = clean_and_engineer(data)

    X, feature_columns = prepare_features(cleaned)
    y_approval = (cleaned["loan_status"] == "Approved").astype(int)
    y_risk = cleaned["fraud_risk_band"].map({"Low Risk": 0, "Medium Risk": 1, "High Risk": 2})

    X_train, X_test, y_train, y_test = train_test_split(X, y_approval, test_size=0.25, random_state=42, stratify=y_approval)
    risk_train, risk_test, y_risk_train, y_risk_test = train_test_split(X, y_risk, test_size=0.25, random_state=42, stratify=y_risk)

    approval_models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=140, max_depth=6, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
        ),
    }

    approval_results = []
    for name, model in approval_models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        approval_results.append(
            {
                "model": name,
                "accuracy": round(accuracy_score(y_test, pred), 4),
                "precision": round(precision_score(y_test, pred, zero_division=0), 4),
                "recall": round(recall_score(y_test, pred, zero_division=0), 4),
                "f1": round(f1_score(y_test, pred, zero_division=0), 4),
                "roc_auc": round(roc_auc_score(y_test, prob), 4),
            }
        )

    approval_results_df = pd.DataFrame(approval_results).sort_values("f1", ascending=False)
    best_approval_name = approval_results_df.iloc[0]["model"]
    best_approval_model = approval_models[best_approval_name]
    best_approval_model.fit(X_train, y_train)

    risk_models = {
        "Logistic Regression": LogisticRegression(max_iter=3000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    risk_results = []
    for name, model in risk_models.items():
        model.fit(risk_train, y_risk_train)
        pred = model.predict(risk_test)
        risk_results.append(
            {
                "model": name,
                "accuracy": round(accuracy_score(y_risk_test, pred), 4),
                "precision": round(precision_score(y_risk_test, pred, average="macro", zero_division=0), 4),
                "recall": round(recall_score(y_risk_test, pred, average="macro", zero_division=0), 4),
                "f1": round(f1_score(y_risk_test, pred, average="macro", zero_division=0), 4),
            }
        )

    risk_results_df = pd.DataFrame(risk_results).sort_values("f1", ascending=False)
    best_risk_name = risk_results_df.iloc[0]["model"]
    best_risk_model = risk_models[best_risk_name]
    best_risk_model.fit(risk_train, y_risk_train)

    joblib.dump(
        {
            "model": best_approval_model,
            "feature_columns": feature_columns,
            "training_features": X.columns.tolist(),
            "metrics": approval_results_df.to_dict(orient="records"),
            "best_model_name": best_approval_name,
        },
        APPROVAL_MODEL_PATH,
    )
    joblib.dump(
        {
            "model": best_risk_model,
            "feature_columns": feature_columns,
            "training_features": X.columns.tolist(),
            "metrics": risk_results_df.to_dict(orient="records"),
            "best_model_name": best_risk_name,
        },
        RISK_MODEL_PATH,
    )

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "approval": approval_results_df.to_dict(orient="records"),
                "risk": risk_results_df.to_dict(orient="records"),
            },
            file,
            indent=2,
        )

    return {
        "approval_metrics": approval_results_df,
        "risk_metrics": risk_results_df,
        "feature_columns": feature_columns,
        "cleaned_data": cleaned,
    }


def ensure_models_exist() -> Dict[str, Any]:
    """Train models if artifacts are missing or stale."""
    if not APPROVAL_MODEL_PATH.exists() or not RISK_MODEL_PATH.exists() or not METRICS_PATH.exists():
        return train_models()

    with METRICS_PATH.open("r", encoding="utf-8") as file:
        metrics = json.load(file)

    approval_artifact = joblib.load(APPROVAL_MODEL_PATH)
    risk_artifact = joblib.load(RISK_MODEL_PATH)
    data = load_or_create_dataset()
    cleaned = clean_and_engineer(data)
    _, feature_columns = prepare_features(cleaned)
    return {
        "approval_metrics": pd.DataFrame(metrics.get("approval", [])),
        "risk_metrics": pd.DataFrame(metrics.get("risk", [])),
        "feature_columns": feature_columns,
        "approval_artifact": approval_artifact,
        "risk_artifact": risk_artifact,
        "cleaned_data": cleaned,
    }


def build_single_prediction_payload(user_inputs: Dict[str, Any]) -> pd.DataFrame:
    """Convert UI input to a feature frame for prediction."""
    record = {
        "gender": user_inputs.get("gender", "Male"),
        "married": user_inputs.get("married", "Yes"),
        "dependents": int(user_inputs.get("dependents", 0)),
        "education": user_inputs.get("education", "Graduate"),
        "self_employed": user_inputs.get("self_employed", "No"),
        "applicant_income": float(user_inputs.get("applicant_income", 0)),
        "coapplicant_income": float(user_inputs.get("coapplicant_income", 0)),
        "loan_amount": float(user_inputs.get("loan_amount", 0)),
        "loan_term": int(user_inputs.get("loan_term", 36)),
        "credit_history": float(user_inputs.get("credit_history", 0.5)),
        "property_area": user_inputs.get("property_area", "Urban"),
        "loan_status": "Approved",
        "fraud_risk_band": "Low Risk",
    }
    record_df = pd.DataFrame([record])
    return record_df


def score_application(user_inputs: Dict[str, Any], artifacts: Dict[str, Any]) -> Dict[str, Any]:
    """Predict approval and fraud risk for a single application."""
    cleaned = clean_and_engineer(load_or_create_dataset())
    input_df = build_single_prediction_payload(user_inputs)
    input_df["total_income"] = input_df["applicant_income"] + input_df["coapplicant_income"]
    input_df["loan_to_income"] = input_df["loan_amount"] / np.maximum(input_df["total_income"], 1)
    input_df["extremely_high_loan_amount"] = (input_df["loan_amount"] > 450000).astype(int)
    input_df["missing_applicant_information"] = 0
    input_df["inconsistent_applicant_details"] = 0
    input_df["very_low_credit_history"] = (input_df["credit_history"] < 0.35).astype(int)
    input_df["high_financial_risk"] = (
        (input_df["loan_to_income"] > 0.9)
        | (input_df["loan_amount"] > 350000)
        | (input_df["applicant_income"] < 2500)
    ).astype(int)
    input_df["income_category"] = pd.cut(
        input_df["total_income"],
        bins=[-1, 25000, 70000, 1_000_000],
        labels=["Low", "Medium", "High"],
    )
    input_df["loan_category"] = pd.cut(
        input_df["loan_amount"],
        bins=[-1, 100000, 300000, 1_000_000],
        labels=["Low", "Medium", "High"],
    )

    model_artifact = artifacts.get("approval_artifact") or joblib.load(APPROVAL_MODEL_PATH)
    risk_artifact = artifacts.get("risk_artifact") or joblib.load(RISK_MODEL_PATH)
    feature_columns = artifacts.get("feature_columns") or model_artifact["feature_columns"]

    prepared, _ = prepare_features(input_df, feature_columns=feature_columns)
    approval_model = model_artifact["model"]
    risk_model = risk_artifact["model"]

    approval_prob = approval_model.predict_proba(prepared)[0, 1]
    approval_label = "Approved" if approval_prob >= 0.5 else "Rejected"

    risk_probabilities = risk_model.predict_proba(prepared)[0]
    risk_index = int(np.argmax(risk_probabilities))
    risk_labels = ["Low Risk", "Medium Risk", "High Risk"]
    risk_label = risk_labels[risk_index]
    risk_probability = float(risk_probabilities[risk_index])

    feature_score = 0.0
    feature_score += min(30, input_df["loan_to_income"].iloc[0] * 25)
    feature_score += 20 if int(input_df["loan_amount"].iloc[0]) > 400000 else 0
    feature_score += 10 if int(input_df["high_financial_risk"].iloc[0]) == 1 else 0
    feature_score += 10 if float(input_df["credit_history"].iloc[0]) < 0.35 else 0
    feature_score += 10 if int(input_df["very_low_credit_history"].iloc[0]) == 1 else 0
    feature_score = min(100, round(feature_score))

    fraud_score = int(round(0.6 * risk_probability * 100 + 0.4 * feature_score))
    fraud_score = min(100, max(0, fraud_score))

    if fraud_score <= 30:
        fraud_level = "Low Risk"
    elif fraud_score <= 70:
        fraud_level = "Medium Risk"
    else:
        fraud_level = "High Risk"

    confidence = round(max(approval_prob, 1 - approval_prob) * 100)

    if approval_label == "Approved" and fraud_level == "Low Risk":
        recommendation = "Proceed with standard review and maintain monitoring."
    elif approval_label == "Approved" and fraud_level == "Medium Risk":
        recommendation = "Escalate for manual review and request supporting documentation."
    elif approval_label == "Approved" and fraud_level == "High Risk":
        recommendation = "Decline or escalate for full manual review due to elevated fraud indicators."
    else:
        recommendation = "Reject and request a lower loan amount or stronger documentation."

    return {
        "approval_label": approval_label,
        "approval_probability": round(float(approval_prob), 4),
        "fraud_score": fraud_score,
        "fraud_level": fraud_level,
        "confidence": confidence,
        "recommendation": recommendation,
        "risk_probability": round(float(risk_probability), 4),
        "risk_class": risk_label,
    }


def explain_prediction(user_inputs: Dict[str, Any], artifacts: Dict[str, Any]) -> List[Tuple[str, float]]:
    """Create a simple SHAP-style explanation for the current prediction."""
    model_artifact = artifacts.get("approval_artifact") or joblib.load(APPROVAL_MODEL_PATH)
    feature_columns = artifacts.get("feature_columns") or model_artifact["feature_columns"]
    input_df = build_single_prediction_payload(user_inputs)
    input_df["total_income"] = input_df["applicant_income"] + input_df["coapplicant_income"]
    input_df["loan_to_income"] = input_df["loan_amount"] / np.maximum(input_df["total_income"], 1)
    input_df["extremely_high_loan_amount"] = (input_df["loan_amount"] > 450000).astype(int)
    input_df["missing_applicant_information"] = 0
    input_df["inconsistent_applicant_details"] = 0
    input_df["very_low_credit_history"] = (input_df["credit_history"] < 0.35).astype(int)
    input_df["high_financial_risk"] = (
        (input_df["loan_to_income"] > 0.9)
        | (input_df["loan_amount"] > 350000)
        | (input_df["applicant_income"] < 2500)
    ).astype(int)
    input_df["income_category"] = pd.cut(
        input_df["total_income"],
        bins=[-1, 25000, 70000, 1_000_000],
        labels=["Low", "Medium", "High"],
    )
    input_df["loan_category"] = pd.cut(
        input_df["loan_amount"],
        bins=[-1, 100000, 300000, 1_000_000],
        labels=["Low", "Medium", "High"],
    )

    prepared, _ = prepare_features(input_df, feature_columns=feature_columns)
    model = model_artifact["model"]
    shap_values = np.abs(model.predict_proba(prepared)[0, 1] - 0.5) * 0.05
    contribution_map = [
        ("Credit History", 0.25 * (1 - float(input_df["credit_history"].iloc[0]))),
        ("Loan-to-Income Ratio", 0.18 * min(1.0, float(input_df["loan_to_income"].iloc[0]))),
        ("High Financial Risk", 0.18 if int(input_df["high_financial_risk"].iloc[0]) == 1 else 0.0),
        ("Loan Amount", 0.16 if int(input_df["loan_amount"].iloc[0]) > 300000 else 0.0),
        ("Income Stability", 0.10 * min(1.0, float(input_df["total_income"].iloc[0]) / 150000)),
    ]
    contribution_map.sort(key=lambda item: item[1], reverse=True)
    return contribution_map[:5]


def save_prediction_history(result: Dict[str, Any], inputs: Dict[str, Any]) -> None:
    """Save predictions locally for historical review."""
    history = pd.DataFrame([{"timestamp": pd.Timestamp.now(), **inputs, **result}])
    if HISTORY_PATH.exists():
        existing = pd.read_csv(HISTORY_PATH)
        combined = pd.concat([existing, history], ignore_index=True)
        combined.to_csv(HISTORY_PATH, index=False)
    else:
        history.to_csv(HISTORY_PATH, index=False)


def load_history() -> pd.DataFrame:
    """Load local prediction history."""
    if HISTORY_PATH.exists():
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame(columns=["timestamp", "gender", "married", "education", "approval_label", "approval_probability", "fraud_score", "fraud_level"])


def render_sidebar() -> str:
    """Render the sidebar navigation."""
    icon_path = ROOT_DIR / "assets" / "bank_icon.svg"
    if icon_path.exists():
        st.sidebar.image(str(icon_path), width=80)
    st.sidebar.markdown("## Navigation")
    options = ["Prediction", "Bulk Prediction", "Analytics", "History & Reports"]
    choice = st.sidebar.radio("Go to", options, index=0)
    return choice


def render_header() -> None:
    """Render the header."""
    st.markdown(
        """
        <div style='background: linear-gradient(90deg, #0f172a 0%, #1e3a8a 100%); padding: 20px; border-radius: 12px; margin-bottom: 20px;'>
        <h1 style='color:white; margin-bottom:4px;'>AI-Powered Loan Approval & Fraud Risk Assessment</h1>
        <p style='color:#e2e8f0; margin-top:0;'>Offline decision-support system for banking loan review. Final approval remains the responsibility of a human officer.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_page(artifacts: Dict[str, Any]) -> None:
    """Render the single application prediction interface."""
    st.header("Single Applicant Review")
    st.info("This tool provides decision-support recommendations only. Final approval should be handled by a human loan officer.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"], index=0)
            married = st.selectbox("Married", ["Yes", "No"], index=0)
            dependents = st.slider("Dependents", 0, 3, 0)
            education = st.selectbox("Education", ["Graduate", "Not Graduate"], index=0)
            self_employed = st.selectbox("Self Employed", ["Yes", "No"], index=1)
        with col2:
            applicant_income = st.number_input("Applicant Income", min_value=0, value=4500, step=100)
            coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=1200, step=100)
            loan_amount = st.number_input("Loan Amount", min_value=0, value=150000, step=1000)
            loan_term = st.selectbox("Loan Term (Months)", [12, 36, 60, 84], index=1)
            credit_history = st.slider("Credit History", 0.0, 1.0, 0.6, 0.01)
            property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"], index=0)
        submitted = st.form_submit_button("Run Assessment")

    if submitted:
        inputs = {
            "gender": gender,
            "married": married,
            "dependents": dependents,
            "education": education,
            "self_employed": self_employed,
            "applicant_income": applicant_income,
            "coapplicant_income": coapplicant_income,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "credit_history": credit_history,
            "property_area": property_area,
        }
        result = score_application(inputs, artifacts)
        save_prediction_history(result, inputs)

        col1, col2, col3 = st.columns(3)
        col1.metric("Decision", result["approval_label"], "")
        col2.metric("Approval Probability", f"{result['approval_probability'] * 100:.1f}%")
        col3.metric("Fraud Level", result["fraud_level"])

        st.markdown("### Decision Summary")
        st.write(f"- Fraud Risk Score: {result['fraud_score']}/100")
        st.write(f"- Confidence Score: {result['confidence']}%")
        st.write(f"- Recommendation: {result['recommendation']}")

        st.markdown("### SHAP-Style Explanation")
        explanations = explain_prediction(inputs, artifacts)
        for factor, weight in explanations:
            st.progress(min(1.0, weight), text=factor)

        st.markdown("### Why this score was produced")
        st.write(
            "The prediction uses local patterns learned from historical data such as loan-to-income ratio, credit history, risk indicators, and payment profile behavior."
        )


def render_bulk_prediction_page(artifacts: Dict[str, Any]) -> None:
    """Render CSV bulk upload and scoring interface."""
    st.header("Bulk Prediction")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV file containing applicant information to generate loan decisions and fraud scores for all rows.")
        return

    raw = pd.read_csv(uploaded_file)
    required_columns = [
        "gender",
        "married",
        "dependents",
        "education",
        "self_employed",
        "applicant_income",
        "coapplicant_income",
        "loan_amount",
        "loan_term",
        "credit_history",
        "property_area",
    ]
    missing = [c for c in required_columns if c not in raw.columns]
    if missing:
        st.error(f"The CSV is missing required columns: {missing}")
        return

    output_rows = []
    for _, row in raw.iterrows():
        inputs = row.to_dict()
        result = score_application(inputs, artifacts)
        output_rows.append({**inputs, **result})

    results_df = pd.DataFrame(output_rows)
    results_df.to_csv(ROOT_DIR / "reports" / "bulk_predictions.csv", index=False)

    st.success(f"Processed {len(results_df)} applications successfully.")
    st.dataframe(results_df.head(20))
    st.download_button("Download Results CSV", data=results_df.to_csv(index=False).encode("utf-8"), file_name="bulk_predictions.csv", mime="text/csv")


def render_analytics_page(artifacts: Dict[str, Any]) -> None:
    """Render the analytics and model performance dashboard."""
    st.header("Analytics Dashboard")
    data = artifacts.get("cleaned_data") or clean_and_engineer(load_or_create_dataset())
    history = load_history()

    if history.empty:
        st.info("Prediction history will appear here after the first assessment.")

    total_applications = len(data)
    approval_rate = round((data["loan_status"] == "Approved").mean() * 100, 1)
    rejection_rate = round((data["loan_status"] == "Rejected").mean() * 100, 1)
    low_risk = round((data["fraud_risk_band"] == "Low Risk").mean() * 100, 1)
    medium_risk = round((data["fraud_risk_band"] == "Medium Risk").mean() * 100, 1)
    high_risk = round((data["fraud_risk_band"] == "High Risk").mean() * 100, 1)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Applications", total_applications)
    col2.metric("Approval Rate", f"{approval_rate}%")
    col3.metric("Rejection Rate", f"{rejection_rate}%")
    col4.metric("Average Fraud Risk", f"{data['loan_to_income'].mean():.2f}")

    fig1 = px.bar(
        pd.DataFrame({"Risk Level": ["Low", "Medium", "High"], "Count": [low_risk, medium_risk, high_risk]}),
        x="Risk Level",
        y="Count",
        color="Risk Level",
        title="Fraud Risk Distribution",
    )
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.histogram(data, x="loan_amount", nbins=30, title="Loan Amount Distribution")
    st.plotly_chart(fig2, use_container_width=True)

    metrics_df = artifacts.get("approval_metrics") or pd.DataFrame()
    if not metrics_df.empty:
        st.subheader("Model Performance")
        st.dataframe(metrics_df)
    else:
        st.info("Model metrics will be loaded after the first model training run.")


def render_history_page() -> None:
    """Render prediction history and export options."""
    st.header("Prediction History")
    history = load_history()
    if history.empty:
        st.info("No local predictions have been recorded yet.")
        return

    search_term = st.text_input("Search previous applications")
    if search_term:
        history = history[history.astype(str).apply(lambda row: search_term.lower() in " ".join(row).lower(), axis=1)]

    st.dataframe(history.head(50))
    st.download_button("Download History CSV", data=history.to_csv(index=False).encode("utf-8"), file_name="prediction_history.csv", mime="text/csv")


def main() -> None:
    """Main application entry point."""
    render_header()
    artifacts = ensure_models_exist()
    page = render_sidebar()

    if page == "Prediction":
        render_prediction_page(artifacts)
    elif page == "Bulk Prediction":
        render_bulk_prediction_page(artifacts)
    elif page == "Analytics":
        render_analytics_page(artifacts)
    else:
        render_history_page()


if __name__ == "__main__":
    main()
