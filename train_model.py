from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)

EXPECTED = [
    "Administrative","Administrative_Duration","Informational","Informational_Duration",
    "ProductRelated","ProductRelated_Duration","BounceRates","ExitRates","PageValues",
    "SpecialDay","Month","OperatingSystems","Browser","Region","TrafficType","VisitorType",
    "Weekend","Revenue"
]

class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        eps = 1e-6
        X["Total_Duration"] = X["Administrative_Duration"] + X["Informational_Duration"] + X["ProductRelated_Duration"]
        X["Total_Pages"] = X["Administrative"] + X["Informational"] + X["ProductRelated"]
        X["Avg_Duration_Per_Page"] = X["Total_Duration"] / (X["Total_Pages"] + eps)
        X["Product_View_Share"] = X["ProductRelated"] / (X["Total_Pages"] + eps)
        X["Exit_Bounce_Gap"] = X["ExitRates"] - X["BounceRates"]
        X["PageValue_x_ProductDuration"] = X["PageValues"] * np.log1p(np.maximum(X["ProductRelated_Duration"], 0))
        X["High_Intent_Flag"] = ((X["PageValues"] > 0) & (X["ProductRelated"] > 10)).astype(int)
        return X

def generate_synthetic_data(n: int = 3000) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    months = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    visitors = ["Returning_Visitor", "New_Visitor", "Other"]
    df = pd.DataFrame({
        "Administrative": rng.integers(0, 8, n),
        "Administrative_Duration": rng.gamma(1.8, 25, n),
        "Informational": rng.integers(0, 5, n),
        "Informational_Duration": rng.gamma(1.2, 18, n),
        "ProductRelated": rng.integers(1, 80, n),
        "ProductRelated_Duration": rng.gamma(2.5, 45, n),
        "BounceRates": rng.uniform(0.0, 0.2, n),
        "ExitRates": rng.uniform(0.01, 0.3, n),
        "PageValues": rng.gamma(1.2, 8, n),
        "SpecialDay": rng.choice([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], n),
        "Month": rng.choice(months, n),
        "OperatingSystems": rng.integers(1, 9, n),
        "Browser": rng.integers(1, 14, n),
        "Region": rng.integers(1, 10, n),
        "TrafficType": rng.integers(1, 21, n),
        "VisitorType": rng.choice(visitors, n, p=[0.75, 0.2, 0.05]),
        "Weekend": rng.choice([True, False], n, p=[0.25, 0.75]),
    })
    score = (
        0.03 * df["ProductRelated"]
        + 0.004 * df["ProductRelated_Duration"]
        + 0.05 * df["PageValues"]
        - 3.0 * df["ExitRates"]
        - 2.5 * df["BounceRates"]
        + 0.3 * (df["VisitorType"] == "Returning_Visitor").astype(int)
        + 0.15 * df["Weekend"].astype(int)
        - 0.1 * df["SpecialDay"]
    )
    prob = 1 / (1 + np.exp(-(score - score.mean()) / (score.std() + 1e-6)))
    df["Revenue"] = (rng.random(n) < prob * 0.55).astype(int)
    return df

def load_dataset() -> pd.DataFrame:
    local = BASE_DIR / "online_shoppers_intention.csv"
    if local.exists():
        return pd.read_csv(local)
    print("Dataset not found locally. Using synthetic fallback dataset.")
    return generate_synthetic_data()

def metric_dict(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }

def main():
    df = load_dataset().copy()
    if df["Weekend"].dtype == object:
        df["Weekend"] = df["Weekend"].astype(str).str.upper().map({"TRUE": True, "FALSE": False}).fillna(False)
    if df["Revenue"].dtype == object:
        df["Revenue"] = df["Revenue"].astype(str).str.upper().map({"TRUE": 1, "FALSE": 0}).fillna(0)
    df["Revenue"] = df["Revenue"].astype(int)

    X = df.drop(columns=["Revenue"])
    y = df["Revenue"]

    categorical_cols = ["Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType", "Weekend"]
    all_fe_cols = FeatureEngineer().fit_transform(X).columns.tolist()
    numeric_cols_fe = [c for c in all_fe_cols if c not in categorical_cols]

    preprocessor = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols_fe),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols),
    ])

    model = ImbPipeline([
        ("feature_engineering", FeatureEngineer()),
        ("preprocessor", preprocessor),
        ("smote", SMOTE(random_state=42)),
        ("classifier", RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=1,
            max_features="sqrt",
            random_state=42,
            n_jobs=1,
            class_weight="balanced_subsample",
        )),
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1")
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = metric_dict(y_test, y_pred, y_prob)
    metrics["cv_f1_mean"] = float(cv_f1.mean())
    metrics["cv_f1_std"] = float(cv_f1.std())
    metrics["cv_auc_mean"] = float(cv_auc.mean())
    metrics["cv_auc_std"] = float(cv_auc.std())
    metrics["rows"] = int(len(df))

    joblib.dump(model, MODEL_DIR / "purchase_intent_model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (MODEL_DIR / "metadata.json").write_text(json.dumps({
        "target": "Revenue",
        "features": list(X.columns)
    }, indent=2), encoding="utf-8")

    print("Training complete.")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
