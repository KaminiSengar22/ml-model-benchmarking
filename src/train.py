"""
train.py
--------
Phase 4 + 6 : Train 6 ML models, benchmark metrics, log everything to MLflow.
"""

import time
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from preprocess import load_data, clean_data, encode_target, split_and_scale

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM":                 SVC(kernel="rbf", random_state=42),
    "XGBoost":             XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42, verbosity=0),
    "KNN":                 KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes":         GaussianNB(),
}

MLFLOW_EXPERIMENT = "ML-Model-Benchmarking"


def compute_metrics(y_true, y_pred):
    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4),
    }


def train_all(X_train, X_test, y_train, y_test):
    """Train every model, log to MLflow, return results dict."""
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    results = {}

    print(f"\n{'Model':<25} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'Time(s)':>9}")
    print("-" * 75)

    for name, model in MODELS.items():
        with mlflow.start_run(run_name=name):
            # --- train ---
            t0 = time.time()
            model.fit(X_train, y_train)
            train_time = round(time.time() - t0, 4)

            # --- evaluate ---
            y_pred = model.predict(X_test)
            metrics = compute_metrics(y_test, y_pred)
            metrics["train_time_sec"] = train_time

            # --- log to MLflow ---
            mlflow.log_param("model_name", name)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, artifact_path="model")

            results[name] = {"model": model, "metrics": metrics, "y_pred": y_pred}

            print(f"{name:<25} {metrics['accuracy']:>9} {metrics['precision']:>10} "
                  f"{metrics['recall']:>8} {metrics['f1']:>8} {train_time:>9}")

    return results


if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    df, le = encode_target(df)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(df)
    results = train_all(X_train, X_test, y_train, y_test)
    print("\nAll models trained and logged to MLflow.")
    print("Run `mlflow ui` in your terminal to see the dashboard.")
