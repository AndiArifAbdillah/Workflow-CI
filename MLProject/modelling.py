"""
modelling.py (MLflow Project entry point untuk Workflow CI)
===========================================================
Melatih model klasifikasi churn dan mencatat parameter, metrik, serta model
ke MLflow. Dirancang untuk dijalankan otomatis oleh `mlflow run` di dalam
GitHub Actions (tanpa memerlukan tracking server — memakai file store lokal
./mlruns), sehingga run_id & artefak model dapat dipakai untuk build Docker.
"""

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join(os.path.dirname(__file__), "telco_churn_preprocessing.csv")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n_estimators", type=int, default=200)
    p.add_argument("--max_depth", type=int, default=10)
    p.add_argument("--data_path", type=str, default=DATA_PATH)
    return p.parse_args()


def main():
    args = parse_args()

    # Saat dijalankan via `mlflow run`, run & experiment sudah dibuat oleh
    # launcher (MLFLOW_RUN_ID terset). Set experiment hanya untuk run standalone.
    if not os.environ.get("MLFLOW_RUN_ID"):
        mlflow.set_experiment("Telco Churn CI")

    df = pd.read_csv(args.data_path)
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    with mlflow.start_run() as run:
        model = RandomForestClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }

        mlflow.log_param("n_estimators", args.n_estimators)
        mlflow.log_param("max_depth", args.max_depth)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        # Model di-log dengan input_example agar signature ikut tersimpan
        input_example = X_train.iloc[:5]
        mlflow.sklearn.log_model(
            model, artifact_path="model", input_example=input_example
        )

        print("Metrics:", {k: round(v, 4) for k, v in metrics.items()})
        print(f"MLFLOW_RUN_ID={run.info.run_id}")


if __name__ == "__main__":
    main()
