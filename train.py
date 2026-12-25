"""Train and evaluate fraud-detection models on the creditcard.csv dataset.

Usage:
    python train.py --data data/creditcard.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
TARGET = "Class"
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read the transaction CSV and drop duplicated rows."""
    df = pd.read_csv(path)
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Loaded {before} rows, kept {len(df)} after removing duplicates.")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop rows without a label, impute numeric gaps."""
    df = df.dropna(subset=[TARGET]).copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    # The raw Time column is a running counter, not a useful feature here.
    if "Time" in df.columns:
        df = df.drop(columns=["Time"])
    return df


def split_features(df: pd.DataFrame, test_size: float = 0.2):
    """Stratified train/test split that keeps the rare fraud class in both sets."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )


def build_models() -> dict[str, Pipeline]:
    """Three models: two supervised classifiers and one unsupervised detector."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=None,
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                )
            ]
        ),
        "isolation_forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    IsolationForest(
                        n_estimators=200,
                        contamination=0.002,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def evaluate(name: str, model, X_test, y_test) -> dict:
    """Score one fitted model and return a metrics dictionary."""
    if name == "isolation_forest":
        # IsolationForest labels normal points 1 and anomalies -1.
        pred = (model.predict(X_test) == -1).astype(int)
        scores = -model.decision_function(X_test)
    else:
        pred = model.predict(X_test).astype(int)
        scores = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, pred, digits=4, zero_division=0)
    matrix = confusion_matrix(y_test, pred).tolist()
    metrics = {
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(average_precision_score(y_test, scores)),
        "confusion_matrix": matrix,
        "classification_report": report,
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/creditcard.csv",
        help="Path to the creditcard.csv file from the Kaggle dataset.",
    )
    args = parser.parse_args()

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    df = clean_data(load_dataset(args.data))
    X_train, X_test, y_train, y_test = split_features(df)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    results: dict[str, dict] = {}
    for name, model in build_models().items():
        print(f"\n=== {name} ===")
        model.fit(X_train, y_train)
        results[name] = evaluate(name, model, X_test, y_test)
        print(results[name]["classification_report"])
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")

    # Persist the evaluation so it can be quoted in the README without re-running.
    with open(REPORT_DIR / "evaluation.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    with open(REPORT_DIR / "classification_reports.txt", "w", encoding="utf-8") as fh:
        for name, metrics in results.items():
            fh.write(f"=== {name} ===\n{metrics['classification_report']}\n")
    print(f"\nSaved models to {MODEL_DIR}/ and metrics to {REPORT_DIR}/")


if __name__ == "__main__":
    main()
