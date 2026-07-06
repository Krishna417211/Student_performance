"""Train the student-performance model and save a reusable artifact.

Reproduces the notebook's final pipeline (cell 10):
    [math, reading, writing] -> StandardScaler -> PolynomialFeatures -> LinearRegression
    (target: Total Score)

Run:  python -m student_performance.train
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .data import load_clean
from .model import FEATURES, MODEL_PATH

VERSION = "1.0.0"


def train(out_path: Path | None = None) -> dict:
    out_path = out_path or MODEL_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading and cleaning data ...")
    df = load_clean()
    X = df[FEATURES]
    y = df["Total Score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"Training on {len(X_train):,} rows ...")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("poly", PolynomialFeatures()),
        ("model", LinearRegression()),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metrics = {
        "r2": round(float(r2_score(y_test, y_pred)), 6),
        "mse": round(float(mean_squared_error(y_test, y_pred)), 6),
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 6),
    }
    print("Test metrics:", metrics)

    joblib.dump({
        "pipeline": pipeline, "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_rows": int(len(df)), "version": VERSION,
    }, out_path)
    print(f"Saved model artifact -> {out_path}")
    return metrics


if __name__ == "__main__":
    train()
