"""Dataset loading and cleaning for the Student Performance predictor.

The notebook read a local ``/content/StudentsPerformance.csv`` (the Kaggle
"Students Performance in Exams" dataset). It downloads automatically from a public
mirror so the project is reproducible for anyone.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

DATA_URL = (
    "https://raw.githubusercontent.com/rashida048/Datasets/master/"
    "StudentsPerformance.csv"
)

SCORE_COLS = ["math score", "reading score", "writing score"]

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
LOCAL_CSV = DATA_DIR / "StudentsPerformance.csv"


def download_raw(dest: Path | None = None) -> Path:
    dest = dest or LOCAL_CSV
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    print(f"Downloading dataset from {DATA_URL} ...")
    resp = requests.get(DATA_URL, timeout=60)
    resp.raise_for_status()
    dest.write_text(resp.text)
    print(f"Saved dataset to {dest}")
    return dest


def load_clean(path: Path | None = None) -> pd.DataFrame:
    """Load, compute the target, and clip score outliers (notebook cells 5, 9)."""
    if path is None:
        path = download_raw()
    df = pd.read_csv(path)

    # Target (notebook cell 5): average of the three scores, scaled by /30.
    df["Total Score"] = (
        df["math score"] + df["reading score"] + df["writing score"]
    ) / 30

    # IQR outlier clipping on the score columns (notebook cell 9).
    x = df[SCORE_COLS]
    Q1, Q3 = x.quantile(0.25), x.quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    for col in SCORE_COLS:
        df[col] = df[col].clip(lower=lower[col], upper=upper[col])
    return df
