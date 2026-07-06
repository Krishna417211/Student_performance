"""Model artifact: feature contract, loading, and prediction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

# Model inputs (notebook cell 8): the three exam scores.
FEATURES = ["math score", "reading score", "writing score"]

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "student_model.joblib"


@dataclass
class StudentModel:
    pipeline: Any
    metrics: dict
    trained_at: str
    n_rows: int
    version: str

    @classmethod
    def load(cls, path: Path | None = None) -> "StudentModel":
        path = path or MODEL_PATH
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {path}. "
                "Train it first with: python -m student_performance.train"
            )
        b = joblib.load(path)
        return cls(
            pipeline=b["pipeline"], metrics=b["metrics"], trained_at=b["trained_at"],
            n_rows=b["n_rows"], version=b.get("version", "1.0.0"),
        )

    def predict(self, math_score: float, reading_score: float, writing_score: float) -> float:
        return float(self.pipeline.predict([[math_score, reading_score, writing_score]])[0])
