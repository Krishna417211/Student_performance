"""FastAPI service for the Student Performance predictor.

Run:  uvicorn app.main:app --reload   ->   http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from student_performance.model import FEATURES, StudentModel  # noqa: E402

from app.schemas import (  # noqa: E402
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)

state: dict = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["model"] = StudentModel.load()
    except FileNotFoundError as exc:
        print(f"[warning] {exc}")
        state["model"] = None
    yield
    state.clear()


app = FastAPI(
    title="Student Performance API",
    description=(
        "Predict a student's composite Total Score from their math, reading, and "
        "writing exam scores. Built from the Student_Performance_predictor notebook."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _model() -> StudentModel:
    m = state.get("model")
    if m is None:
        raise HTTPException(503, "Model not loaded. Run `python -m student_performance.train`.")
    return m


@app.get("/", tags=["meta"])
def root():
    return {"name": "Student Performance API", "docs": "/docs", "predict": "POST /predict"}


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    return HealthResponse(status="ok", model_loaded=state.get("model") is not None)


@app.get("/model/info", response_model=ModelInfoResponse, tags=["meta"])
def model_info():
    m = _model()
    return ModelInfoResponse(version=m.version, trained_at=m.trained_at,
                             n_rows=m.n_rows, metrics=m.metrics, features=FEATURES)


def _predict_one(m: StudentModel, r: PredictRequest) -> PredictResponse:
    val = m.predict(r.math_score, r.reading_score, r.writing_score)
    return PredictResponse(total_score=round(val, 4), model_version=m.version)


@app.post("/predict", response_model=PredictResponse, tags=["predict"])
def predict(req: PredictRequest):
    return _predict_one(_model(), req)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["predict"])
def predict_batch(req: BatchPredictRequest):
    m = _model()
    return BatchPredictResponse(predictions=[_predict_one(m, i) for i in req.items])
