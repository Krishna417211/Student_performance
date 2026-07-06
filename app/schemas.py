"""Pydantic request/response models for the Student Performance API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    math_score: float = Field(..., ge=0, le=100, json_schema_extra={"example": 72})
    reading_score: float = Field(..., ge=0, le=100, json_schema_extra={"example": 72})
    writing_score: float = Field(..., ge=0, le=100, json_schema_extra={"example": 74})


class PredictResponse(BaseModel):
    total_score: float = Field(..., description="Predicted composite Total Score.")
    model_version: str


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest]


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    version: str
    trained_at: str
    n_rows: int
    metrics: dict
    features: list[str]
