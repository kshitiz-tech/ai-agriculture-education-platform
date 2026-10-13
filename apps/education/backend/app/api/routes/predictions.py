from fastapi import APIRouter
from pydantic import BaseModel, Field
from typing import Literal


router = APIRouter(prefix="/api/v1/education", tags=["education"])


class TimeseriesPoint(BaseModel):
    timestamp: str
    quiz_score: float = Field(ge=0.0, le=1.0)
    attendance: float = Field(ge=0.0, le=1.0)
    engagement: float = Field(ge=0.0, le=1.0)


class PredictRequest(BaseModel):
    student_id: str
    timeseries: list[TimeseriesPoint]


class Signals(BaseModel):
    quiz_performance: Literal["declining", "stable", "improving"]
    attendance: Literal["declining", "stable", "improving"]
    engagement: Literal["declining", "stable", "improving"]


class PredictResponse(BaseModel):
    student_id: str
    predicted_outcome: Literal["at_risk", "on_track", "improving"]
    confidence: float = Field(ge=0.0, le=1.0)
    trend: Literal["declining", "stable", "improving"]
    signals: Signals


@router.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    # MOCK — replaced with real ML inference later.
    return PredictResponse(
        student_id=payload.student_id,
        predicted_outcome="at_risk",
        confidence=0.81,
        trend="declining",
        signals=Signals(
            quiz_performance="declining",
            attendance="declining",
            engagement="declining",
        ),
    )