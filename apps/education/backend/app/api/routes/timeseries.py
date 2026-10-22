from fastapi import APIRouter
from pydantic import BaseModel, Field


router = APIRouter(prefix="/api/v1/education", tags=["education"])


class TimeseriesPoint(BaseModel):
    timestamp: str
    quiz_score: float = Field(ge=0.0, le=1.0)
    attendance: float = Field(ge=0.0, le=1.0)
    engagement: float = Field(ge=0.0, le=1.0)


class TimeseriesUploadRequest(BaseModel):
    student_id: str
    timeseries: list[TimeseriesPoint]


class TimeseriesUploadResponse(BaseModel):
    status: str
    student_id: str
    points_saved: int


@router.post("/timeseries", response_model=TimeseriesUploadResponse)
def upload_timeseries(payload: TimeseriesUploadRequest) -> TimeseriesUploadResponse:
    # MOCK — replaced with database save later.
    return TimeseriesUploadResponse(
        status="success",
        student_id=payload.student_id,
        points_saved=len(payload.timeseries),
    )