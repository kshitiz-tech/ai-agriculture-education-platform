"""Disease prediction HTTP endpoints."""

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from apps.agriculture.backend.app.schemas.prediction import PredictionResponse
from apps.agriculture.backend.app.services.prediction_service import (
    InvalidPredictionInput,
    analyze_uploaded_render,
)

router = APIRouter(prefix="/predictions", tags=["predictions"])


@router.post("/analyze", response_model=PredictionResponse)
async def analyze_render(
    image: UploadFile = File(...),
    field_id: str = Form(..., min_length=1, max_length=100),
    tile_size: int = Form(128, ge=32, le=1024),
) -> dict:
    """Analyze an exported Blender render and return affected regions."""

    try:
        return await analyze_uploaded_render(image, field_id.strip(), tile_size)
    except InvalidPredictionInput as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(error),
        ) from error
