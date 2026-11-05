"""Drone video analysis and annotated video download endpoints."""

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from apps.agriculture.backend.app.services.video_service import (
    RESULTS_DIR,
    InvalidVideoInput,
    analyze_uploaded_video,
)

router = APIRouter(prefix="/videos", tags=["videos"])


@router.post("/analyze")
async def analyze_video(
    video: UploadFile = File(...),
    field_id: str = Form(..., min_length=1, max_length=100),
) -> dict:
    try:
        return await analyze_uploaded_video(video, field_id.strip())
    except InvalidVideoInput as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/{job_id}/annotated")
def get_annotated_video(job_id: str) -> FileResponse:
    if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
        raise HTTPException(status_code=404, detail="Video not found.")
    path: Path = RESULTS_DIR / job_id / "annotated.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video not found.")
    return FileResponse(path, media_type="video/mp4", filename=f"verdant-{job_id}.mp4", content_disposition_type="inline")
