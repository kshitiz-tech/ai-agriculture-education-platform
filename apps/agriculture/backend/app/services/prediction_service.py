"""Application service connecting uploads to the ML inference pipeline."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import UploadFile

from apps.agriculture.ml.inference.predict import predict_disease_regions

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/tiff"}


class InvalidPredictionInput(ValueError):
    """Raised when an uploaded render cannot be analyzed safely."""


async def analyze_uploaded_render(
    upload: UploadFile,
    field_id: str,
    tile_size: int,
) -> dict:
    if upload.content_type not in ALLOWED_CONTENT_TYPES:
        raise InvalidPredictionInput("Upload a PNG, JPEG, or TIFF Blender render.")

    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise InvalidPredictionInput("The uploaded render is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise InvalidPredictionInput("The uploaded render exceeds the 25 MB limit.")

    suffix = Path(upload.filename or "render.png").suffix.lower() or ".png"
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary_file:
            temporary_file.write(content)
            temporary_path = temporary_file.name
        return predict_disease_regions(temporary_path, field_id, tile_size)
    except (OSError, ValueError) as error:
        raise InvalidPredictionInput(str(error)) from error
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)
        await upload.close()
