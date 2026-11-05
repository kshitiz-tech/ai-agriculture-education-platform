"""End-to-end coverage for frame inference and rendered output."""

import asyncio
from tempfile import SpooledTemporaryFile
from pathlib import Path

import imageio_ffmpeg
import pytest
from fastapi import UploadFile

from apps.agriculture.backend.app.services.video_service import (
    InvalidVideoInput,
    RESULTS_DIR,
    analyze_uploaded_video,
)


def test_video_analysis_renders_yolo_demo_overlay(tmp_path: Path) -> None:
    source = tmp_path / "ramie.mp4"
    writer = imageio_ffmpeg.write_frames(str(source), (64, 64), fps=2, codec="libx264")
    writer.send(None)
    for _ in range(4):
        writer.send(bytes((190, 50, 40)) * 64 * 64)
    writer.close()

    payload = SpooledTemporaryFile(max_size=1024 * 1024)
    payload.write(source.read_bytes())
    payload.seek(0)
    upload = UploadFile(payload, filename="ramie.mp4", headers={"content-type": "video/mp4"})
    body = asyncio.run(analyze_uploaded_video(upload, "ramie-field-01"))
    assert body["model"]["name"] == "yolo_demo_adapter"
    assert body["video"]["frame_count"] == 4
    assert len(body["sampled_frames"]) == 2
    assert body["sampled_frames"][0]["clusters"][0]["disease"] == "suspected_ramie_disease"
    output = RESULTS_DIR / body["annotated_video_url"].split("/")[-2] / "annotated.mp4"
    assert output.is_file()
    assert output.stat().st_size > 1000


def test_video_analysis_rejects_wrong_format() -> None:
    payload = SpooledTemporaryFile(max_size=1024 * 1024)
    payload.write(b"not a video")
    payload.seek(0)
    upload = UploadFile(payload, filename="notes.txt", headers={"content-type": "text/plain"})
    with pytest.raises(InvalidVideoInput, match="MP4, MOV, or WebM"):
        asyncio.run(analyze_uploaded_video(upload, "ramie-field-01"))
