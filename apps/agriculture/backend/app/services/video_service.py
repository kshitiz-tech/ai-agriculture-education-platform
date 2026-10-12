"""Extract video frames, run the replaceable image model, and render overlays."""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import imageio_ffmpeg
from fastapi import UploadFile
from PIL import Image, ImageDraw

from apps.agriculture.backend.app.services.yolo_detector import detect_frame

MAX_VIDEO_BYTES = 60 * 1024 * 1024
MAX_DURATION_SECONDS = 30
MAX_PIXELS = 1920 * 1080
SAMPLE_INTERVAL_SECONDS = 1
RESULTS_DIR = Path(tempfile.gettempdir()) / "verdant-video-results"
COLORS = {"low": (201, 242, 123), "moderate": (255, 176, 64), "high": (241, 92, 69)}


class InvalidVideoInput(ValueError):
    """The uploaded video cannot be processed within demo limits."""


def _draw_overlay(frame: Image.Image, clusters: list[dict]) -> Image.Image:
    overlay = Image.new("RGBA", frame.size)
    draw = ImageDraw.Draw(overlay)
    for cluster in clusters:
        points = [(point["x"], point["y"]) for point in cluster["coordinates"]]
        color = COLORS.get(cluster["severity"], COLORS["moderate"])
        draw.polygon(points, fill=(*color, 85))
        draw.line(points + points[:1], fill=(*color, 230), width=max(2, frame.width // 400))
    return Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")


def process_video(video_path: Path, field_id: str, job_dir: Path) -> dict:
    """Sample real frames for inference and paint predictions onto every output frame."""
    reader = imageio_ffmpeg.read_frames(str(video_path))
    writer = None
    try:
        metadata = next(reader)
        width, height = metadata["size"]
        fps = float(metadata["fps"])
        duration = float(metadata.get("duration") or 0)
        if width * height > MAX_PIXELS or fps <= 0 or fps > 60:
            raise InvalidVideoInput("Use a video up to 1080p and 60 frames per second.")
        if duration > MAX_DURATION_SECONDS + 0.5:
            raise InvalidVideoInput("Use a video no longer than 30 seconds for this demo.")
        if width < 16 or height < 16:
            raise InvalidVideoInput("The video resolution is too small.")

        output_path = job_dir / "annotated.mp4"
        writer = imageio_ffmpeg.write_frames(
            str(output_path), (width, height), fps=fps, codec="libx264",
            macro_block_size=1,
            output_params=["-movflags", "+faststart"],
        )
        writer.send(None)
        samples = []
        clusters = []
        next_sample_at = 0.0
        frame_count = 0
        for frame_bytes in reader:
            timestamp = frame_count / fps
            if timestamp > MAX_DURATION_SECONDS:
                raise InvalidVideoInput("Use a video no longer than 30 seconds for this demo.")
            frame = Image.frombytes("RGB", (width, height), frame_bytes)
            if timestamp + 1e-6 >= next_sample_at:
                frame_path = job_dir / f"frame-{len(samples):04d}.png"
                frame.save(frame_path)
                detections, model = detect_frame(frame_path)
                clusters = [
                    {"cluster_id": index + 1, "disease": detection["class_name"],
                     "confidence": detection["confidence"],
                     "severity": "high" if detection["confidence"] >= 0.8 else "moderate",
                     "coordinates": [
                         {"x": detection["bbox"][0], "y": detection["bbox"][1]},
                         {"x": detection["bbox"][2], "y": detection["bbox"][1]},
                         {"x": detection["bbox"][2], "y": detection["bbox"][3]},
                         {"x": detection["bbox"][0], "y": detection["bbox"][3]},
                     ]} for index, detection in enumerate(detections)
                ]
                samples.append({
                    "time_seconds": round(timestamp, 2),
                    "frame_index": frame_count,
                    "clusters": clusters,
                })
                next_sample_at += SAMPLE_INTERVAL_SECONDS
                frame_path.unlink()
            writer.send(_draw_overlay(frame, clusters).tobytes())
            frame_count += 1
        if not frame_count:
            raise InvalidVideoInput("The video has no readable frames.")
        return {
            "field_id": field_id,
            "model": model,
            "video": {"width": width, "height": height, "fps": fps, "duration_seconds": round(frame_count / fps, 2), "frame_count": frame_count},
            "sampling_interval_seconds": SAMPLE_INTERVAL_SECONDS,
            "sampled_frames": samples,
            "annotated_video_url": f"/api/v1/videos/{job_dir.name}/annotated",
        }
    except (OSError, ValueError, RuntimeError) as error:
        if isinstance(error, InvalidVideoInput):
            raise
        raise InvalidVideoInput("The video could not be decoded or encoded. Upload an MP4, MOV, or WebM video.") from error
    finally:
        if writer is not None:
            writer.close()
        reader.close()


async def analyze_uploaded_video(upload: UploadFile, field_id: str) -> dict:
    if upload.content_type not in {"video/mp4", "video/quicktime", "video/webm"}:
        raise InvalidVideoInput("Upload an MP4, MOV, or WebM video.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for old in RESULTS_DIR.iterdir():
        if old.is_dir() and time.time() - old.stat().st_mtime > 24 * 60 * 60:
            shutil.rmtree(old, ignore_errors=True)
    job_dir = RESULTS_DIR / uuid4().hex
    job_dir.mkdir()
    suffix = {"video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm"}[upload.content_type]
    source = job_dir / f"source{suffix}"
    size = 0
    try:
        with source.open("wb") as destination:
            while chunk := upload.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_VIDEO_BYTES:
                    raise InvalidVideoInput("The video exceeds the 60 MB demo limit.")
                destination.write(chunk)
        if not size:
            raise InvalidVideoInput("The uploaded video is empty.")
        result = process_video(source, field_id, job_dir)
        source.unlink()
        return result
    except Exception:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    finally:
        upload.file.close()
