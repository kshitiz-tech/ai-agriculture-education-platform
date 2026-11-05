"""YOLO-shaped disease detector with a deterministic demo adapter.

Set AGRICULTURE_YOLO_WEIGHTS to a trained disease model to use Ultralytics YOLO.
The default adapter produces bounding boxes from crop color cues for demos.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from PIL import Image


def _demo_detections(image: Image.Image) -> list[dict]:
    detections = []
    width, height = image.size
    pixels = image.convert("RGB")
    tile_size = 128
    for top in range(0, height, tile_size):
        for left in range(0, width, tile_size):
            right, bottom = min(left + tile_size, width), min(top + tile_size, height)
            crop = pixels.crop((left, top, right, bottom)).resize((16, 16))
            stressed = 0
            for red, green, blue in crop.getdata():
                if (red > green * 1.22 and red > blue * 1.15 and red > 65) or (red > 95 and green > 65 and blue < green * 0.65):
                    stressed += 1
            fraction = stressed / 256
            if fraction >= 0.18:
                detections.append({
                    "class_name": "suspected_ramie_disease",
                    "confidence": round(min(0.95, 0.45 + fraction * 0.5), 3),
                    "bbox": [left, top, right, bottom],
                })
    return detections


@lru_cache(maxsize=1)
def _load_yolo(weights: str):
    try:
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError("Install ultralytics to use AGRICULTURE_YOLO_WEIGHTS.") from error
    return YOLO(weights)


def detect_frame(frame_path: Path) -> tuple[list[dict], dict]:
    """Return YOLO-style box predictions and model metadata for one extracted frame."""
    weights = os.getenv("AGRICULTURE_YOLO_WEIGHTS")
    if weights:
        model = _load_yolo(weights)
        result = model.predict(source=str(frame_path), verbose=False)[0]
        detections = []
        for box in result.boxes:
            detections.append({
                "class_name": result.names[int(box.cls.item())],
                "confidence": round(float(box.conf.item()), 3),
                "bbox": [round(float(value)) for value in box.xyxy[0].tolist()],
            })
        return detections, {"name": "yolo_disease_detector", "version": "configured_weights", "type": "trained YOLO"}
    with Image.open(frame_path) as image:
        return _demo_detections(image), {"name": "yolo_demo_adapter", "version": "0.1.0", "type": "dummy color cue model"}
