"""Inference entrypoint for the agriculture disease-detection baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from apps.agriculture.ml.models.disease_detector import ColorStressBaselineDetector
from apps.agriculture.ml.preprocessing.drone_image_processing import (
    load_rgb_image,
    validate_drone_image,
)
from apps.agriculture.ml.preprocessing.image_tiles import create_image_tiles


def predict_disease_regions(
    image_path: str | Path,
    field_id: str,
    tile_size: int = 256,
) -> dict[str, Any]:
    """Run the baseline pipeline and return the agriculture prediction contract."""

    metadata = validate_drone_image(image_path)
    image = load_rgb_image(image_path)
    tiles = create_image_tiles(image, tile_size=tile_size)
    detector = ColorStressBaselineDetector()
    regions = detector.predict(tiles)

    return {
        "field_id": field_id,
        "image_id": metadata.image_id,
        "image": {
            "width": metadata.width,
            "height": metadata.height,
            "format": metadata.format,
        },
        "model": {
            "name": "color_stress_baseline",
            "version": "0.1.0",
            "dataset_version": "not_trained_baseline",
            "seed": 42,
        },
        "clusters": [
            {
                "cluster_id": region.cluster_id,
                "disease": region.disease,
                "confidence": region.confidence,
                "severity": region.severity,
                "coordinates": region.coordinates,
                "affected_area_m2": region.affected_area_m2,
                "source_tile_id": region.source_tile_id,
            }
            for region in regions
        ],
    }
