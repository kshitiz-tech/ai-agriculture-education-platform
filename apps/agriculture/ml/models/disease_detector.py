"""Simple disease-detection baseline for agriculture drone imagery."""

from __future__ import annotations

from dataclasses import dataclass

from apps.agriculture.ml.preprocessing.image_tiles import ImageTile
from apps.agriculture.ml.preprocessing.normalization import mean_rgb


@dataclass(frozen=True)
class DiseaseRegion:
    """A candidate disease region produced by the baseline detector."""

    cluster_id: int
    disease: str
    confidence: float
    severity: str
    coordinates: list[dict[str, int]]
    affected_area_m2: float | None
    source_tile_id: str


class ColorStressBaselineDetector:
    """Detect possible plant stress using a transparent color heuristic.

    This is not a final disease model. It flags tiles where green reflectance is
    low relative to red/blue, giving the team a reproducible baseline and output
    contract before training a learned model.
    """

    def __init__(self, stress_threshold: float = 0.08) -> None:
        if stress_threshold <= 0:
            raise ValueError("stress_threshold must be positive.")
        self.stress_threshold = stress_threshold

    def predict_tile(self, tile: ImageTile) -> DiseaseRegion | None:
        red, green, blue = mean_rgb(tile.image)
        vegetation_score = green - ((red + blue) / 2.0)
        stress_score = max(0.0, self.stress_threshold - vegetation_score)
        if stress_score <= 0:
            return None

        confidence = min(0.99, round(stress_score / self.stress_threshold, 3))
        return DiseaseRegion(
            cluster_id=-1,
            disease="possible_leaf_stress",
            confidence=confidence,
            severity=_severity_from_confidence(confidence),
            coordinates=[
                {"x": tile.x_min, "y": tile.y_min},
                {"x": tile.x_max, "y": tile.y_min},
                {"x": tile.x_max, "y": tile.y_max},
                {"x": tile.x_min, "y": tile.y_max},
            ],
            affected_area_m2=None,
            source_tile_id=tile.tile_id,
        )

    def predict(self, tiles: list[ImageTile]) -> list[DiseaseRegion]:
        """Return candidate regions for stressed-looking image tiles."""

        regions = [
            region for tile in tiles if (region := self.predict_tile(tile)) is not None
        ]
        return [
            DiseaseRegion(
                cluster_id=index + 1,
                disease=region.disease,
                confidence=region.confidence,
                severity=region.severity,
                coordinates=region.coordinates,
                affected_area_m2=region.affected_area_m2,
                source_tile_id=region.source_tile_id,
            )
            for index, region in enumerate(regions)
        ]


def _severity_from_confidence(confidence: float) -> str:
    if confidence >= 0.75:
        return "moderate"
    if confidence >= 0.4:
        return "incipient"
    return "low"
