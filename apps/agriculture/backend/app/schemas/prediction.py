"""Response contracts for agriculture predictions."""

from pydantic import BaseModel, Field


class Point(BaseModel):
    x: int
    y: int


class ImageMetadata(BaseModel):
    width: int
    height: int
    format: str


class ModelMetadata(BaseModel):
    name: str
    version: str
    dataset_version: str
    seed: int


class DiseaseCluster(BaseModel):
    cluster_id: int
    disease: str
    confidence: float = Field(ge=0, le=1)
    severity: str
    coordinates: list[Point]
    affected_area_m2: float | None = None
    source_tile_id: str


class PredictionResponse(BaseModel):
    field_id: str
    image_id: str
    image: ImageMetadata
    model: ModelMetadata
    clusters: list[DiseaseCluster]
