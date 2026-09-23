"""Drone image validation and preprocessing for the agriculture ML baseline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "TIFF"}
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class DroneImageMetadata:
    """Describes an accepted drone image before tiling or inference."""

    image_id: str
    path: Path
    width: int
    height: int
    mode: str
    format: str


def validate_drone_image(image_path: str | Path) -> DroneImageMetadata:
    """Validate a drone image and return basic metadata.

    Expected input format:
    - JPEG, PNG, or TIFF image
    - RGB-compatible content
    - file stored outside Git-tracked large data unless it is a small fixture
    """

    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Drone image does not exist: {path}")
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported image extension '{path.suffix}'. "
            f"Expected one of {sorted(SUPPORTED_SUFFIXES)}."
        )

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image_format = image.format or ""
            if image_format not in SUPPORTED_IMAGE_FORMATS:
                raise ValueError(
                    f"Unsupported image format '{image_format}'. "
                    f"Expected one of {sorted(SUPPORTED_IMAGE_FORMATS)}."
                )
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ValueError("Drone image dimensions must be positive.")
            return DroneImageMetadata(
                image_id=path.stem,
                path=path,
                width=width,
                height=height,
                mode=image.mode,
                format=image_format,
            )
    except UnidentifiedImageError as exc:
        raise ValueError(f"File is not a readable drone image: {path}") from exc


def load_rgb_image(image_path: str | Path) -> Image.Image:
    """Load a validated drone image as RGB for preprocessing and inference."""

    metadata = validate_drone_image(image_path)
    image = Image.open(metadata.path)
    return image.convert("RGB")
