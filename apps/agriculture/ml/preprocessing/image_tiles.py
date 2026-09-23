"""Utilities for splitting drone imagery into deterministic square tiles."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class ImageTile:
    """A cropped tile and its source-image bounds."""

    tile_id: str
    image: Image.Image
    x_min: int
    y_min: int
    x_max: int
    y_max: int


def create_image_tiles(image: Image.Image, tile_size: int = 256) -> list[ImageTile]:
    """Split an image into non-overlapping tiles.

    Edge tiles are included and padded to `tile_size` by resizing the crop, which
    keeps the baseline simple while preserving deterministic coverage.
    """

    if tile_size <= 0:
        raise ValueError("tile_size must be positive.")

    width, height = image.size
    tiles: list[ImageTile] = []
    for y_min in range(0, height, tile_size):
        for x_min in range(0, width, tile_size):
            x_max = min(x_min + tile_size, width)
            y_max = min(y_min + tile_size, height)
            crop = image.crop((x_min, y_min, x_max, y_max))
            if crop.size != (tile_size, tile_size):
                crop = crop.resize((tile_size, tile_size))
            tiles.append(
                ImageTile(
                    tile_id=f"tile_{len(tiles):04d}",
                    image=crop,
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                )
            )
    return tiles
