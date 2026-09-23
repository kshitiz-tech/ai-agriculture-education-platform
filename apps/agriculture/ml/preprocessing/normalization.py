"""Normalization helpers for baseline drone-image inference."""

from __future__ import annotations

from PIL import Image


def normalize_rgb_pixels(image: Image.Image) -> list[tuple[float, float, float]]:
    """Return RGB pixels normalized to the 0.0-1.0 range."""

    rgb_image = image.convert("RGB")
    return [
        (red / 255.0, green / 255.0, blue / 255.0)
        for red, green, blue in rgb_image.getdata()
    ]


def mean_rgb(image: Image.Image) -> tuple[float, float, float]:
    """Compute mean normalized RGB values for an image tile."""

    pixels = normalize_rgb_pixels(image)
    if not pixels:
        raise ValueError("Cannot normalize an image with no pixels.")
    total_red = sum(pixel[0] for pixel in pixels)
    total_green = sum(pixel[1] for pixel in pixels)
    total_blue = sum(pixel[2] for pixel in pixels)
    count = len(pixels)
    return total_red / count, total_green / count, total_blue / count
