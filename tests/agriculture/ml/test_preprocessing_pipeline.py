from pathlib import Path

import pytest
from PIL import Image

from apps.agriculture.ml.inference.predict import predict_disease_regions
from apps.agriculture.ml.preprocessing.drone_image_processing import validate_drone_image
from apps.agriculture.ml.preprocessing.image_tiles import create_image_tiles
from apps.agriculture.ml.preprocessing.normalization import mean_rgb


def _save_image(path: Path, color: tuple[int, int, int], size: tuple[int, int]) -> None:
    Image.new("RGB", size, color=color).save(path)


def test_validate_drone_image_returns_metadata(tmp_path: Path) -> None:
    image_path = tmp_path / "field_sample.png"
    _save_image(image_path, color=(20, 180, 40), size=(32, 24))

    metadata = validate_drone_image(image_path)

    assert metadata.image_id == "field_sample"
    assert metadata.width == 32
    assert metadata.height == 24
    assert metadata.format == "PNG"


def test_validate_drone_image_rejects_unsupported_extension(tmp_path: Path) -> None:
    image_path = tmp_path / "field_sample.gif"
    _save_image(image_path, color=(20, 180, 40), size=(16, 16))

    with pytest.raises(ValueError, match="Unsupported image extension"):
        validate_drone_image(image_path)


def test_create_image_tiles_covers_edges() -> None:
    image = Image.new("RGB", (300, 260), color=(20, 180, 40))

    tiles = create_image_tiles(image, tile_size=128)

    assert len(tiles) == 9
    assert tiles[-1].x_min == 256
    assert tiles[-1].y_min == 256
    assert tiles[-1].x_max == 300
    assert tiles[-1].y_max == 260
    assert tiles[-1].image.size == (128, 128)


def test_mean_rgb_normalizes_pixels() -> None:
    image = Image.new("RGB", (1, 1), color=(255, 128, 0))

    red, green, blue = mean_rgb(image)

    assert red == pytest.approx(1.0)
    assert green == pytest.approx(128 / 255)
    assert blue == pytest.approx(0.0)


def test_predict_disease_regions_returns_contract(tmp_path: Path) -> None:
    image_path = tmp_path / "stressed_field.png"
    _save_image(image_path, color=(180, 60, 60), size=(64, 64))

    result = predict_disease_regions(image_path, field_id="field_001", tile_size=64)

    assert result["field_id"] == "field_001"
    assert result["image_id"] == "stressed_field"
    assert result["image"] == {"width": 64, "height": 64, "format": "PNG"}
    assert result["model"]["name"] == "color_stress_baseline"
    assert result["model"]["seed"] == 42
    assert len(result["clusters"]) == 1
    assert result["clusters"][0]["disease"] == "possible_leaf_stress"
    assert result["clusters"][0]["coordinates"][2] == {"x": 64, "y": 64}
