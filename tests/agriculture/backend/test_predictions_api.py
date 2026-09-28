from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from apps.agriculture.backend.app.main import app

client = TestClient(app)


def _image_bytes(color: tuple[int, int, int], size: tuple[int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", size, color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_analyze_render_returns_overlay_coordinates() -> None:
    response = client.post(
        "/api/v1/predictions/analyze",
        data={"field_id": "north-field", "tile_size": "64"},
        files={"image": ("field.png", _image_bytes((180, 60, 60), (96, 64)), "image/png")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["field_id"] == "north-field"
    assert body["image"]["width"] == 96
    assert body["image"]["height"] == 64
    assert len(body["clusters"]) == 2
    assert body["clusters"][0]["coordinates"][0] == {"x": 0, "y": 0}


def test_analyze_render_rejects_unsupported_upload() -> None:
    response = client.post(
        "/api/v1/predictions/analyze",
        data={"field_id": "north-field"},
        files={"image": ("notes.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 422
    assert "PNG, JPEG, or TIFF" in response.json()["detail"]
