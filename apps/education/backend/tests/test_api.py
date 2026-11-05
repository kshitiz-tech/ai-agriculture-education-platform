from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"service": "education-backend", "status": "ok"}


def test_predict_endpoint():
    payload = {
        "student_id": "student_123",
        "timeseries": [
            {
                "timestamp": "2026-01-01",
                "quiz_score": 0.72,
                "attendance": 0.9,
                "engagement": 0.6,
            }
        ],
    }
    response = client.post("/api/v1/education/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["student_id"] == "student_123"
    assert data["predicted_outcome"] == "at_risk"
    assert data["confidence"] == 0.81


def test_get_student_endpoint():
    response = client.get("/api/v1/education/students/student_999")
    assert response.status_code == 200
    data = response.json()
    assert data["student_id"] == "student_999"
    assert data["name"] == "Mock Student"


def test_timeseries_endpoint():
    payload = {
        "student_id": "student_123",
        "timeseries": [
            {
                "timestamp": "2026-01-01",
                "quiz_score": 0.72,
                "attendance": 0.9,
                "engagement": 0.6,
            }
        ],
    }
    response = client.post("/api/v1/education/timeseries", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["points_saved"] == 1