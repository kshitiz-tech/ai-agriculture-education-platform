import pytest

from apps.education.ml.artifacts import write_json
from apps.education.ml.training.synthetic_data import generate_dataset
from apps.education.ml.training.train import train_model


@pytest.fixture
def request_payload():
    return {
        "student_id": "student_123",
        "timeseries": [
            {
                "timestamp": "2026-01-01",
                "quiz_score": 0.5,
                "attendance": 0.8,
                "engagement": 0.6,
            },
            {
                "timestamp": "2026-01-08",
                "quiz_score": 0.65,
                "attendance": 0.8,
                "engagement": 0.5,
            },
            {
                "timestamp": "2026-01-15",
                "quiz_score": 0.8,
                "attendance": 0.8,
                "engagement": 0.4,
            },
        ],
    }


@pytest.fixture(scope="session")
def synthetic_dataset():
    return generate_dataset(students=180)


@pytest.fixture(scope="session")
def fitted_baseline(synthetic_dataset):
    return train_model(synthetic_dataset)


@pytest.fixture(scope="session")
def model_path(tmp_path_factory, fitted_baseline):
    path = tmp_path_factory.mktemp("education-model") / "baseline.json"
    write_json(path, fitted_baseline[0])
    return path
