import copy
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from apps.education.backend.app.api.routes.predictions import (
    PredictRequest,
    PredictResponse,
)
from apps.education.ml.artifacts import write_json
from apps.education.ml.config import CLASSES
from apps.education.ml.inference.predict import predict_outcome
from apps.education.ml.models.baseline import load_model
from apps.education.ml.preprocessing.feature_engineering import (
    FEATURE_NAMES,
    extract_features,
)
from apps.education.ml.preprocessing.timeseries_cleaning import preprocess_request
from apps.education.ml.schemas import InvalidInputError, ModelUnavailableError


def test_inference_matches_backend_schema_and_classifier(request_payload, model_path):
    result = predict_outcome(request_payload, model_path=model_path)
    assert PredictResponse.model_validate(result).model_dump() == result
    assert set(result) == {
        "student_id",
        "predicted_outcome",
        "confidence",
        "trend",
        "signals",
    }
    assert set(result["signals"]) == {"quiz_performance", "attendance", "engagement"}
    assert result["student_id"] == request_payload["student_id"]
    assert isinstance(result["confidence"], float)
    assert 0 <= result["confidence"] <= 1
    features = extract_features(preprocess_request(request_payload))
    probabilities = load_model(model_path).predict_proba(
        np.array([features[name] for name in FEATURE_NAMES])
    )
    assert result["predicted_outcome"] == CLASSES[probabilities.argmax()]
    assert result["confidence"] == probabilities.max()


def test_contract_example_and_single_observation(model_path):
    payload = json.loads((Path(__file__).parent / "fixtures/request.json").read_text())
    result = predict_outcome(payload, model_path=model_path)
    PredictResponse.model_validate(result)
    assert result["trend"] == "stable"
    assert set(result["signals"].values()) == {"stable"}


def test_loader_caches_and_refreshes_atomic_replacement(tmp_path, fitted_baseline):
    path = tmp_path / "model.json"
    artifact = copy.deepcopy(fitted_baseline[0])
    write_json(path, artifact)
    original = load_model(path)
    assert load_model(path) is original
    artifact["intercept"][0] += 1
    write_json(path, artifact)
    replacement = load_model(path)
    assert replacement is not original
    assert replacement.intercept[0] == original.intercept[0] + 1


def test_missing_artifact_has_controlled_error(tmp_path, request_payload):
    with pytest.raises(ModelUnavailableError, match="training.train"):
        predict_outcome(request_payload, model_path=tmp_path / "missing.json")


@pytest.mark.parametrize(
    "key,value",
    [
        ("artifact_version", 999),
        ("classes", ["unknown"]),
        ("feature_names", []),
        ("mean", []),
        ("scale", [-1] * 16),
        ("config", {}),
        ("intercept", [0, 0, "NaN"]),
    ],
)
def test_incompatible_artifact_has_controlled_error(
    tmp_path, fitted_baseline, key, value
):
    artifact = copy.deepcopy(fitted_baseline[0])
    artifact[key] = value
    path = tmp_path / "bad.json"
    write_json(path, artifact)
    with pytest.raises(ModelUnavailableError):
        load_model(path)


def test_corrupt_json_has_controlled_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{invalid")
    with pytest.raises(ModelUnavailableError):
        load_model(path)


def test_numerically_unusable_artifact_has_controlled_error(
    tmp_path, fitted_baseline, request_payload
):
    artifact = copy.deepcopy(fitted_baseline[0])
    artifact["scale"] = [1e-320] * len(FEATURE_NAMES)
    path = tmp_path / "bad.json"
    write_json(path, artifact)
    with pytest.raises(ModelUnavailableError, match="numerical"):
        predict_outcome(request_payload, model_path=path)


def test_invalid_input_checked_before_loading_artifact(tmp_path):
    with pytest.raises(InvalidInputError):
        predict_outcome({}, model_path=tmp_path / "missing.json")


def test_atomic_output_keeps_previous_model_on_serialization_failure(tmp_path):
    path = tmp_path / "model.json"
    write_json(path, {"old": True})
    with pytest.raises(ValueError):
        write_json(path, {"value": float("nan")})
    assert json.loads(path.read_text()) == {"old": True}


def test_inference_works_outside_repo_cwd(
    tmp_path, model_path, request_payload, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    result = predict_outcome(request_payload, model_path=model_path)
    assert result["student_id"] == request_payload["student_id"]


def test_backend_adapter_contract_over_http(model_path, request_payload):
    # Exercise the documented adapter in isolation with Safwan's actual schemas.
    app = FastAPI()

    @app.post("/api/v1/education/predict", response_model=PredictResponse)
    def predict(payload: PredictRequest) -> PredictResponse:
        try:
            result = predict_outcome(payload.model_dump(), model_path=model_path)
        except InvalidInputError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        except ModelUnavailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return PredictResponse.model_validate(result)

    client = TestClient(app)
    response = client.post("/api/v1/education/predict", json=request_payload)
    assert response.status_code == 200
    assert response.json() == predict_outcome(request_payload, model_path=model_path)
    for invalid in ({}, {**request_payload, "timeseries": []}):
        assert client.post("/api/v1/education/predict", json=invalid).status_code == 422
    malformed = copy.deepcopy(request_payload)
    malformed["timeseries"][0]["timestamp"] = "invalid"
    assert client.post("/api/v1/education/predict", json=malformed).status_code == 422
