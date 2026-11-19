"""Callable Education inference boundary and JSON command-line interface."""

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np

from apps.education.ml.config import CLASSES, DEFAULT_MODEL
from apps.education.ml.models.baseline import load_model
from apps.education.ml.preprocessing.feature_engineering import (
    FEATURE_NAMES,
    extract_features,
    interpret_trends,
)
from apps.education.ml.preprocessing.timeseries_cleaning import preprocess_request
from apps.education.ml.schemas import (
    ModelUnavailableError,
    Outcome,
    Prediction,
)


def predict_outcome(
    payload: object, *, model_path: str | Path = DEFAULT_MODEL
) -> Prediction:
    """Validate a request dict and return exactly the frozen API response fields.

    Invalid input raises InvalidInputError. Missing or incompatible artifacts
    raise ModelUnavailableError. Both are intended for backend error mapping.
    """
    request = preprocess_request(payload)
    features = extract_features(request)
    model = load_model(model_path)
    probabilities = model.predict_proba(
        np.array([features[name] for name in FEATURE_NAMES])
    )
    prediction_index = int(probabilities.argmax())
    trend, signals = interpret_trends(features)
    return {
        "student_id": request.student_id,
        "predicted_outcome": cast(Outcome, CLASSES[prediction_index]),
        "confidence": float(probabilities[prediction_index]),
        "trend": trend,
        "signals": signals,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="Path to a JSON Education request")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        payload = json.loads(args.request.read_text(encoding="utf-8"))
        print(json.dumps(predict_outcome(payload, model_path=args.model), indent=2))
    except (OSError, ValueError, ModelUnavailableError) as error:
        parser.exit(2, f"Education prediction failed: {error}\n")


if __name__ == "__main__":
    main()
