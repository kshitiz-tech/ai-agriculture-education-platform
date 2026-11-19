"""Portable logistic-regression coefficients with a versioned JSON loader."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from apps.education.ml.config import CLASSES, DEFAULT_MODEL, config_snapshot
from apps.education.ml.preprocessing.feature_engineering import FEATURE_NAMES
from apps.education.ml.schemas import ModelUnavailableError

ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class BaselineModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    metadata: dict

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Apply the fitted StandardScaler and multinomial softmax coefficients."""
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                logits = (
                    (features - self.mean) / self.scale
                ) @ self.coefficients.T + self.intercept
                logits = logits - logits.max(axis=-1, keepdims=True)
                probabilities = np.exp(logits)
                return probabilities / probabilities.sum(axis=-1, keepdims=True)
        except FloatingPointError as error:
            raise ModelUnavailableError(
                "Education model has invalid numerical parameters; retrain it."
            ) from error


def model_from_payload(payload: dict) -> BaselineModel:
    """Reject stale layouts, unexpected classes, and nonfinite coefficients."""
    if (
        payload["artifact_version"] != ARTIFACT_VERSION
        or payload["feature_names"] != list(FEATURE_NAMES)
        or payload["classes"] != list(CLASSES)
        or payload["config"] != config_snapshot()
    ):
        raise ValueError(
            "artifact schema, features, classes, or pilot configuration differ"
        )
    dimensions = {
        "mean": (len(FEATURE_NAMES),),
        "scale": (len(FEATURE_NAMES),),
        "coefficients": (len(CLASSES), len(FEATURE_NAMES)),
        "intercept": (len(CLASSES),),
    }
    arrays = {}
    for name, shape in dimensions.items():
        array = np.asarray(payload[name], dtype=float)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"invalid artifact {name}")
        array.setflags(write=False)
        arrays[name] = array
    if (arrays["scale"] <= 0).any():
        raise ValueError("artifact scales must be positive")
    if not isinstance(payload["metadata"], dict):
        raise TypeError("artifact metadata must be an object")
    return BaselineModel(**arrays, metadata=payload["metadata"])


@lru_cache(maxsize=4)
def _load_cached(path: Path, modified_ns: int, size: int, inode: int) -> BaselineModel:
    # File identity in the key automatically refreshes a replaced local artifact.
    payload = json.loads(path.read_text(encoding="utf-8"))
    return model_from_payload(payload)


def load_model(model_path: str | Path = DEFAULT_MODEL) -> BaselineModel:
    """Cache each artifact version per process. Model generation is explicit."""
    path = Path(model_path).expanduser().resolve()
    try:
        stat = path.stat()
        return _load_cached(path, stat.st_mtime_ns, stat.st_size, stat.st_ino)
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        raise ModelUnavailableError(
            "Education model is missing or incompatible. Run "
            "python -m apps.education.ml.training.train before inference."
        ) from error
