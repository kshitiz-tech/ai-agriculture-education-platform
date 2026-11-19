"""Generate synthetic histories and separate two-week outcome observations."""

import argparse
from datetime import date, timedelta

import numpy as np

from apps.education.ml.artifacts import write_json
from apps.education.ml.config import (
    CLASSES,
    CONFIG,
    DEFAULT_DATASET,
    SIGNALS,
    config_snapshot,
)
from apps.education.ml.preprocessing.feature_engineering import (
    FEATURE_NAMES,
    extract_features,
)
from apps.education.ml.preprocessing.timeseries_cleaning import preprocess_request
from apps.education.ml.schemas import Outcome


def assign_label(current: dict, future: dict) -> Outcome:
    """Apply the documented pilot rules. Risk takes priority over improvement."""
    current_level = sum(
        current[key] * weight for key, weight in zip(SIGNALS, CONFIG.signal_weights)
    )
    future_level = sum(
        future[key] * weight for key, weight in zip(SIGNALS, CONFIG.signal_weights)
    )
    if (
        min(current[key] for key in SIGNALS) < CONFIG.severe_current_signal
        or current_level < CONFIG.current_risk_level
        or future_level < CONFIG.future_risk_level
        or future["quiz_score"] < CONFIG.future_quiz_risk_level
    ):
        return "at_risk"
    if future_level - current_level >= CONFIG.improvement_delta:
        return "improving"
    return "on_track"


def generate_dataset(students: int = CONFIG.students, seed: int = CONFIG.seed) -> dict:
    """One independent history per fictional student, plus an outcome at +14d."""
    if isinstance(students, bool) or not isinstance(students, int) or students < 1:
        raise ValueError("students must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    records = []
    for index in range(students):
        pattern, low, high, slope_low, slope_high = CONFIG.patterns[
            rng.integers(len(CONFIG.patterns))
        ]
        count = int(rng.integers(CONFIG.min_observations, CONFIG.max_observations + 1))
        start = date.fromisoformat(CONFIG.first_date) + timedelta(
            days=int(rng.integers(CONFIG.start_jitter_days + 1))
        )
        levels = rng.uniform(low, high) + rng.normal(0, CONFIG.signal_offset_std, 3)
        slopes = rng.uniform(slope_low, slope_high) + rng.normal(
            0, CONFIG.signal_slope_std, 3
        )
        days = list(
            range(
                0,
                count * CONFIG.observation_interval_days,
                CONFIG.observation_interval_days,
            )
        )
        days.append(days[-1] + CONFIG.horizon_days)
        observations = []
        for day in days:
            values = np.clip(
                levels
                + slopes * (day / 7)
                + rng.normal(0, CONFIG.observation_noise_std, 3),
                0,
                1,
            )
            observations.append(
                {
                    "timestamp": (start + timedelta(days=day)).isoformat(),
                    **{
                        key: round(float(value), CONFIG.decimal_places)
                        for key, value in zip(SIGNALS, values)
                    },
                }
            )
        history, future = observations[:-1], observations[-1]
        records.append(
            {
                "request": {
                    "student_id": f"student_{index + 1:05d}",
                    "timeseries": history,
                },
                "label": assign_label(history[-1], future),
                "target_observation": future,
                "pattern": pattern,
            }
        )
    return {
        "metadata": {
            "name": CONFIG.dataset_name,
            "version": CONFIG.dataset_version,
            "synthetic": True,
            "seed": seed,
            "students": students,
            "config": config_snapshot(),
        },
        "records": records,
    }


def prepare_dataset(dataset: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Validate generated data and extract only observed-history features.

    One record per student is enforced before splitting to prevent overlap.
    The simulated future is checked for provenance but excluded from features.
    """
    metadata = dataset["metadata"]
    if (
        metadata["synthetic"] is not True
        or metadata["name"] != CONFIG.dataset_name
        or metadata["version"] != CONFIG.dataset_version
        or metadata["config"] != config_snapshot()
    ):
        raise ValueError("dataset must match the current synthetic pilot configuration")
    if not dataset["records"] or metadata["students"] != len(dataset["records"]):
        raise ValueError("dataset student count does not match records")
    rows, labels, student_ids = [], [], []
    seen = set()
    for record in dataset["records"]:
        request = preprocess_request(record["request"])
        if request.student_id in seen:
            raise ValueError("dataset must contain exactly one record per student")
        seen.add(request.student_id)
        target = preprocess_request(
            {
                "student_id": request.student_id,
                "timeseries": [record["target_observation"]],
            }
        ).timeseries[0]
        if (
            target.timestamp - request.timeseries[-1].timestamp
        ).days != CONFIG.horizon_days:
            raise ValueError(
                "target observation must be fourteen days after the history"
            )
        current = {
            signal: getattr(request.timeseries[-1], signal) for signal in SIGNALS
        }
        if record["label"] not in CLASSES or record["label"] != assign_label(
            current, record["target_observation"]
        ):
            raise ValueError("label must agree with the documented synthetic rule")
        features = extract_features(request)
        rows.append([features[name] for name in FEATURE_NAMES])
        labels.append(record["label"])
        student_ids.append(request.student_id)
    return np.array(rows), np.array(labels), student_ids


def main() -> None:
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--students", type=int, default=CONFIG.students)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    args = parser.parse_args()
    write_json(args.output, generate_dataset(args.students, args.seed))
    print(f"Saved synthetic dataset to {args.output}")


if __name__ == "__main__":
    main()
