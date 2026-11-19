import copy

import pytest

from apps.education.ml.config import CONFIG
from apps.education.ml.preprocessing.feature_engineering import (
    FEATURE_NAMES,
    classify_trend,
    extract_features,
    interpret_trends,
)
from apps.education.ml.preprocessing.timeseries_cleaning import preprocess_request
from apps.education.ml.schemas import InvalidInputError


def test_sorting_does_not_mutate_caller(request_payload):
    expected = preprocess_request(request_payload)
    request_payload["timeseries"].reverse()
    original = copy.deepcopy(request_payload)
    actual = preprocess_request(request_payload)
    assert actual == expected
    assert request_payload == original
    assert extract_features(actual) == extract_features(expected)


def test_feature_values_and_independent_trends(request_payload):
    features = extract_features(preprocess_request(request_payload))
    assert tuple(features) == FEATURE_NAMES
    assert features["quiz_score_latest"] == 0.8
    assert features["quiz_score_mean"] == pytest.approx(0.65)
    assert features["quiz_score_std"] == pytest.approx(0.1224744871391589)
    assert features["quiz_score_slope"] == pytest.approx(0.3 / 14)
    assert features["quiz_score_recent_delta"] == pytest.approx(0.225)
    assert features["observation_count"] == 3
    overall, signals = interpret_trends(features)
    assert overall == "improving"
    assert signals == {
        "quiz_performance": "improving",
        "attendance": "stable",
        "engagement": "declining",
    }


def test_slope_uses_elapsed_days(request_payload):
    request_payload["timeseries"] = [
        {
            "timestamp": day,
            "quiz_score": value,
            "attendance": value,
            "engagement": value,
        }
        for day, value in [
            ("2026-01-01", 0.5),
            ("2026-01-02", 0.51),
            ("2026-01-11", 0.6),
        ]
    ]
    features = extract_features(preprocess_request(request_payload))
    assert features["quiz_score_slope"] == pytest.approx(0.01)


def test_single_observation_has_neutral_trends(request_payload):
    request_payload["timeseries"] = request_payload["timeseries"][:1]
    features = extract_features(preprocess_request(request_payload))
    for signal in ("quiz_score", "attendance", "engagement"):
        assert features[f"{signal}_std"] == 0
        assert features[f"{signal}_slope"] == 0
        assert features[f"{signal}_recent_delta"] == 0
        assert features[f"{signal}_latest"] == features[f"{signal}_mean"]
    assert interpret_trends(features) == (
        "stable",
        {"quiz_performance": "stable", "attendance": "stable", "engagement": "stable"},
    )


@pytest.mark.parametrize(
    "values, expected",
    [
        ([0.3, 0.5, 0.7], "improving"),
        ([0.8, 0.6, 0.4], "declining"),
        ([0.7, 0.7, 0.7], "stable"),
    ],
)
def test_three_trend_patterns(request_payload, values, expected):
    for point, value in zip(request_payload["timeseries"], values):
        point.update(quiz_score=value, attendance=value, engagement=value)
    overall, signals = interpret_trends(
        extract_features(preprocess_request(request_payload))
    )
    assert overall == expected
    assert set(signals.values()) == {expected}


@pytest.mark.parametrize(
    "slope", [-CONFIG.trend_slope_threshold, 0, CONFIG.trend_slope_threshold]
)
def test_threshold_boundaries_are_stable(slope):
    assert classify_trend(slope) == "stable"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {},
        {"student_id": "student_123"},
        {"student_id": "student_123", "timeseries": []},
        {"student_id": "student_123", "timeseries": "invalid"},
        {"student_id": "student_123", "timeseries": [None]},
    ],
)
def test_missing_or_malformed_series(payload):
    with pytest.raises(InvalidInputError):
        preprocess_request(payload)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        "0.5",
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        {},
        [],
    ],
)
@pytest.mark.parametrize("signal", ["quiz_score", "attendance", "engagement"])
def test_invalid_values_are_controlled_errors(request_payload, signal, value):
    request_payload["timeseries"][0][signal] = value
    with pytest.raises(InvalidInputError, match=signal):
        preprocess_request(request_payload)


@pytest.mark.parametrize("signal", ["quiz_score", "attendance", "engagement"])
def test_missing_signal(request_payload, signal):
    del request_payload["timeseries"][0][signal]
    with pytest.raises(InvalidInputError, match=signal):
        preprocess_request(request_payload)


@pytest.mark.parametrize(
    "timestamp",
    [None, 20260101, "bad", "2026-02-30", "20260101", "2026-01-01T00:00:00Z"],
)
def test_invalid_date(request_payload, timestamp):
    request_payload["timeseries"][0]["timestamp"] = timestamp
    with pytest.raises(InvalidInputError, match="timestamp"):
        preprocess_request(request_payload)


def test_duplicate_dates_require_caller_resolution(request_payload):
    request_payload["timeseries"].append(dict(request_payload["timeseries"][0]))
    with pytest.raises(InvalidInputError, match="one entry"):
        preprocess_request(request_payload)


@pytest.mark.parametrize("student_id", [None, "", "Alice Smith", 123, "student_"])
def test_invalid_identifier(request_payload, student_id):
    request_payload["student_id"] = student_id
    with pytest.raises(InvalidInputError, match="student_id"):
        preprocess_request(request_payload)


def test_numeric_boundaries_and_extra_fields(request_payload):
    request_payload["extra"] = "ignored like backend"
    request_payload["timeseries"][0].update(quiz_score=0, attendance=1)
    request = preprocess_request(request_payload)
    assert request.timeseries[0].quiz_score == 0.0
    assert request.timeseries[0].attendance == 1.0
