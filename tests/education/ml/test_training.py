import copy

import numpy as np
import pytest

from apps.education.ml.artifacts import fingerprint
from apps.education.ml.config import CLASSES, CONFIG, SIGNALS
from apps.education.ml.models.baseline import model_from_payload
from apps.education.ml.training.evaluate import evaluate_model
from apps.education.ml.training.synthetic_data import (
    assign_label,
    generate_dataset,
    prepare_dataset,
)
from apps.education.ml.training.train import train_model


def test_generator_is_reproducible_and_has_all_patterns(synthetic_dataset):
    assert generate_dataset(students=180) == synthetic_dataset
    assert fingerprint(generate_dataset(students=180, seed=43)) != fingerprint(
        synthetic_dataset
    )
    records = synthetic_dataset["records"]
    assert {record["label"] for record in records} == set(CLASSES)
    assert {record["pattern"] for record in records} == {
        pattern[0] for pattern in CONFIG.patterns
    }
    assert len({record["request"]["student_id"] for record in records}) == len(records)
    for record in records:
        points = record["request"]["timeseries"]
        assert [p["timestamp"] for p in points] == sorted(
            p["timestamp"] for p in points
        )
        assert points[-1]["timestamp"] < record["target_observation"]["timestamp"]
        for point in [*points, record["target_observation"]]:
            assert all(0 <= point[signal] <= 1 for signal in SIGNALS)
    prepare_dataset(synthetic_dataset)


@pytest.mark.parametrize(
    "current, future, expected",
    [
        (0.7, 0.7, "on_track"),
        (0.6, 0.7, "improving"),
        (0.7, 0.4, "at_risk"),
        (0.2, 0.8, "at_risk"),
    ],
)
def test_label_rules_prioritize_risk(current, future, expected):
    assert (
        assign_label(dict.fromkeys(SIGNALS, current), dict.fromkeys(SIGNALS, future))
        == expected
    )


@pytest.mark.parametrize("students", [0, -1, True, 1.5])
def test_generator_rejects_invalid_count(students):
    with pytest.raises(ValueError):
        generate_dataset(students=students)


def test_student_split_and_scaler_prevent_leakage(synthetic_dataset, fitted_baseline):
    artifact, report = fitted_baseline
    metadata = artifact["metadata"]
    train_ids = set(metadata["training_student_ids"])
    test_ids = set(metadata["test_student_ids"])
    assert not train_ids & test_ids
    assert len(train_ids) == 144
    assert len(test_ids) == 36
    features, labels, student_ids = prepare_dataset(synthetic_dataset)
    train_indices = [
        i for i, student_id in enumerate(student_ids) if student_id in train_ids
    ]
    np.testing.assert_allclose(artifact["mean"], features[train_indices].mean(axis=0))
    assert set(labels[train_indices]) == set(CLASSES)
    assert sum(sum(row) for row in report["metrics"]["confusion_matrix"]) == 36
    assert set(report["metrics"]["per_class"]) == set(CLASSES)
    assert report == evaluate_model(model_from_payload(artifact), synthetic_dataset)


def test_training_is_deterministic(synthetic_dataset, fitted_baseline):
    repeated, report = train_model(synthetic_dataset)
    original, original_report = fitted_baseline
    for name in ("mean", "scale", "coefficients", "intercept"):
        np.testing.assert_allclose(repeated[name], original[name], rtol=0, atol=0)
    for name in ("training_student_ids", "test_student_ids"):
        assert repeated["metadata"][name] == original["metadata"][name]
    assert report["metrics"] == original_report["metrics"]


def test_future_observations_are_excluded_from_features(synthetic_dataset):
    changed = copy.deepcopy(synthetic_dataset)
    record = changed["records"][0]
    record["target_observation"].update(quiz_score=0.9, attendance=0.9, engagement=0.9)
    record["label"] = assign_label(
        record["request"]["timeseries"][-1], record["target_observation"]
    )
    np.testing.assert_array_equal(
        prepare_dataset(changed)[0], prepare_dataset(synthetic_dataset)[0]
    )


def test_duplicate_student_records_are_rejected(synthetic_dataset):
    changed = copy.deepcopy(synthetic_dataset)
    changed["records"][1]["request"]["student_id"] = changed["records"][0]["request"][
        "student_id"
    ]
    with pytest.raises(ValueError, match="one record per student"):
        train_model(changed)


def test_inconsistent_label_is_rejected(synthetic_dataset):
    changed = copy.deepcopy(synthetic_dataset)
    changed["records"][0]["label"] = "invented"
    with pytest.raises(ValueError, match="label"):
        train_model(changed)


def test_evaluation_rejects_changed_dataset(synthetic_dataset, fitted_baseline):
    with pytest.raises(ValueError, match="differs"):
        evaluate_model(
            model_from_payload(fitted_baseline[0]),
            generate_dataset(students=180, seed=99),
        )


def test_evaluation_rejects_overlapping_split(synthetic_dataset, fitted_baseline):
    artifact = copy.deepcopy(fitted_baseline[0])
    artifact["metadata"]["test_student_ids"][0] = artifact["metadata"][
        "training_student_ids"
    ][0]
    with pytest.raises(ValueError, match="overlapping"):
        evaluate_model(model_from_payload(artifact), synthetic_dataset)
