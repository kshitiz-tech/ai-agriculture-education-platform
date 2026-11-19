"""Evaluate a saved baseline on its original held-out synthetic students."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from apps.education.ml.artifacts import fingerprint, write_json
from apps.education.ml.config import (
    CLASSES,
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    DEFAULT_REPORT,
)
from apps.education.ml.models.baseline import BaselineModel, load_model
from apps.education.ml.training.synthetic_data import prepare_dataset


def classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    report = classification_report(
        labels, predictions, labels=list(CLASSES), output_dict=True, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": report["macro avg"]["precision"],
        "macro_recall": report["macro avg"]["recall"],
        "macro_f1": report["macro avg"]["f1-score"],
        "class_order": list(CLASSES),
        "confusion_matrix": confusion_matrix(
            labels, predictions, labels=list(CLASSES)
        ).tolist(),
        "per_class": {label: report[label] for label in CLASSES},
    }


def class_distribution(labels: np.ndarray) -> dict[str, int]:
    return {label: int(np.sum(labels == label)) for label in CLASSES}


def evaluate_model(model: BaselineModel, dataset: dict) -> dict:
    """Require the original dataset fingerprint and disjoint split membership."""
    if fingerprint(dataset) != model.metadata["dataset_sha256"]:
        raise ValueError(
            "evaluation dataset differs from the recorded training dataset"
        )
    features, labels, student_ids = prepare_dataset(dataset)
    training_ids = model.metadata["training_student_ids"]
    test_ids = model.metadata["test_student_ids"]
    if (
        not training_ids
        or not test_ids
        or len(set(training_ids)) != len(training_ids)
        or len(set(test_ids)) != len(test_ids)
        or set(training_ids) & set(test_ids)
        or set(training_ids) | set(test_ids) != set(student_ids)
    ):
        raise ValueError("invalid or overlapping student split in artifact")
    indices = {student_id: index for index, student_id in enumerate(student_ids)}
    train_indices = [indices[student_id] for student_id in training_ids]
    test_indices = [indices[student_id] for student_id in test_ids]
    probabilities = model.predict_proba(features[test_indices])
    predictions = np.array(CLASSES)[probabilities.argmax(axis=1)]
    training_labels = labels[train_indices]
    test_labels = labels[test_indices]
    majority = max(CLASSES, key=lambda label: int(np.sum(training_labels == label)))
    return {
        "scope": "Synthetic pipeline evaluation only. Real-student validity is unmeasured.",
        "metadata": model.metadata,
        "class_distribution": {
            "all": class_distribution(labels),
            "train": class_distribution(training_labels),
            "test": class_distribution(test_labels),
        },
        "metrics": classification_metrics(test_labels, predictions),
        "majority_class_reference": classification_metrics(
            test_labels, np.full(len(test_labels), majority)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    report = evaluate_model(load_model(args.model), dataset)
    write_json(args.output, report)
    print(json.dumps(report["metrics"], indent=2))
    print(f"Saved synthetic evaluation to {args.output}")


if __name__ == "__main__":
    main()
