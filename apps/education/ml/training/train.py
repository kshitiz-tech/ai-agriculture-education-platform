"""Fit an explainable synthetic Education baseline with a student-level holdout."""

import argparse
import json
import platform
import subprocess
import warnings
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from apps.education.ml.artifacts import fingerprint, write_json
from apps.education.ml.config import (
    CLASSES,
    CONFIG,
    DEFAULT_DATASET,
    DEFAULT_MODEL,
    DEFAULT_REPORT,
    ML_ROOT,
    REPO_ROOT,
    config_snapshot,
)
from apps.education.ml.models.baseline import ARTIFACT_VERSION, model_from_payload
from apps.education.ml.preprocessing.feature_engineering import FEATURE_NAMES
from apps.education.ml.training.evaluate import evaluate_model
from apps.education.ml.training.synthetic_data import prepare_dataset


def source_version() -> dict:
    def git(*arguments: str) -> str:
        try:
            return subprocess.check_output(
                ["git", *arguments], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unavailable"

    sources = {
        str(path.relative_to(ML_ROOT)): path.read_text(encoding="utf-8")
        for path in sorted(ML_ROOT.rglob("*.py"))
    }
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "working_tree_status": git("status", "--porcelain"),
        "ml_source_sha256": fingerprint(sources),
    }


def train_model(dataset: dict, seed: int = CONFIG.seed) -> tuple[dict, dict]:
    """Fit once on training students and return a portable artifact and report."""
    features, labels, student_ids = prepare_dataset(dataset)
    if (
        set(labels) != set(CLASSES)
        or min(np.sum(labels == label) for label in CLASSES) < 2
    ):
        raise ValueError(
            "training requires at least two students in each of the three classes"
        )
    train_indices, test_indices = train_test_split(
        np.arange(len(labels)),
        test_size=CONFIG.test_fraction,
        stratify=labels,
        random_state=seed,
    )
    pipeline = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            solver="lbfgs",
            C=CONFIG.logistic_c,
            max_iter=CONFIG.max_iterations,
            tol=CONFIG.tolerance,
            random_state=seed,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pipeline.fit(features[train_indices], labels[train_indices])
    scaler = pipeline.named_steps["standardscaler"]
    classifier = pipeline.named_steps["logisticregression"]
    metadata = {
        "experiment_id": "EDU-EXP-001",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "dataset": dataset["metadata"],
        "dataset_sha256": fingerprint(dataset),
        "seed": seed,
        "split_method": "stratified student holdout; one record per student",
        "test_fraction": CONFIG.test_fraction,
        "training_student_ids": [student_ids[index] for index in train_indices],
        "test_student_ids": [student_ids[index] for index in test_indices],
        "model": "StandardScaler + multinomial LogisticRegression",
        "hyperparameters": {
            "solver": "lbfgs",
            "penalty": "l2",
            "C": CONFIG.logistic_c,
            "max_iter": CONFIG.max_iterations,
            "tol": CONFIG.tolerance,
            "class_weight": None,
        },
        "iterations": classifier.n_iter_.tolist(),
        "python_version": platform.python_version(),
        "library_versions": {
            package: version(package)
            for package in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
        },
        "source": source_version(),
    }
    artifact = {
        "artifact_version": ARTIFACT_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "classes": classifier.classes_.tolist(),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coefficients": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
        "config": config_snapshot(),
        "metadata": metadata,
    }
    model = model_from_payload(artifact)
    # Verify portable JSON inference against the fitted sklearn pipeline.
    np.testing.assert_allclose(
        model.predict_proba(features[test_indices]),
        pipeline.predict_proba(features[test_indices]),
        rtol=1e-12,
        atol=1e-12,
    )
    return artifact, evaluate_model(model, dataset)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    args = parser.parse_args()
    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    artifact, report = train_model(dataset, args.seed)
    write_json(args.model, artifact)
    write_json(args.report, report)
    print(json.dumps(report["metrics"], indent=2))
    print(f"Saved model to {args.model} and synthetic evaluation to {args.report}")


if __name__ == "__main__":
    main()
