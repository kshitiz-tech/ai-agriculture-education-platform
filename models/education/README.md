# Local Education model artifacts

Generate `baseline-v1.json` using
`python -m apps.education.ml.training.train` from the repository root after
running `python -m apps.education.ml.training.synthetic_data`.

The JSON artifact contains fitted scaler statistics, logistic coefficients,
class and feature order, pilot configuration, dataset fingerprint, split student
IDs, hyperparameters, dependency versions, and code provenance. Inference loads
it once per artifact version per process. Atomic replacement refreshes the cache.

`evaluation-v1.json` contains the synthetic holdout metrics. Regenerate it with
`python -m apps.education.ml.training.evaluate`. Both JSON files are ignored by
Git. The [ML guide](../../apps/education/ml/README.md) and
[experiment record](../../apps/education/ml/experiments/EDU-EXP-001.md) describe the
commands and limitations. Synthetic scores provide no evidence of real-student
deployment readiness.
