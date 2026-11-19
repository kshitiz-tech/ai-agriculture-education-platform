# Education learning-status baseline

This pilot predicts a student's near-term, two-week learning-status category from
recent quiz scores, attendance, and engagement. It implements Education ML issue
[#4](https://github.com/kshitiz-tech/ai-agriculture-education-platform/issues/4).
The callable model is ready for backend integration. The application's existing
prediction route currently serves its mock response.

**Synthetic performance provides evidence about the software pipeline only.
Real-world educational validity, probability calibration, fairness, and
deployment readiness remain unmeasured.**

## Setup and reproducible execution

Run from the repository root using Python 3.11. The recorded experiment used
Python 3.11 on macOS ARM64. Runtime dependencies, including the numerical
dependencies of scikit-learn, are pinned in `requirements.txt`. Development
tools are pinned in `requirements-dev.txt`. Backend dependencies are installed
for tests against its existing schemas.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r apps/education/ml/requirements-dev.txt -r apps/education/backend/requirements.txt
.venv/bin/python -m apps.education.ml.training.synthetic_data
.venv/bin/python -m apps.education.ml.training.train
.venv/bin/python -m apps.education.ml.training.evaluate
.venv/bin/python -m apps.education.ml.inference.predict tests/education/ml/fixtures/request.json
```

The generator writes `data/education/processed/synthetic-v1.json`. Training writes
`models/education/baseline-v1.json` and `models/education/evaluation-v1.json`.
Evaluation reloads the model and recomputes metrics on the recorded holdout.
These generated files are ignored by Git. Model coefficients, scaler statistics,
and provenance use portable JSON. Training verifies exported probabilities
against the fitted scikit-learn pipeline to numerical tolerance.

All three commands support explicit paths through `--help`. For another
reproducible run, pass `--students` and `--seed` to the generator and `--seed`
to training. The default seed is 42. Default paths are resolved from the module's
location. Explicit relative paths are resolved from the caller's working directory.
Create the artifact before starting a backend process. Each process caches loaded
models and refreshes the cache when an artifact is replaced. Writes use atomic
file replacement.

## Input and validation

The frozen wire format is in [`docs/API_CONTRACTS.md`](../../../docs/API_CONTRACTS.md).
The inference function accepts a Python dictionary representing this JSON request.

```json
{
  "student_id": "student_123",
  "timeseries": [
    {"timestamp": "2026-01-01", "quiz_score": 0.72, "attendance": 0.9, "engagement": 0.6}
  ]
}
```

Identifiers must use `student_` followed by one or more ASCII letters or digits.
This accepts the documented `student_123` example and five-digit generated IDs.
Dates must be valid `YYYY-MM-DD` strings. Signal values must be finite JSON
numbers in `[0, 1]`. Integers 0 and 1 are accepted. Missing fields, booleans,
numeric strings, empty histories, and duplicate dates raise `InvalidInputError`.
Duplicate dates require the caller to resolve which observation to use, consistent
with the contract's one-entry-per-timestamp requirement. Unsorted observations
are sorted without modifying the caller's data. Extra keys are ignored, matching
the backend's current schema behavior.

## Synthetic data and pilot labels

[`config.py`](config.py) is the single configuration source for generation,
label rules, trends, and training parameters. Its version and full snapshot are
saved with the dataset and model. Change its version when changing assumptions,
then regenerate data and retrain. The loader rejects mismatched configurations.

The default dataset contains 900 fictional students. Each has 1 to 12 weekly
observations and a separate simulated target observation exactly 14 days after
the latest observed date. Single-observation histories deliberately exercise the
contract's minimum example. Longer histories exercise temporal features.

Four equally likely latent patterns produce stable, improving, declining, and
persistently low trajectories. Each has a documented initial level range and
weekly slope range in `CONFIG.patterns`. Shared levels and slopes correlate the
three signals, while signal-specific offsets and slopes add variation. Independent
Gaussian observation noise has standard deviation 0.015. Values are clipped to
`[0, 1]` and rounded to six decimals. These are simulation assumptions, with no
claim that their distributions represent a real student population.

For labeling, a weighted level uses quiz, attendance, and engagement weights
0.60, 0.25, and 0.15. Rules are applied in this order.

1. **At risk** if any latest observed signal is below 0.30, the latest weighted
   level is below 0.45, the two-week future weighted level is below 0.55, or the
   future quiz score is below 0.45.
2. **Improving** if risk conditions are absent and the future weighted level
   exceeds the latest weighted level by at least 0.04.
3. **On track** for the remaining satisfactory cases. Small changes and a
   declining trajectory that remains above the pilot risk thresholds can fall
   into this residual category.

These thresholds make the approved conceptual categories executable for a pilot.
They are chosen assumptions awaiting educational validation. Risk takes priority
when improvement and severe current risk coexist. Future observations establish
synthetic labels and are stored separately from the inference request. Feature
extraction receives only the observed history. Latent pattern names, future data,
labels, and student IDs are excluded from model inputs.

## Features and trends

Each signal contributes five features, in the stable order defined by
`FEATURE_NAMES` in `preprocessing/feature_engineering.py`.

- Latest value and arithmetic mean.
- Population standard deviation.
- Ordinary least-squares slope against elapsed calendar days.
- Mean of the second chronological half minus the mean of the first half.
  For odd lengths, the second half includes the middle observation.

Observation count is the sixteenth feature. A single observation has zero
variability, slope, and recent change. Its latest value equals its mean.

Each signal's trend is interpreted independently. A daily slope greater than
0.003 is `improving`, below -0.003 is `declining`, and otherwise is `stable`.
Exact threshold boundaries are stable. Overall trend applies the same threshold
to the weighted mean of the three slopes, using the labeling weights. These
slopes describe observed behavior. `predicted_outcome` comes from the classifier.
Different outcome and trend values are possible, especially for low but improving
histories. Single-observation trends are always `stable` because no change is
observed, while the classifier can still assign an outcome from level features.

## Model and evaluation

The baseline fits a `StandardScaler` followed by multinomial logistic regression
with L2 regularization, `C=1`, `solver="lbfgs"`, `max_iter=2000`, and `tol=0.0001`.
Training fails on a convergence warning. The model was selected before evaluation
and there is no hyperparameter search on the holdout. The implementation follows
the documented multinomial solver and training-only preprocessing behavior.
[LogisticRegression documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html)
and [data leakage guidance](https://scikit-learn.org/1.7/common_pitfalls.html).

The 80/20 split is stratified by label with seed 42. Each student contributes one
record, and duplicate student IDs are rejected before splitting. Both the scaler
and classifier fit only the 720 training students. The 180 test students are
held out. An artifact records split membership and the dataset's SHA-256 digest.
Evaluation checks the digest and rejects overlap or incomplete split membership.

Reported metrics include accuracy, macro precision, macro recall, macro F1,
per-class precision/recall/F1/support, class distributions, and a confusion matrix
whose rows are actual labels and columns are predicted labels. A majority-class
reference is fitted from the training distribution for context. The complete
recorded experiment is in [`experiments/EDU-EXP-001.md`](experiments/EDU-EXP-001.md).

## Callable inference

```python
from apps.education.ml.inference.predict import predict_outcome

result = predict_outcome(
    {
        "student_id": "student_123",
        "timeseries": [
            {
                "timestamp": "2026-01-01",
                "quiz_score": 0.72,
                "attendance": 0.9,
                "engagement": 0.6,
            }
        ],
    }
)
```

The signature is `predict_outcome(payload: object, *, model_path: str | Path = DEFAULT_MODEL) -> Prediction`.
It returns exactly `student_id`, `predicted_outcome`, `confidence`, `trend`, and
`signals`. `signals` contains exactly `quiz_performance`, `attendance`, and
`engagement`. The existing contract enums apply. `confidence` is the maximum
classifier probability as a Python float. These probabilities are uncalibrated
for real students. Dataset and model metadata are kept in local artifacts.

`InvalidInputError` is a `ValueError` for invalid requests.
`ModelUnavailableError` is a `RuntimeError` for missing, corrupt, or incompatible
artifacts. Both are defined in `schemas.py` for backend exception handling.

## Integration for Safwan

Install the ML requirements in the backend environment and generate the model
before starting the server. The replacement belongs in the body of `predict` in
`apps/education/backend/app/api/routes/predictions.py`. The current mock occupies
lines 37-48. Keep its existing request model, response model, and route decorator.
The following adapter is provided for the application owner's integration.

```python
from fastapi import HTTPException
from apps.education.ml.inference.predict import predict_outcome
from apps.education.ml.schemas import InvalidInputError, ModelUnavailableError


@router.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    try:
        result = predict_outcome(payload.model_dump())
    except InvalidInputError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return PredictResponse.model_validate(result)
```

Run the backend from the repository root so `apps.education.ml` is importable.

```bash
.venv/bin/python -m uvicorn app.main:app --app-dir apps/education/backend --port 8000
```

Existing backend validation can coerce values before `model_dump()`. The ML
boundary validates the resulting dictionary. Additional checks include real
calendar dates, unique timestamps, and nonempty histories. The adapter test
exercises HTTP serialization using Safwan's actual schema classes in a test app.
Production route integration remains with the application owner. Its existing
test asserts the mock's exact `at_risk` and `0.81` values, so the owner will need
an intentional test update when connecting real inference.

## Verification

```bash
PYTHONPATH=apps/education/backend .venv/bin/python -m pytest -q tests/education/ml
PYTHONPATH=apps/education/backend .venv/bin/python -m pytest -q apps/education/backend/tests
.venv/bin/ruff check apps/education/ml tests/education/ml
.venv/bin/ruff format --check apps/education/ml tests/education/ml
.venv/bin/mypy --ignore-missing-imports --explicit-package-bases apps/education/ml
```

For the full Python suite, also install Agriculture's existing backend requirements.

```bash
.venv/bin/python -m pip install -r apps/agriculture/backend/requirements.txt
PYTHONPATH=apps/education/backend .venv/bin/python -m pytest -q
```

Tests train a small 180-student synthetic model in temporary storage. They verify
chronological sorting, independent trends, single observations, invalid input,
synthetic labels, deterministic fits, student separation, scaling on training
data, artifact loading and refresh, schema compatibility, probability confidence,
and the proposed HTTP adapter. The original four backend tests are retained.

## Limitations and next evidence

The learned boundary approximates a synthetic labeling process. Simulated
trajectories, noise, thresholds, signal weights, and class frequencies were chosen
for this pilot. Real-student performance, prediction calibration, subgroup error
rates, and downstream educational impact require observed data and an agreed
evaluation protocol. The current generator uses weekly observations and simplified
linear dynamics. Preprocessing accepts irregular intervals, but those patterns
have limited representation in training. Missing observations and measurement
processes can differ substantially in practice. Single-point forecasts use levels
and have no observed directional evidence.

Before an educational deployment, establish observed outcomes and their labeling
criteria, use student-disjoint evaluation with appropriate time cutoffs, assess
calibration and subgroup errors, and have educational stakeholders review the
decision thresholds. The UI should identify this pilot's synthetic-data basis.
