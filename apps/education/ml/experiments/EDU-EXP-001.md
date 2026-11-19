# EDU-EXP-001 — Synthetic two-week learning-status baseline

## Scope and question

Can a simple multinomial logistic classifier learn the documented synthetic
two-week status rules while preserving the Education API contract and excluding
future observations from its input? Success here means reproducible generation,
disjoint training and test students, executable inference, and a measurable
comparison with a training-majority reference. Metrics were selected before
running the experiment. No holdout-driven hyperparameter search was performed.

The result measures synthetic-pipeline behavior. Educational validity and
deployment readiness remain unmeasured.

## Provenance

| Item | Recorded value |
| --- | --- |
| Experiment | EDU-EXP-001 |
| Run date | November 19, 2026, America/Chicago |
| Artifact timestamp | 2026-11-19T20:39:53.357106+00:00 |
| Issue | Education ML #4 |
| Branch | `feat/education-ml-baseline` |
| Base commit | `79573cd2f86e06cb6115e672ecd5b5e6ae2e24ba` |
| Code state | Uncommitted implementation on the base commit |
| ML Python source SHA-256 | `aec1c4e29c1afcb1eaa412a3f60f7e615349345d46060c6d46a947654605855b` |
| Dataset | `education-synthetic`, version `1.0.0` |
| Configuration | `education-pilot-v1`, all parameters in `apps/education/ml/config.py` |
| Dataset SHA-256 | `fd2b24b1ddcc9de2c775edbb3e4b6a174f92b51628c85df14cecb5889f9049c6` |
| Data source | Locally generated fictional observations, containing no observed student data |
| External dataset/license | None used. No external data license applies to these generated observations. |
| Python/platform | Python 3.11.4, macOS ARM64, CPU |
| Libraries | NumPy 2.2.6, SciPy 1.17.1, scikit-learn 1.7.2, joblib 1.6.0, threadpoolctl 3.8.0 |

The source digest hashes the sorted mapping of ML-relative `.py` paths to file
contents using `artifacts.fingerprint`. The dataset digest hashes its parsed JSON
with sorted keys. Artifacts record library versions, configuration, split IDs,
and Git state. After committing, retraining records the new code commit. Artifact
timestamps and Git provenance naturally differ between runs. With the same code,
parameters, dataset, and dependencies, tests verify identical fitted coefficients
and split membership.

## Protocol

- Generate 900 fictional students with seed 42 and 1-12 weekly observations per
  student. Start dates are January 1, 2026 plus a uniformly sampled 0-28 day offset.
- Select equally among stable, improving, declining, and low latent patterns.
  Initial levels and weekly slopes, signal offsets, signal-specific slope noise,
  observation noise, clipping, and rounding are specified in `CONFIG` and
  described in the [ML guide](../README.md).
- Simulate one additional observation exactly 14 days after each observed history.
  Apply the documented risk-first label rules. Future observations are excluded
  from features.
- Validate input ranges, dates, unique timestamps, and one record per student.
  Sort chronologically. Derive latest, mean, population standard deviation,
  elapsed-day slope, and recent-half change for each of the three signals.
  Add observation count for 16 features total. Single-observation slope,
  standard deviation, and change are zero.
- Use a stratified 80/20 student split with seed 42. Train on 720 students and
  evaluate once on 180 held-out students. Fit `StandardScaler` on training data
  only. No student appears in both sets.
- Fit multinomial `LogisticRegression` with L2 penalty, `solver="lbfgs"`, `C=1`,
  `max_iter=2000`, `tol=0.0001`, `random_state=42`, and default class weighting.
  Optimization converged in 34 iterations. Convergence warnings are treated as
  failures. There was no hyperparameter tuning.
- Compare against always predicting the most frequent training class, `on_track`.
- Export scaling statistics and fitted coefficients to JSON. Verify probabilities
  match the fitted scikit-learn pipeline within `1e-12` numerical tolerance.

## Class distribution

| Class | All | Train | Test |
| --- | ---: | ---: | ---: |
| at_risk | 361 | 289 | 72 |
| improving | 173 | 138 | 35 |
| on_track | 366 | 293 | 73 |
| Total | 900 | 720 | 180 |

## Synthetic holdout results

| Metric | Logistic baseline | Training-majority reference |
| --- | ---: | ---: |
| Accuracy | 0.927778 | 0.405556 |
| Macro precision | 0.907129 | 0.135185 |
| Macro recall | 0.910894 | 0.333333 |
| Macro F1 | 0.908760 | 0.192358 |

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| at_risk | 0.972973 | 1.000000 | 0.986301 | 72 |
| improving | 0.805556 | 0.828571 | 0.816901 | 35 |
| on_track | 0.942857 | 0.904110 | 0.923077 | 73 |

Confusion matrix with actual classes in rows and predicted classes in columns.

| Actual / predicted | at_risk | improving | on_track |
| --- | ---: | ---: | ---: |
| at_risk | 72 | 0 | 0 |
| improving | 2 | 29 | 4 |
| on_track | 0 | 7 | 66 |

The model reproduced 167 of 180 synthetic labels. Errors concentrated between
improving and on-track cases. The risk class's perfect recall in this small
synthetic holdout provides no estimate of recall among real students.

## Reproduction

From the repository root after installing the dependencies in the ML guide.

```bash
.venv/bin/python -m apps.education.ml.training.synthetic_data
.venv/bin/python -m apps.education.ml.training.train
.venv/bin/python -m apps.education.ml.training.evaluate
.venv/bin/python -m apps.education.ml.inference.predict tests/education/ml/fixtures/request.json
```

The local output paths are `data/education/processed/synthetic-v1.json`,
`models/education/baseline-v1.json`, and `models/education/evaluation-v1.json`.
Generated data and JSON artifacts are ignored by Git. The model is approximately
28 KB, including split membership and provenance. The generated dataset is
approximately 1.3 MB.

For the contract's single-point example, this artifact predicts `on_track` with
confidence `0.9548896922227426`, an overall `stable` trend, and three `stable`
signal trends. Confidence is the maximum model probability, with real-world
calibration unmeasured.

## Verification and handoff

The original Education backend suite passed 4 tests before editing. After the
implementation, it still passed all 4 tests. The new ML suite contains 102 passing
tests, and the full Python suite passed 116 tests. Ruff linting, Ruff formatting,
Mypy checking of the ML code, and `git diff --check` passed. The backend's HTTP
test tooling emitted one Starlette deprecation warning concerning its use of
httpx. No test was deleted or weakened.

The production endpoint still serves its existing mock. The tested adapter and
integration instructions are in the ML guide. Local source, tests, documentation,
and the callable artifact are ready for review. Publishing, application
integration, PR review, and merge remain subsequent team steps.

## Limitations

This experiment uses generated labels and simplified simulated dynamics. There
are no observed student outcomes or externally validated educational thresholds.
Class frequencies, weekly sampling, observation noise, and feature relationships
reflect generator choices. Reported performance describes one seed and one
holdout. Uncertainty intervals, cross-validation stability, real-student
calibration, subgroup fairness, and operational impact have not been evaluated.
Changes to these assumptions require a new versioned experiment. Observed data
and stakeholder-approved targets are needed before educational use.
