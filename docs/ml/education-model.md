# Education ML handoff

The pilot predicts a student's learning-status category fourteen days ahead from
quiz scores, attendance, and engagement histories. It implements
[Education ML issue #4](https://github.com/kshitiz-tech/ai-agriculture-education-platform/issues/4)
on `feat/education-ml-baseline`, targeting the `develop` integration branch.

The [Education ML guide](../../apps/education/ml/README.md) contains setup,
generation, training, evaluation, inference, validation behavior, category rules,
limitations, and the backend integration example. The
[experiment record](../../apps/education/ml/experiments/EDU-EXP-001.md) records
the held-out synthetic results and reproducibility details.

## Application boundary

The callable `apps.education.ml.inference.predict.predict_outcome` accepts the
request dictionary defined in [the API contract](../API_CONTRACTS.md) and returns
the exact response shape. It has a locally trained multinomial logistic model,
cached artifact loading, maximum predicted probability confidence, and independent
signal-trend interpretation. Backend request and response schemas are exercised
by an isolated HTTP adapter test.

Safwan's existing application still serves the mock at
`apps/education/backend/app/api/routes/predictions.py`. Connecting the documented
adapter is the application owner's next integration step. The current endpoint
test explicitly expects fixed mock values. Its intended assertion update belongs
with that integration. The ML work has no frontend dependency.

The fetched `develop` branch contains the Education backend tests and frontend
placeholders. `main` contains the React implementation and CORS configuration.
The team will need to reconcile those branches for end-to-end UI verification.

## File manifest

Modified existing files are `.gitignore`,
`apps/education/ml/inference/predict.py`,
`apps/education/ml/models/baseline.py`,
`apps/education/ml/preprocessing/feature_engineering.py`,
`apps/education/ml/preprocessing/timeseries_cleaning.py`,
`apps/education/ml/training/train.py`,
`apps/education/ml/training/evaluate.py`,
`docs/ml/education-model.md`, and `models/education/README.md`.

New files are `apps/education/ml/README.md`,
`apps/education/ml/artifacts.py`, `apps/education/ml/config.py`,
`apps/education/ml/schemas.py`, `apps/education/ml/requirements.txt`,
`apps/education/ml/requirements-dev.txt`,
`apps/education/ml/training/synthetic_data.py`,
`apps/education/ml/experiments/EDU-EXP-001.md`,
`tests/education/ml/conftest.py`,
`tests/education/ml/test_preprocessing.py`,
`tests/education/ml/test_training.py`,
`tests/education/ml/test_inference.py`, and
`tests/education/ml/fixtures/request.json`.

## Review and publishing

Read and review the diff before committing. Commands below operate from the
repository root and stage only this Education ML work.

```bash
git status --short --branch
git diff --check
git diff --stat
git diff
git ls-files --others --exclude-standard
git add .gitignore apps/education/ml tests/education/ml docs/ml/education-model.md models/education/README.md
git diff --cached --check
git diff --cached --stat
git diff --cached
git commit -m "feat: add reproducible synthetic Education ML baseline"
git push -u origin feat/education-ml-baseline
gh pr create --base develop --head feat/education-ml-baseline --fill
```

Include issue #4, the verification results, and the synthetic-data limitations
when editing the pull request description using the repository's PR template.

If GitHub reports repository access errors, select the authorized account with
`gh auth switch --hostname github.com --user hushaymadzingira` before publishing.
The implementation session fetched with that existing account without changing
the globally active account.

## Teams message

Safwan, the Education ML baseline is implemented and tested locally. It trains a
multinomial logistic regression model on reproducible synthetic student histories
for a two-week learning-status prediction. The response matches our API contract.
You can call `predict_outcome(payload.model_dump())` from
`apps.education.ml.inference.predict` after running the generation and training
commands in the ML README. The guide includes a route adapter with error handling.
Your endpoint currently serves its mock, so connecting the adapter is the next
application step. The experiment metrics describe synthetic data only. The work
is on local branch `feat/education-ml-baseline` and awaits review and publishing.
