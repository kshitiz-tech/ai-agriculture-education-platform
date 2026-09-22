# Team Ownership

## Workstream Assignments

| Workstream | Primary Owner |
|---|---|
| Agriculture ML | @kshitiz-tech |
| Agriculture Application | @msarimn |
| Education AI / Time-Series ML | @hushaymadzingira |
| Education Application | @MdSafwanBinRashid |
| Platform / DevOps | @raybeennaan |

## Agriculture ML — @kshitiz-tech

Responsibilities:

- Drone imagery ingestion and preprocessing
- Agricultural image processing
- Plant disease detection
- Incipient disease detection
- Field segmentation
- Disease-region clustering
- ML model training
- Model evaluation
- Experiment tracking
- Inference pipeline
- Integration of trained models with the agriculture backend

Primary directories:

- `apps/agriculture/ml/`
- `data/agriculture/`
- `models/agriculture/`
- `tests/agriculture/ml/`

## Agriculture Application — @msarimn

Responsibilities:

- Farmer-facing frontend
- Agriculture backend APIs
- Dashboard development
- Integration with Agriculture ML inference endpoints

Primary directories:

- `apps/agriculture/frontend/`
- `apps/agriculture/backend/`
- `apps/agriculture/dashboard/`

## Education AI / Time-Series ML — @hushaymadzingira

Responsibilities:

- Time-series preprocessing
- Educational AI models
- Learning-outcome prediction
- Model evaluation
- Education ML experiments

Primary directories:

- `apps/education/ml/`
- `data/education/`
- `models/education/`
- `tests/education/ml/`

## Education Application — @MdSafwanBinRashid

Responsibilities:

- Education frontend
- Education backend APIs
- Student/instructor interfaces
- Integration with education AI models

Primary directories:

- `apps/education/frontend/`
- `apps/education/backend/`

## Platform / DevOps — @raybeennaan

Responsibilities:

- Shared services
- Infrastructure
- CI/CD
- GitHub Actions
- Integration tests
- Developer tooling
- Deployment configuration

Primary directories:

- `shared/`
- `infrastructure/`
- `scripts/`
- `tests/`
- `.github/workflows/`

## Collaboration Rules

1. Do not push feature work directly to `main`.
2. Create a branch for each task or issue.
3. Open a pull request before merging.
4. Request review from the relevant CODEOWNER.
5. CI must pass before merge.
6. Never commit API keys, secrets, credentials, or `.env` files.
7. Do not commit large datasets or trained model binaries directly to Git.
8. ML experiments must record dataset version, parameters, metrics, and reproducibility information.
9. Contributors may work outside their primary workstream, but the relevant owner should review the change.
10. Architectural changes affecting multiple workstreams should be reviewed by all affected owners.
