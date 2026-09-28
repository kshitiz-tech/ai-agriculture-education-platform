# AI Agriculture and Education Platform

This monorepo contains agriculture and education applications. The current
agriculture vertical includes a reproducible crop-stress baseline, a FastAPI
inference endpoint, and a React viewer that displays affected regions over a
top-down Blender render.

## Agriculture demo

```bash
python3 -m venv .venv
.venv/bin/pip install -r apps/agriculture/backend/requirements.txt pytest httpx
.venv/bin/uvicorn apps.agriculture.backend.app.main:app --reload --port 8000
```

In a second terminal:

```bash
cd apps/agriculture/frontend
npm install
npm run dev
```

Visit `http://localhost:5173`. See the agriculture
[frontend](apps/agriculture/frontend/README.md), [backend](apps/agriculture/backend/README.md),
and [ML baseline](apps/agriculture/ml/README.md) documentation for details.
