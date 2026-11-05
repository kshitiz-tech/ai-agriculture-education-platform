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

The agriculture frontend now opens on the ramie drone-video workflow. Upload a
short video to view and download an annotated MP4. The still-image workflow
remains available from the **Still image** tab. Video inference uses a dummy
YOLO-style adapter until trained ramie disease weights are supplied; see the
[backend guide](apps/agriculture/backend/README.md) for the model hook and
video limits.

Two downloaded stock clips and pre-rendered overlays are described in the [video demo guide](docs/demo-videos.md).
