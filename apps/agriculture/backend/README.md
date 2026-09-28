# Agriculture API

The API accepts an exported Blender field render and returns crop-stress
regions using the reproducible color-stress baseline.

## Run

From the repository root:

```bash
pip install -r apps/agriculture/backend/requirements.txt
uvicorn apps.agriculture.backend.app.main:app --reload --port 8000
```

## Analyze a render

```bash
curl -X POST http://localhost:8000/api/v1/predictions/analyze \
  -F 'field_id=demo-field-01' \
  -F 'tile_size=128' \
  -F 'image=@/path/to/blender-render.png'
```

Accepted formats are PNG, JPEG, and TIFF. Uploads are capped at 25 MB and are
deleted from temporary storage immediately after inference. API documentation
is available at `http://localhost:8000/docs` while the service is running.
