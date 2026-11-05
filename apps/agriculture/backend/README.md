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

## Analyze a ramie drone video

Upload an MP4, MOV, or WebM file (up to 30 seconds, 60 MB, 1080p, 60 fps):

```bash
curl -X POST http://localhost:8000/api/v1/videos/analyze \
  -F 'field_id=ramie-field-01' \
  -F 'video=@/path/to/ramie-drone.mp4'
```

The response includes the sampled frame timestamps, YOLO-style detection boxes,
model metadata, and `annotated_video_url`. Open or download that URL to view
the rendered MP4. The server samples one frame per second for inference and
draws the latest prediction on every output video frame. Video results are
stored in the system temporary directory and removed after 24 hours when a
new upload arrives. The generated MP4 does not include the original audio.

By default the detector is a **dummy YOLO adapter**: it produces bounding boxes
from simple color cues and labels them `suspected_ramie_disease`. It does not
identify a confirmed disease. To use trained ramie YOLO weights, install
`ultralytics` and set `AGRICULTURE_YOLO_WEIGHTS=/path/to/weights.pt`. The
upload, frame extraction, response, and rendering pipeline then stays the same.
