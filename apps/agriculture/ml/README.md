# Agriculture ML Baseline

This module establishes the first reproducible Agriculture ML pipeline for drone imagery.
It intentionally does not attempt a final disease model. The current baseline uses a
transparent color-stress heuristic so preprocessing, inference contracts, and tests can
stabilize before model training begins.

## Expected Drone Imagery Input

- File types: JPEG, PNG, or TIFF
- Color: RGB-compatible drone imagery
- Storage: large raw imagery belongs outside Git, under cloud or local data storage
- Local data layout:
  - `data/agriculture/raw/`
  - `data/agriculture/processed/`
  - `data/agriculture/annotations/`
  - `data/agriculture/metadata/`

Each dataset should record source, collection date, license, image resolution, annotation
method, preprocessing steps, and dataset version.

## Pipeline

1. Validate drone image path, extension, format, and dimensions.
2. Load imagery as RGB.
3. Split the image into deterministic square tiles.
4. Normalize tile pixels to the `0.0-1.0` range.
5. Run the `color_stress_baseline` heuristic.
6. Return a structured prediction contract for backend integration.

## Baseline Selection

The initial baseline is `ColorStressBaselineDetector`. It flags tiles where green reflectance
is low relative to red and blue channels. This is a simple comparison point, not a claim of
production disease diagnosis. Future learned models should report precision, recall, F1,
IoU, false positive rate, and false negative rate against a versioned dataset.

## Inference Contract

```json
{
  "field_id": "field_001",
  "image_id": "drone_image_001",
  "image": {
    "width": 4096,
    "height": 4096,
    "format": "PNG"
  },
  "model": {
    "name": "color_stress_baseline",
    "version": "0.1.0",
    "dataset_version": "not_trained_baseline",
    "seed": 42
  },
  "clusters": [
    {
      "cluster_id": 1,
      "disease": "possible_leaf_stress",
      "confidence": 0.84,
      "severity": "incipient",
      "coordinates": [
        {"x": 0, "y": 0},
        {"x": 256, "y": 0},
        {"x": 256, "y": 256},
        {"x": 0, "y": 256}
      ],
      "affected_area_m2": null,
      "source_tile_id": "tile_0000"
    }
  ]
}
```

The image dimensions and each cluster's pixel coordinates form the frontend
overlay contract. The UI uses them as an SVG view box, so affected regions
remain aligned with the Blender render at every responsive display size.

## Run Locally

Install the agriculture ML dependency:

```bash
python -m pip install -r apps/agriculture/ml/requirements.txt
```

Run preprocessing tests:

```bash
python -m pytest tests/agriculture/ml
```

Example Python usage:

```python
from apps.agriculture.ml.inference.predict import predict_disease_regions

result = predict_disease_regions(
    image_path="data/agriculture/raw/example.png",
    field_id="field_001",
)
```
