# Agriculture field visualization

This React application displays a top-down render exported from Blender and
overlays candidate crop-stress regions returned by the agriculture API.

## Run locally

Start the API from the repository root:

```bash
uvicorn apps.agriculture.backend.app.main:app --reload --port 8000
```

Then start the frontend:

```bash
cd apps/agriculture/frontend
npm install
npm run dev
```

Open `http://localhost:5173`, choose a PNG, JPEG, or TIFF render, and select
**Analyze affected areas**. Vite proxies `/api` to the API in local development.
Set `VITE_AGRICULTURE_API_URL` to override the API base URL in deployments.

## Blender export guidance

- Use a top-down orthographic camera so model tiles map predictably to field areas.
- Render to PNG for predictable browser display and avoid color adjustments after analysis.
- Keep the input below 25 MB. The current limit is intended for the baseline demo.
- The colored overlay is a screening result, not a confirmed disease diagnosis.

The API returns original image dimensions and pixel-space polygons. The viewer
uses both in a responsive SVG layer, preserving alignment as the image scales.
