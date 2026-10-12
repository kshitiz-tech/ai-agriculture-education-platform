const API_BASE_URL = import.meta.env.VITE_AGRICULTURE_API_URL ?? "/api/v1";

export async function analyzeRender({ file, fieldId, tileSize = 128 }) {
  const body = new FormData();
  body.append("image", file);
  body.append("field_id", fieldId);
  body.append("tile_size", String(tileSize));

  const response = await fetch(`${API_BASE_URL}/predictions/analyze`, {
    method: "POST",
    body,
  });

  if (!response.ok) {
    let message = "The render could not be analyzed.";
    try {
      const error = await response.json();
      message = error.detail ?? message;
    } catch {
      // Preserve the useful default when an upstream proxy returns non-JSON.
    }
    throw new Error(message);
  }

  return response.json();
}

export function videoUrl(path) {
  return `${API_BASE_URL.replace(/\/$/, "")}${path.replace(/^\/api\/v1/, "")}`;
}

export async function analyzeVideo({ file, fieldId }) {
  const body = new FormData();
  body.append("video", file);
  body.append("field_id", fieldId);
  const response = await fetch(`${API_BASE_URL}/videos/analyze`, { method: "POST", body });
  if (!response.ok) {
    let message = "The video could not be analyzed.";
    try { message = (await response.json()).detail ?? message; } catch { /* Keep default. */ }
    throw new Error(message);
  }
  return response.json();
}
