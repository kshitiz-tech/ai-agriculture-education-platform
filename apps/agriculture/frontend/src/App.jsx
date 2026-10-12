import { useEffect, useMemo, useRef, useState } from "react";

import { analyzeRender } from "./services/api.js";
import VideoWorkspace from "./VideoWorkspace.jsx";
import { affectedPercentage, polygonPoints, severityColors } from "./utils/regions.js";

function FieldViewer({ imageUrl, prediction, overlaysVisible }) {
  if (!imageUrl) {
    return (
      <div className="viewer-empty">
        <div className="empty-icon" aria-hidden="true">⌁</div>
        <h2>Your field render will appear here</h2>
        <p>Export a top-down PNG, JPEG, or TIFF from Blender, then select it to begin.</p>
      </div>
    );
  }

  const dimensions = prediction?.image;
  return (
    <div className="render-stage">
      <img src={imageUrl} alt="Uploaded Blender field render" />
      {dimensions && overlaysVisible && (
        <svg
          className="region-overlay"
          viewBox={`0 0 ${dimensions.width} ${dimensions.height}`}
          preserveAspectRatio="xMidYMid meet"
          aria-label={`${prediction.clusters.length} affected regions`}
        >
          {prediction.clusters.map((cluster) => (
            <polygon
              key={cluster.cluster_id}
              points={polygonPoints(cluster.coordinates)}
              fill={severityColors[cluster.severity] ?? severityColors.moderate}
              fillOpacity="0.38"
              stroke={severityColors[cluster.severity] ?? severityColors.moderate}
              strokeWidth={Math.max(dimensions.width, dimensions.height) / 350}
              vectorEffect="non-scaling-stroke"
            >
              <title>
                Region {cluster.cluster_id}: {cluster.disease.replaceAll("_", " ")} ({Math.round(cluster.confidence * 100)}% confidence)
              </title>
            </polygon>
          ))}
        </svg>
      )}
    </div>
  );
}

function App() {
  const [mode, setMode] = useState("video");
  const fileInput = useRef(null);
  const [file, setFile] = useState(null);
  const [imageUrl, setImageUrl] = useState("");
  const [fieldId, setFieldId] = useState("demo-field-01");
  const [tileSize, setTileSize] = useState(128);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [overlaysVisible, setOverlaysVisible] = useState(true);

  useEffect(() => () => imageUrl && URL.revokeObjectURL(imageUrl), [imageUrl]);

  const affected = useMemo(
    () => prediction
      ? affectedPercentage(prediction.clusters, prediction.image.width, prediction.image.height)
      : 0,
    [prediction],
  );

  function selectFile(selected) {
    if (!selected) return;
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    setFile(selected);
    setImageUrl(URL.createObjectURL(selected));
    setPrediction(null);
    setError("");
  }

  async function submit(event) {
    event.preventDefault();
    if (!file) {
      setError("Select an exported Blender render first.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      setPrediction(await analyzeRender({ file, fieldId: fieldId.trim(), tileSize }));
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="Verdant home">
          <span className="brand-mark">V</span>
          <span>VERDANT <small>FIELD INTELLIGENCE</small></span>
        </a>
        <nav className="mode-nav" aria-label="Analysis mode"><button className={mode === "video" ? "selected" : ""} onClick={() => setMode("video")}>Drone video</button><button className={mode === "image" ? "selected" : ""} onClick={() => setMode("image")}>Still image</button></nav>
        <div className="status"><span /> Demo model online</div>
      </header>

      {mode === "video" ? <VideoWorkspace /> : <>
      <section className="hero">
        <div>
          <p className="eyebrow">Agriculture visualization · Issue #2</p>
          <h1>See crop stress<br />before it spreads.</h1>
          <p className="lede">Upload a top-down Blender field render. The baseline scans it tile by tile and maps possible leaf-stress regions directly onto the scene.</p>
        </div>
        <div className="metric-strip" aria-label="Analysis summary">
          <div><strong>{prediction?.clusters.length ?? "—"}</strong><span>affected regions</span></div>
          <div><strong>{prediction ? `${affected.toFixed(1)}%` : "—"}</strong><span>render coverage</span></div>
          <div><strong>{prediction ? `${prediction.image.width}×${prediction.image.height}` : "—"}</strong><span>source pixels</span></div>
        </div>
      </section>

      <section className="workspace">
        <aside className="control-panel">
          <div className="panel-heading">
            <span>01</span>
            <div><h2>Render input</h2><p>Top-down exports align best.</p></div>
          </div>
          <form onSubmit={submit}>
            <input
              ref={fileInput}
              className="visually-hidden"
              type="file"
              accept="image/png,image/jpeg,image/tiff"
              onChange={(event) => selectFile(event.target.files[0])}
            />
            <button className="upload-zone" type="button" onClick={() => fileInput.current?.click()}>
              <span className="upload-glyph">＋</span>
              <strong>{file ? file.name : "Select Blender render"}</strong>
              <small>{file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : "PNG, JPEG or TIFF · max 25 MB"}</small>
            </button>

            <label>
              Field identifier
              <input value={fieldId} maxLength="100" required onChange={(event) => setFieldId(event.target.value)} />
            </label>
            <label>
              Analysis tile
              <select value={tileSize} onChange={(event) => setTileSize(Number(event.target.value))}>
                <option value="64">64 px · detailed</option>
                <option value="128">128 px · balanced</option>
                <option value="256">256 px · fast</option>
              </select>
            </label>
            <button className="analyze-button" type="submit" disabled={loading || !file}>
              {loading ? "Scanning render…" : "Analyze affected areas"}
            </button>
            {error && <p className="error" role="alert">{error}</p>}
          </form>

          {prediction && (
            <div className="model-note">
              <span>Model</span>
              <strong>{prediction.model.name.replaceAll("_", " ")}</strong>
              <small>v{prediction.model.version} · heuristic baseline</small>
            </div>
          )}
        </aside>

        <div className="viewer-panel">
          <div className="viewer-toolbar">
            <div><span className="live-dot" /> Field canvas</div>
            <button type="button" disabled={!prediction} onClick={() => setOverlaysVisible((visible) => !visible)}>
              {overlaysVisible ? "Hide" : "Show"} affected areas
            </button>
          </div>
          <FieldViewer imageUrl={imageUrl} prediction={prediction} overlaysVisible={overlaysVisible} />
          <div className="legend">
            {Object.entries(severityColors).slice(0, 3).map(([severity, color]) => (
              <span key={severity}><i style={{ background: color }} />{severity}</span>
            ))}
            <small>Color indicates model confidence, not a confirmed diagnosis.</small>
          </div>
        </div>
      </section>
      </>}
    </main>
  );
}

export default App;
