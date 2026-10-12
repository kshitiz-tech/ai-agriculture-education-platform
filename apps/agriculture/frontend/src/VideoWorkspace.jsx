import { useEffect, useRef, useState } from "react";
import { analyzeVideo, videoUrl } from "./services/api.js";

export default function VideoWorkspace() {
  const input = useRef(null);
  const [file, setFile] = useState(null);
  const [sourceUrl, setSourceUrl] = useState("");
  const [fieldId, setFieldId] = useState("ramie-field-01");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [showOriginal, setShowOriginal] = useState(false);
  useEffect(() => () => { if (sourceUrl) URL.revokeObjectURL(sourceUrl); }, [sourceUrl]);

  function selectFile(selected) {
    if (!selected) return;
    setFile(selected);
    setSourceUrl(URL.createObjectURL(selected));
    setResult(null);
    setError("");
    setShowOriginal(false);
  }

  async function submit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    try { setResult(await analyzeVideo({ file, fieldId: fieldId.trim() })); }
    catch (requestError) { setError(requestError.message); }
    finally { setLoading(false); }
  }

  const regions = result?.sampled_frames.reduce((sum, sample) => sum + sample.clusters.length, 0) ?? 0;
  const displayUrl = result && !showOriginal ? videoUrl(result.annotated_video_url) : sourceUrl;
  return <>
    <section className="hero video-hero">
      <div><p className="eyebrow">Ramie field · drone video demo</p><h1>See disease risk<br />in motion.</h1>
        <p className="lede">Upload drone footage of a ramie field. The app extracts image frames, runs a YOLO-style dummy detector, and renders the predicted areas over the video.</p></div>
      <div className="metric-strip" aria-label="Video analysis summary">
        <div><strong>{result?.sampled_frames.length ?? "—"}</strong><span>frames analyzed</span></div>
        <div><strong>{result?.video.duration_seconds ?? "—"}</strong><span>seconds</span></div>
        <div><strong>{result ? regions : "—"}</strong><span>detections</span></div>
      </div>
    </section>
    <section className="workspace">
      <aside className="control-panel">
        <div className="panel-heading"><span>01</span><div><h2>Drone footage</h2><p>Top-down ramie footage works best.</p></div></div>
        <form onSubmit={submit}>
          <input ref={input} className="visually-hidden" type="file" accept="video/mp4,video/quicktime,video/webm,.mov" onChange={(event) => selectFile(event.target.files[0])} />
          <button className="upload-zone" type="button" onClick={() => input.current?.click()}><span className="upload-glyph">＋</span><strong>{file ? file.name : "Select drone video"}</strong><small>{file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : "MP4, MOV, WebM · 30 sec · 60 MB max"}</small></button>
          <label>Field identifier<input value={fieldId} maxLength="100" required onChange={(event) => setFieldId(event.target.value)} /></label>
          <button className="analyze-button" type="submit" disabled={loading || !file}>{loading ? "Processing video…" : "Analyze ramie field"}</button>
          {loading && <p className="processing" role="status">Extracting frames, detecting regions, and rendering video. This may take a minute.</p>}
          {error && <p className="error" role="alert">{error}</p>}
        </form>
        {result && <div className="model-note"><span>Model</span><strong>{result.model.name.replaceAll("_", " ")}</strong><small>{result.model.type} · one frame sampled per second</small></div>}
      </aside>
      <div className="viewer-panel">
        <div className="viewer-toolbar"><div><span className="live-dot" /> Video canvas</div><button type="button" disabled={!result} onClick={() => setShowOriginal((value) => !value)}>{showOriginal ? "Show analysis" : "Show original"}</button></div>
        <div className="video-stage">{displayUrl ? <video key={displayUrl} src={displayUrl} controls playsInline preload="metadata" aria-label={showOriginal ? "Original drone video" : "Annotated drone video"} /> : <div className="viewer-empty"><div className="empty-icon" aria-hidden="true">▶</div><h2>Your drone analysis will appear here</h2><p>Choose a short ramie field video to see suspected disease areas.</p></div>}</div>
        <div className="legend video-legend"><span><i style={{ background: "#ffb040" }} />moderate</span><span><i style={{ background: "#f15c45" }} />high</span><small>Dummy model output; not a diagnosis.</small></div>
      </div>
    </section>
    {result && <section className="video-results"><div><p className="eyebrow">02 · Output</p><h2>Annotated footage is ready</h2><p>{result.video.frame_count} video frames rendered · {result.sampled_frames.length} images analyzed · {result.video.width}×{result.video.height}px</p></div><a className="download-button" href={videoUrl(result.annotated_video_url)} download>Download annotated MP4 ↓</a></section>}
  </>;
}
