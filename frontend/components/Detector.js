"use client";

import { useEffect, useRef, useState } from "react";
import { predictVideo } from "@/lib/api";
import ResultView from "./ResultView";

const ACCEPT = ".mp4,.avi,.mov,.mkv,.webm,.m4v,video/*";
const MAX_MB = 200;
const STEPS = [
  "Uploading video",
  "Splitting frames & detecting faces",
  "Cropping face-only frames (224×224)",
  "ResNeXt50 spatial features",
  "LSTM temporal analysis",
  "Computing confidence",
];

function fmtSize(b) {
  return b > 1e6 ? `${(b / 1e6).toFixed(1)} MB` : `${(b / 1e3).toFixed(0)} KB`;
}

export default function Detector() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [drag, setDrag] = useState(false);
  const [phase, setPhase] = useState("idle"); // idle | uploading | analyzing | done | error
  const [progress, setProgress] = useState(0);
  const [step, setStep] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const inputRef = useRef(null);

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);

  // fake-but-honest step ticker while the server works (server does these steps in order)
  useEffect(() => {
    if (phase !== "analyzing") return;
    setStep(1);
    const t = setInterval(() => setStep((s) => Math.min(s + 1, STEPS.length - 1)), 1600);
    return () => clearInterval(t);
  }, [phase]);

  function choose(f) {
    if (!f) return;
    setError("");
    setResult(null);
    setPhase("idle");
    if (!f.type.startsWith("video/") && !/\.(mp4|avi|mov|mkv|webm|m4v)$/i.test(f.name)) {
      setError("Please choose a video file (mp4, avi, mov, mkv, webm).");
      return;
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setError(`File is ${fmtSize(f.size)} — maximum is ${MAX_MB} MB.`);
      return;
    }
    if (preview) URL.revokeObjectURL(preview);
    setFile(f);
    setPreview(URL.createObjectURL(f));
  }

  async function analyze() {
    if (!file) return;
    setPhase("uploading");
    setProgress(0);
    setStep(0);
    setError("");
    try {
      const r = await predictVideo(file, {
        onProgress: setProgress,
        onUploaded: () => setPhase("analyzing"),
      });
      setResult(r);
      setPhase("done");
    } catch (e) {
      setError(e.message);
      setPhase("error");
    }
  }

  function reset() {
    setFile(null);
    setResult(null);
    setError("");
    setPhase("idle");
    if (preview) URL.revokeObjectURL(preview);
    setPreview(null);
    if (inputRef.current) inputRef.current.value = "";
  }

  const busy = phase === "uploading" || phase === "analyzing";

  return (
    <section className="detector">
      <div className="panel upload-panel">
        {!file ? (
          <label
            className={`dropzone ${drag ? "drag" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDrag(true);
            }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDrag(false);
              choose(e.dataTransfer.files?.[0]);
            }}
          >
            <input ref={inputRef} type="file" accept={ACCEPT} hidden onChange={(e) => choose(e.target.files?.[0])} />
            <div className="drop-icon" aria-hidden>
              <svg viewBox="0 0 48 48" width="44" height="44" fill="none" stroke="currentColor" strokeWidth="2.2">
                <rect x="5" y="11" width="30" height="26" rx="4" />
                <path d="M35 20l8-5v18l-8-5" strokeLinejoin="round" />
                <path d="M20 30V18m-5 5l5-5 5 5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </div>
            <strong>Drop a celebrity video here</strong>
            <span>or click to browse · MP4, AVI, MOV, MKV, WEBM · up to {MAX_MB} MB</span>
            <span className="hint">Best results: one clearly visible face, at least 2 seconds long.</span>
          </label>
        ) : (
          <div className="preview">
            <div className={`video-frame ${busy ? "scanning" : ""}`}>
              <video src={preview} controls muted playsInline />
              {busy && <div className="scanline" aria-hidden />}
            </div>
            <div className="file-row">
              <div>
                <div className="file-name">{file.name}</div>
                <div className="muted mono">{fmtSize(file.size)}</div>
              </div>
              <div className="actions">
                <button className="btn ghost" onClick={reset} disabled={busy}>
                  {phase === "done" ? "New video" : "Remove"}
                </button>
                {phase !== "done" && (
                  <button className="btn primary" onClick={analyze} disabled={busy}>
                    {busy ? "Analyzing…" : "Analyze video"}
                  </button>
                )}
              </div>
            </div>

            {busy && (
              <ol className="steps">
                {STEPS.map((s, i) => {
                  const done = phase === "analyzing" ? i < step : false;
                  const active = phase === "uploading" ? i === 0 : i === step;
                  return (
                    <li key={s} className={done ? "done" : active ? "active" : ""}>
                      <span className="dot" />
                      {s}
                      {i === 0 && phase === "uploading" && <span className="mono muted"> {Math.round(progress * 100)}%</span>}
                    </li>
                  );
                })}
              </ol>
            )}
          </div>
        )}
        {error && (
          <div className="alert error" role="alert">
            <b>Could not analyze.</b> {error}
          </div>
        )}
      </div>

      {result && <ResultView result={result} />}
    </section>
  );
}
