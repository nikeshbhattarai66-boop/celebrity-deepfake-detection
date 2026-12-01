"use client";

import { pct } from "@/lib/api";
import ConfidenceGauge from "./ConfidenceGauge";
import Timeline from "./Timeline";

export default function ResultView({ result: r }) {
  const tone = r.uncertain ? "warn" : r.label === "FAKE" ? "fake" : "real";
  const headline = r.uncertain
    ? "Uncertain — needs human review"
    : r.label === "FAKE"
    ? "Likely a deepfake"
    : "Likely authentic";
  const explain = r.uncertain
    ? `The model leans ${r.label} but its confidence (${pct(r.confidence)}) is below the ${pct(r.threshold, 0)} threshold, so this video should be checked by a person.`
    : r.label === "FAKE"
    ? "The facial texture and/or the movement of the face across frames show patterns typical of AI face-swapping."
    : "No significant spatial artefacts or frame-to-frame inconsistencies were found in the face.";

  return (
    <section className={`panel result tone-${tone}`}>
      {r.demo_mode && (
        <div className="alert warn">
          <b>Demo mode:</b> the server is running an untrained model, so this output is random. Train the model and
          place <code>best_model.pt</code> in <code>checkpoints/</code>.
        </div>
      )}
      <div className="result-top">
        <ConfidenceGauge pFake={r.probabilities.fake} tone={tone} />
        <div className="verdict">
          <span className={`tag ${tone}`}>{r.uncertain ? "UNCERTAIN" : r.label}</span>
          <h2>{headline}</h2>
          <p className="muted">{explain}</p>
          <div className="prob-bars">
            <ProbBar label="Real" value={r.probabilities.real} cls="real" />
            <ProbBar label="Fake" value={r.probabilities.fake} cls="fake" />
          </div>
        </div>
      </div>

      <div className="stats-grid">
        <Stat k="Confidence" v={pct(r.confidence)} />
        <Stat k="Frames analysed" v={r.frames_analyzed} />
        <Stat k="Face detection" v={pct(r.face_detection_rate, 0)} />
        <Stat k="Sequences (×frames)" v={`${r.windows.length} × ${r.sequence_length}`} />
        <Stat k="Processing time" v={`${r.processing_time_sec}s`} />
        <Stat k="Device" v={r.device} />
      </div>

      {r.face_thumbnails?.length > 0 && (
        <div className="block">
          <h3>Faces the model looked at</h3>
          <div className="faces">
            {r.face_thumbnails.map((src, i) => (
              // eslint-disable-next-line @next/next/no-img-element
              <img key={i} src={src} alt={`face crop ${i + 1}`} />
            ))}
          </div>
        </div>
      )}

      {r.timeline?.length > 1 && (
        <div className="block">
          <h3>Frame-by-frame suspicion</h3>
          <p className="muted small">
            LSTM output at each time-step: higher bars mean that moment looks more manipulated.
          </p>
          <Timeline points={r.timeline} />
        </div>
      )}
    </section>
  );
}

function ProbBar({ label, value, cls }) {
  return (
    <div className="prob">
      <span>{label}</span>
      <div className="bar">
        <div className={`fill ${cls}`} style={{ width: `${value * 100}%` }} />
      </div>
      <span className="mono">{pct(value)}</span>
    </div>
  );
}

function Stat({ k, v }) {
  return (
    <div className="stat">
      <div className="muted small">{k}</div>
      <div className="mono stat-v">{v}</div>
    </div>
  );
}
