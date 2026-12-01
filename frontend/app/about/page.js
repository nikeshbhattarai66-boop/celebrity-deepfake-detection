export const metadata = { title: "How it works · DeepTrace" };

const PIPELINE = [
  ["User video", "MP4 / AVI / MOV upload through the web interface"],
  ["Preprocessing", "Split into frames · detect & track the face · crop face-only frames at 224×224"],
  ["Data loader", "Sequences of 20 consecutive face frames, ImageNet-normalised"],
  ["ResNeXt50 CNN", "2048-d spatial feature per frame (blending edges, texture, colour mismatch)"],
  ["LSTM", "Models how the face changes over time (blinking, lip-sync, flicker)"],
  ["Prediction + confidence", "Softmax over REAL / FAKE averaged across sequences"],
];

export default function About() {
  return (
    <>
      <section className="hero small-hero">
        <p className="eyebrow mono">Methodology</p>
        <h1>How DeepTrace works</h1>
        <p className="lead">
          A hybrid CNN–RNN: <b>ResNeXt50</b> extracts spatial features from each face frame and an <b>LSTM</b> learns the
          temporal patterns that face-swap generators struggle to reproduce consistently.
        </p>
      </section>

      <section className="panel flow">
        {PIPELINE.map(([t, d], i) => (
          <div className="flow-step" key={t}>
            <span className="mono flow-n">{String(i + 1).padStart(2, "0")}</span>
            <div>
              <h4>{t}</h4>
              <p className="muted">{d}</p>
            </div>
          </div>
        ))}
        <div className="flow-split">
          <div className="tag real">confidence ≥ 70% → REAL / FAKE verdict</div>
          <div className="tag warn">confidence &lt; 70% → flagged for human review</div>
        </div>
      </section>

      <section className="two-col">
        <div className="panel">
          <h3>Datasets</h3>
          <ul className="clean">
            <li><b>Celeb-DF v2</b> — 590 celebrity real videos, 300 YouTube real videos and 5,639 high-quality deepfakes. Official 518-video test list used for evaluation.</li>
            <li><b>CelebA</b> — 200k+ real celebrity face images, used as extra REAL faces to pretrain the ResNeXt50 backbone (Celeb-DF has ~6× more fakes than reals).</li>
          </ul>
        </div>
        <div className="panel">
          <h3>Model</h3>
          <ul className="clean mono small">
            <li>backbone: ResNeXt50_32x4d (ImageNet)</li>
            <li>features: 2048-d per frame</li>
            <li>temporal: LSTM, 512 hidden</li>
            <li>input: 20 × 3 × 224 × 224</li>
            <li>loss: cross-entropy, balanced sampling</li>
            <li>optimiser: AdamW + cosine LR, AMP</li>
          </ul>
        </div>
      </section>

      <section className="panel">
        <h3>Limitations</h3>
        <p className="muted">
          No detector is perfect. Accuracy drops on heavily compressed, very short or low-resolution clips, on videos
          with no clear frontal face, and on manipulation methods unlike those in Celeb-DF. Treat the result as
          decision support — uncertain predictions are deliberately handed to a human.
        </p>
      </section>

      <section className="panel credits">
        <div><span className="muted small">Student</span><b>Nikesh Bhattarai</b><span className="mono small">00021648</span></div>
        <div><span className="muted small">Supervisor</span><b>Er. Pratap Sapkota</b></div>
        <div><span className="muted small">Institution</span><b>Nilai University · Padmashree College</b></div>
      </section>
    </>
  );
}
