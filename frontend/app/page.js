import Detector from "@/components/Detector";

export default function Home() {
  return (
    <>
      <section className="hero">
        <p className="eyebrow mono">ResNeXt50 · LSTM · Celeb-DF v2</p>
        <h1>
          Is that celebrity video <span className="hl-real">real</span> or{" "}
          <span className="hl-fake">fake</span>?
        </h1>
        <p className="lead">
          Upload a video. DeepTrace isolates the face in every frame, checks each frame for blending artefacts with a
          ResNeXt50 CNN, then follows the face through time with an LSTM to catch unnatural blinking, lip-sync and
          flicker — and tells you how confident it is.
        </p>
      </section>
      <Detector />
      <section className="features">
        <div>
          <b className="mono">01</b>
          <h4>Face-only analysis</h4>
          <p>Faces are detected, tracked and cropped to 224×224 so the model ignores the background.</p>
        </div>
        <div>
          <b className="mono">02</b>
          <h4>Spatial + temporal</h4>
          <p>ResNeXt50 sees texture artefacts; the LSTM sees inconsistencies between frames.</p>
        </div>
        <div>
          <b className="mono">03</b>
          <h4>Honest confidence</h4>
          <p>Predictions under 70% confidence are flagged for human review instead of guessed.</p>
        </div>
      </section>
    </>
  );
}
