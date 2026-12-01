"use client";

import { useState } from "react";

export default function Timeline({ points }) {
  const [hover, setHover] = useState(null);
  const W = 800, H = 140, pad = 4;
  const bw = (W - pad * 2) / points.length;
  return (
    <div className="timeline">
      <svg viewBox={`0 0 ${W} ${H + 20}`} preserveAspectRatio="none" onMouseLeave={() => setHover(null)}>
        <line x1="0" x2={W} y1={H / 2} y2={H / 2} className="t-mid" />
        {points.map((p, i) => {
          const h = Math.max(2, p.fake_probability * H);
          const cls = p.fake_probability >= 0.7 ? "hi" : p.fake_probability >= 0.3 ? "mid" : "lo";
          return (
            <rect
              key={i}
              x={pad + i * bw + 0.5}
              y={H - h}
              width={Math.max(1, bw - 1)}
              height={h}
              className={`t-bar ${cls} ${hover === i ? "hover" : ""}`}
              onMouseEnter={() => setHover(i)}
            />
          );
        })}
        <text x="2" y={H + 16} className="t-axis">0s</text>
        <text x={W - 2} y={H + 16} className="t-axis" textAnchor="end">{points[points.length - 1].time}s</text>
      </svg>
      <div className="t-readout mono small">
        {hover !== null
          ? `t = ${points[hover].time}s · frame ${points[hover].frame} · P(fake) ${(points[hover].fake_probability * 100).toFixed(1)}%`
          : "Hover over the bars to inspect individual frames"}
      </div>
    </div>
  );
}
