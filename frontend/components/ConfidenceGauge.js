// Semi-circular gauge: needle position = P(fake). Left = real, right = fake.
export default function ConfidenceGauge({ pFake, tone }) {
  const angle = -90 + pFake * 180; // -90 (real) .. +90 (fake)
  const r = 80;
  const arc = (from, to) => {
    const a0 = ((from - 180) * Math.PI) / 180;
    const a1 = ((to - 180) * Math.PI) / 180;
    return `M ${100 + r * Math.cos(a0)} ${100 + r * Math.sin(a0)} A ${r} ${r} 0 0 1 ${100 + r * Math.cos(a1)} ${100 + r * Math.sin(a1)}`;
  };
  return (
    <div className={`gauge tone-${tone}`}>
      <svg viewBox="0 0 200 120" role="img" aria-label={`Probability fake ${(pFake * 100).toFixed(1)} percent`}>
        <path d={arc(0, 54)} className="g-real" />
        <path d={arc(54, 126)} className="g-mid" />
        <path d={arc(126, 180)} className="g-fake" />
        <g style={{ transform: `rotate(${angle}deg)`, transformOrigin: "100px 100px", transition: "transform 1s cubic-bezier(.2,.9,.3,1.2)" }}>
          <line x1="100" y1="100" x2="100" y2="32" className="needle" />
        </g>
        <circle cx="100" cy="100" r="6" className="hub" />
        <text x="22" y="117" className="g-label">REAL</text>
        <text x="178" y="117" className="g-label" textAnchor="end">FAKE</text>
      </svg>
      <div className="gauge-value mono">{(pFake * 100).toFixed(1)}%</div>
      <div className="muted small">probability fake</div>
    </div>
  );
}
