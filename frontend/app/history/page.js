"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { deleteHistoryItem, getHistory, getStats, pct } from "@/lib/api";

export default function HistoryPage() {
  const [items, setItems] = useState(null);
  const [stats, setStats] = useState(null);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("ALL");

  const load = () =>
    Promise.all([getHistory(100), getStats()])
      .then(([h, s]) => {
        setItems(h);
        setStats(s);
      })
      .catch((e) => setError(e.message));

  useEffect(() => {
    load();
  }, []);

  async function remove(id) {
    await deleteHistoryItem(id).catch(() => {});
    load();
  }

  const shown = (items || []).filter((it) =>
    filter === "ALL" ? true : filter === "UNCERTAIN" ? it.uncertain : it.label === filter && !it.uncertain
  );

  return (
    <>
      <section className="hero small-hero">
        <p className="eyebrow mono">Analysis log</p>
        <h1>History</h1>
      </section>

      {stats && (
        <div className="stats-grid four">
          <div className="stat"><div className="muted small">Videos analysed</div><div className="stat-v mono">{stats.total}</div></div>
          <div className="stat"><div className="muted small">Real</div><div className="stat-v mono c-real">{stats.real}</div></div>
          <div className="stat"><div className="muted small">Fake</div><div className="stat-v mono c-fake">{stats.fake}</div></div>
          <div className="stat"><div className="muted small">Uncertain</div><div className="stat-v mono c-warn">{stats.uncertain}</div></div>
        </div>
      )}

      <div className="filters">
        {["ALL", "REAL", "FAKE", "UNCERTAIN"].map((f) => (
          <button key={f} className={`chip ${filter === f ? "on" : ""}`} onClick={() => setFilter(f)}>
            {f}
          </button>
        ))}
      </div>

      {error && <div className="alert error">{error}</div>}
      {items === null && !error && <p className="muted">Loading…</p>}
      {items && shown.length === 0 && (
        <div className="panel empty">
          No analyses yet. <Link href="/">Analyze a video →</Link>
        </div>
      )}

      <div className="history-list">
        {shown.map((it) => {
          const tone = it.uncertain ? "warn" : it.label === "FAKE" ? "fake" : "real";
          return (
            <div key={it.id} className={`panel h-item tone-${tone}`}>
              {it.thumbnail ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={it.thumbnail} alt="" />
              ) : (
                <div className="thumb-ph" />
              )}
              <div className="h-main">
                <Link href={`/result/${it.id}`} className="file-name">{it.filename}</Link>
                <div className="muted small mono">
                  {new Date(it.created_at).toLocaleString()} · {it.frames_analyzed} frames · {it.processing_time}s
                </div>
              </div>
              <span className={`tag ${tone}`}>{it.uncertain ? "UNCERTAIN" : it.label}</span>
              <span className="mono h-conf">{pct(it.confidence)}</span>
              <button className="btn ghost sm" onClick={() => remove(it.id)} aria-label="delete">✕</button>
            </div>
          );
        })}
      </div>
    </>
  );
}
