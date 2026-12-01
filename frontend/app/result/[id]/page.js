"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useState } from "react";
import ResultView from "@/components/ResultView";
import { getHistoryItem } from "@/lib/api";

export default function ResultPage() {
  const { id } = useParams();
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    getHistoryItem(id).then(setResult).catch((e) => setError(e.message));
  }, [id]);

  return (
    <>
      <section className="hero small-hero">
        <p className="eyebrow mono">
          <Link href="/history">← History</Link>
        </p>
        <h1 className="break">{result?.filename || "Result"}</h1>
        {result && <p className="muted mono small">{new Date(result.created_at).toLocaleString()} · id {result.id}</p>}
      </section>
      {error && <div className="alert error">{error}</div>}
      {!result && !error && <p className="muted">Loading…</p>}
      {result && <ResultView result={result} />}
    </>
  );
}
