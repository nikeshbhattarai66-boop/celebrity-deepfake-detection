"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { getHealth } from "@/lib/api";

const LINKS = [
  { href: "/", label: "Analyze" },
  { href: "/history", label: "History" },
  { href: "/about", label: "How it works" },
];

export default function Navbar() {
  const path = usePathname();
  const [health, setHealth] = useState(null);

  useEffect(() => {
    let alive = true;
    const check = () =>
      getHealth()
        .then((h) => alive && setHealth(h))
        .catch(() => alive && setHealth({ status: "offline" }));
    check();
    const t = setInterval(check, 15000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  const status = !health
    ? { cls: "pending", text: "connecting" }
    : health.status === "offline"
    ? { cls: "bad", text: "server offline" }
    : !health.model_loaded
    ? { cls: "bad", text: "model not loaded" }
    : health.demo_mode
    ? { cls: "warn", text: "demo model" }
    : { cls: "ok", text: `model ready · ${health.device}` };

  return (
    <header className="nav">
      <div className="container nav-inner">
        <Link href="/" className="brand">
          <span className="brand-mark" aria-hidden>
            <span />
          </span>
          Deep<b>Trace</b>
        </Link>
        <nav className="nav-links">
          {LINKS.map((l) => (
            <Link key={l.href} href={l.href} className={path === l.href ? "active" : ""}>
              {l.label}
            </Link>
          ))}
        </nav>
        <span className={`status-pill ${status.cls}`} title={health?.error || ""}>
          <i /> {status.text}
        </span>
      </div>
    </header>
  );
}
