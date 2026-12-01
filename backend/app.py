"""Flask REST API for the Celebrity Deepfake Video Detection System.

Endpoints
---------
GET    /api/health            model status, device, checkpoint metrics
POST   /api/predict           multipart form-data `video` -> prediction JSON
GET    /api/history           last N predictions (sqlite)
GET    /api/history/<id>      one prediction (full JSON)
DELETE /api/history/<id>      delete one record
GET    /api/stats             counts of REAL / FAKE / uncertain predictions

Run:
  python backend/app.py                      # http://localhost:5000
  ALLOW_UNTRAINED=1 python backend/app.py    # demo mode without a trained checkpoint (random output!)

Environment variables: MODEL_PATH, PORT, CORS_ORIGINS, ALLOW_UNTRAINED, KEEP_UPLOADS, DEVICE
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, g, jsonify, request
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from deepfake.config import load_config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("api")

BACKEND_DIR = Path(__file__).resolve().parent
ALLOWED_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in {"1", "true", "yes"}


# ---------------------------------------------------------------------------
# sqlite history
# ---------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL,
    uncertain INTEGER NOT NULL,
    p_fake REAL NOT NULL,
    frames_analyzed INTEGER,
    processing_time REAL,
    thumbnail TEXT,
    result_json TEXT NOT NULL
);
"""


def create_app(predictor=None, db_path: str | Path | None = None, upload_dir: str | Path | None = None,
               load_model: bool = True) -> Flask:
    cfg = load_config()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(cfg.inference.max_upload_mb) * 1024 * 1024
    app.config["DB_PATH"] = str(db_path or BACKEND_DIR / "history.db")
    upload_dir = Path(upload_dir or BACKEND_DIR / "uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)
    origins = os.environ.get("CORS_ORIGINS", "*")

    state = {"predictor": predictor, "error": None}
    lock = threading.Lock()

    def get_predictor():
        if state["predictor"] is None and state["error"] is None:
            try:
                from deepfake.inference import Predictor
                state["predictor"] = Predictor(os.environ.get("MODEL_PATH"), cfg=cfg,
                                               device=os.environ.get("DEVICE"),
                                               allow_untrained=_env_flag("ALLOW_UNTRAINED"))
                log.info("Model ready on %s (demo=%s)", state["predictor"].device, state["predictor"].demo)
            except Exception as exc:
                state["error"] = str(exc)
                log.error("Model could not be loaded: %s", exc)
        return state["predictor"]

    # ---------------- db helpers ----------------
    def db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DB_PATH"])
            g.db.row_factory = sqlite3.Row
            g.db.executescript(SCHEMA)
        return g.db

    @app.teardown_appcontext
    def _close_db(_exc):
        conn = g.pop("db", None)
        if conn is not None:
            conn.close()

    # ---------------- CORS (no extra dependency) ----------------
    @app.after_request
    def _cors(resp):
        resp.headers["Access-Control-Allow-Origin"] = origins
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, DELETE, OPTIONS"
        return resp

    @app.errorhandler(413)
    def _too_large(_e):
        return jsonify(error=f"File too large. Maximum size is {cfg.inference.max_upload_mb} MB."), 413

    @app.errorhandler(404)
    def _nf(_e):
        return jsonify(error="Not found"), 404

    # ---------------- routes ----------------
    @app.get("/")
    def index():
        return jsonify(name="Celebrity Deepfake Video Detection API", docs="/api/health")

    @app.get("/api/health")
    def health():
        p = get_predictor()
        return jsonify(
            status="ok" if p else "model_unavailable",
            model_loaded=p is not None,
            demo_mode=bool(p and p.demo),
            device=str(p.device) if p else None,
            face_detector=p.detector.backend if p else None,
            sequence_length=p.seq_len if p else None,
            checkpoint=p.checkpoint_info if p else None,
            confidence_threshold=cfg.inference.confidence_threshold,
            max_upload_mb=cfg.inference.max_upload_mb,
            error=state["error"],
        )

    @app.route("/api/predict", methods=["POST", "OPTIONS"])
    def predict():
        if request.method == "OPTIONS":
            return ("", 204)
        file = request.files.get("video")
        if file is None or not file.filename:
            return jsonify(error="No video uploaded. Send multipart/form-data with field 'video'."), 400
        name = secure_filename(file.filename) or "video.mp4"
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED_EXT:
            return jsonify(error=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}"), 400

        p = get_predictor()
        if p is None:
            return jsonify(error="Model is not available: " + (state["error"] or "unknown error")), 503

        rid = uuid.uuid4().hex[:12]
        path = upload_dir / f"{rid}{ext}"
        file.save(path)
        try:
            threshold = request.form.get("threshold", type=float)
            with lock:  # one GPU inference at a time
                result = p.predict(path, threshold=threshold)
        except ValueError as exc:      # e.g. no face found
            return jsonify(error=str(exc)), 422
        except Exception as exc:
            log.exception("prediction failed")
            return jsonify(error=f"Could not process the video: {exc}"), 500
        finally:
            if not _env_flag("KEEP_UPLOADS"):
                path.unlink(missing_ok=True)

        result.update(id=rid, filename=file.filename,
                      created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        thumb = (result.get("face_thumbnails") or [None])[0]
        db().execute(
            "INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (rid, result["created_at"], file.filename, result["label"], result["confidence"],
             int(result["uncertain"]), result["probabilities"]["fake"], result["frames_analyzed"],
             result["processing_time_sec"], thumb, json.dumps(result)))
        db().commit()
        return jsonify(result)

    @app.get("/api/history")
    def history():
        limit = min(request.args.get("limit", 50, type=int), 500)
        rows = db().execute(
            "SELECT id, created_at, filename, label, confidence, uncertain, p_fake, frames_analyzed, "
            "processing_time, thumbnail FROM predictions ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return jsonify([{**dict(r), "uncertain": bool(r["uncertain"])} for r in rows])

    @app.get("/api/history/<rid>")
    def history_item(rid):
        r = db().execute("SELECT result_json FROM predictions WHERE id=?", (rid,)).fetchone()
        return (jsonify(json.loads(r["result_json"])) if r else (jsonify(error="Not found"), 404))

    @app.route("/api/history/<rid>", methods=["DELETE"])
    def delete_item(rid):
        cur = db().execute("DELETE FROM predictions WHERE id=?", (rid,))
        db().commit()
        return jsonify(deleted=cur.rowcount)

    @app.get("/api/stats")
    def stats():
        r = db().execute(
            "SELECT COUNT(*) total, SUM(label='REAL') real, SUM(label='FAKE') fake, "
            "SUM(uncertain) uncertain, AVG(processing_time) avg_time FROM predictions").fetchone()
        return jsonify({k: (r[k] or 0) for k in r.keys()})

    if load_model and predictor is None:
        get_predictor()     # load at start-up so the first request is fast
    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
