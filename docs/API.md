# REST API (Flask, default http://localhost:5000)

## GET /api/health
```json
{ "status": "ok", "model_loaded": true, "demo_mode": false, "device": "cuda",
  "face_detector": "yunet", "sequence_length": 20,
  "checkpoint": {"path": "checkpoints/best_model.pt", "epoch": 31, "val_accuracy": 0.96, "val_auc": 0.98},
  "confidence_threshold": 0.7, "max_upload_mb": 200, "error": null }
```

## POST /api/predict
`multipart/form-data` with field **video** (mp4/avi/mov/mkv/webm/m4v, ≤ 200 MB). Optional field `threshold` (0–1).

```bash
curl -F "video=@sample.mp4" http://localhost:5000/api/predict
```
Response
```json
{
  "id": "3f9c0a1b2c3d", "filename": "sample.mp4", "created_at": "2026-07-01T10:00:00+00:00",
  "label": "FAKE", "label_id": 1, "confidence": 0.9412,
  "probabilities": {"real": 0.0588, "fake": 0.9412},
  "threshold": 0.7, "uncertain": false, "verdict": "FAKE video",
  "windows":  [{"start_frame": 0, "fake_probability": 0.93}, ...],
  "timeline": [{"frame": 0, "time": 0.0, "fake_probability": 0.88}, ...],
  "face_thumbnails": ["data:image/jpeg;base64,..."],
  "video": {"fps": 30.0, "frame_count": 450, "width": 1280, "height": 720, "duration_sec": 15.0},
  "frames_analyzed": 150, "face_detection_rate": 0.987, "sequence_length": 20,
  "detector": "yunet", "device": "cuda", "demo_mode": false, "processing_time_sec": 3.4
}
```
Errors: `400` bad/missing file · `413` too large · `422` no face found · `503` model not loaded · `500` processing error.

## GET /api/history?limit=50
List of past predictions (id, created_at, filename, label, confidence, uncertain, p_fake, frames_analyzed, processing_time, thumbnail).

## GET /api/history/{id}  ·  DELETE /api/history/{id}
Full stored result / delete it.

## GET /api/stats
`{"total": 12, "real": 5, "fake": 6, "uncertain": 1, "avg_time": 3.1}`
