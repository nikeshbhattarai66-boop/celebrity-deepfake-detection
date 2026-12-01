import io

import pytest

from app import create_app


class FakePredictor:
    demo = False
    device = "cpu"
    seq_len = 20
    checkpoint_info = {"epoch": 1}

    class detector:
        backend = "haar"

    def predict(self, path, threshold=None):
        if "noface" in str(path):
            raise ValueError("No clear face was detected")
        return {"label": "FAKE", "label_id": 1, "confidence": 0.91, "uncertain": False, "threshold": 0.7,
                "probabilities": {"real": 0.09, "fake": 0.91}, "frames_analyzed": 60,
                "processing_time_sec": 1.2, "face_thumbnails": ["data:image/jpeg;base64,AAA"],
                "windows": [], "timeline": []}


@pytest.fixture
def client(tmp_path):
    app = create_app(predictor=FakePredictor(), db_path=tmp_path / "h.db", upload_dir=tmp_path / "up")
    return app.test_client()


def test_health(client):
    r = client.get("/api/health").get_json()
    assert r["model_loaded"] and r["status"] == "ok"


def test_predict_and_history(client):
    r = client.post("/api/predict", data={"video": (io.BytesIO(b"x" * 100), "clip.mp4")},
                    content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["label"] == "FAKE" and body["id"]
    hist = client.get("/api/history").get_json()
    assert len(hist) == 1 and hist[0]["filename"] == "clip.mp4"
    assert client.get(f"/api/history/{body['id']}").get_json()["confidence"] == 0.91
    assert client.get("/api/stats").get_json()["fake"] == 1
    assert client.delete(f"/api/history/{body['id']}").get_json()["deleted"] == 1


def test_rejects_bad_extension(client):
    r = client.post("/api/predict", data={"video": (io.BytesIO(b"x"), "a.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400


def test_missing_file(client):
    assert client.post("/api/predict").status_code == 400
