import pandas as pd

from deepfake.config import load_config


def test_build_global_csv(tmp_path, monkeypatch):
    import build_metadata
    cfg = load_config()
    raw = tmp_path / "raw"; raw.mkdir()
    (raw / "List_of_testing_videos.txt").write_text("1 YouTube-real/00001.mp4\n0 Celeb-synthesis/id0_id1_0000.mp4\n")
    proc = tmp_path / "processed" / "face_videos"; proc.mkdir(parents=True)
    rows = []
    for cat, label, n in [("Celeb-real", "REAL", 30), ("YouTube-real", "REAL", 20), ("Celeb-synthesis", "FAKE", 120)]:
        for i in range(n):
            name = f"id0_id1_{i:04d}" if cat == "Celeb-synthesis" else f"{i:05d}"
            rows.append({"source_path": f"data/raw/{cat}/{name}.mp4", "face_path": f"x/{cat}/{name}.mp4",
                         "category": cat, "label": label, "num_frames": 100, "face_ratio": 1.0, "status": "ok"})
    rows.append({**rows[0], "source_path": "bad.mp4", "status": "too_few_faces"})
    pd.DataFrame(rows).to_csv(proc.parent / "preprocess_log.csv", index=False)
    cfg["paths"]["raw_celebdf"] = str(raw)
    cfg["paths"]["faces_videos"] = str(proc)
    cfg["paths"]["global_csv"] = str(tmp_path / "Global.csv")

    df = build_metadata.build(cfg)
    assert len(df) == 170
    assert set(df.split) == {"train", "val", "test"}
    assert set(df[df.split == "test"].video_id) == {"YouTube-real/00001", "Celeb-synthesis/id0_id1_0000"}
    assert set(df.label_id) == {0, 1}
    assert (tmp_path / "Global.csv").exists()
    # shuffled (not grouped by category)
    assert df.category.iloc[:20].nunique() > 1
