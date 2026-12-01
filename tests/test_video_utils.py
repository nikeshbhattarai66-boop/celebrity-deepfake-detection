import numpy as np
import pytest

from deepfake.video_utils import (read_video_frames, spread_windows, square_crop,
                                  window_indices, write_video)


def test_square_crop_shape_and_border_padding():
    img = np.full((100, 200, 3), 255, np.uint8)
    out = square_crop(img, (-20, -20, 60, 60), margin=0.3, size=224)
    assert out.shape == (224, 224, 3)


def test_window_indices():
    assert window_indices(50, 20) == list(range(15, 35))
    assert len(window_indices(5, 20)) == 20                     # loops short clips
    for _ in range(20):
        w = window_indices(30, 20, train=True)
        assert w == list(range(w[0], w[0] + 20)) and w[-1] < 30


def test_spread_windows():
    ws = spread_windows(100, 20, 3)
    assert [w[0] for w in ws] == [0, 40, 80]
    assert spread_windows(10, 20, 3) == [window_indices(10, 20)]


def test_write_and_read_video(tmp_path):
    frames = [np.full((224, 224, 3), i * 10, np.uint8) for i in range(12)]
    p = tmp_path / "v.mp4"
    write_video(frames, p, fps=25)
    back = read_video_frames(p)
    assert back.shape == (12, 224, 224, 3)


def test_extract_face_frames_runs_on_synthetic_video(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from deepfake.face_detector import FaceDetector
    from deepfake.video_utils import extract_face_frames
    # draw a crude face so the pipeline runs end-to-end (detection may or may not fire)
    frames = []
    for i in range(30):
        f = np.full((360, 480, 3), 40, np.uint8)
        cv2.ellipse(f, (240 + i, 180), (70, 90), 0, 0, 360, (180, 200, 230), -1)
        frames.append(f)
    p = tmp_path / "face.mp4"
    write_video([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames], p)
    try:
        det = FaceDetector("haar")
    except RuntimeError as exc:
        pytest.skip(str(exc))
    res = extract_face_frames(p, det, max_frames=20)
    assert res.frames_read > 0
    assert all(fr.shape == (224, 224, 3) for fr in res.frames)
