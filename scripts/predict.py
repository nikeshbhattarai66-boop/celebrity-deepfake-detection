"""Predict whether a single video is REAL or FAKE from the command line.

Usage:
  python scripts/predict.py path/to/video.mp4
  python scripts/predict.py video.mp4 --json
"""
from __future__ import annotations

import argparse
import json

from _common import ROOT  # noqa: F401
from deepfake.inference import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", action="store_true", help="print full JSON result")
    args = ap.parse_args()

    r = Predictor(args.checkpoint, device=args.device).predict(args.video)
    if args.json:
        r.pop("face_thumbnails", None)
        print(json.dumps(r, indent=2))
        return
    print(f"\nVideo      : {args.video}")
    print(f"Prediction : {r['label']}  (confidence {r['confidence'] * 100:.1f}%)")
    print(f"P(real)={r['probabilities']['real']:.3f}   P(fake)={r['probabilities']['fake']:.3f}")
    if r["uncertain"]:
        print(f"⚠  Confidence below {r['threshold'] * 100:.0f}% - flag for human review")
    print(f"Frames analysed: {r['frames_analyzed']}   time: {r['processing_time_sec']}s   device: {r['device']}")


if __name__ == "__main__":
    main()
