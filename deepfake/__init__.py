"""Celebrity Deepfake Video Detection System - core package.

Modules
-------
config         : loads config.yaml into a nested attribute dict
face_detector  : YuNet (OpenCV DNN) face detector with Haar-cascade fallback
video_utils    : frame reading, face tracking/cropping, face-only video writing
dataset        : PyTorch datasets for face videos and single frames
model          : ResNeXt50 + LSTM deepfake detector
inference      : end-to-end prediction for a raw video file
"""

__version__ = "1.0.0"
LABELS = {0: "REAL", 1: "FAKE"}
LABEL_TO_ID = {"REAL": 0, "FAKE": 1}
