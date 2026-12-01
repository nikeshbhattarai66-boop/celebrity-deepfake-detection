# Celebrity Deepfake Video Detection System using ResNeXt and LSTM

**Student:** Nikesh Bhattarai (00021648) · **Supervisor:** Er. Pratap Sapkota · **Coordinator:** Bivesh Lamsal
Nilai University · Padmashree College · EC3319 Capstone Project

A hybrid **ResNeXt50 (spatial) + LSTM (temporal)** deepfake detector trained on **Celeb-DF v2**
(with **CelebA** as extra real faces), served by a **Flask** REST API and a **Next.js (React)** web app
that returns *REAL / FAKE* with a confidence score and flags low-confidence cases for human review.

```
User video ─► Preprocessing ─► Data loader ─► ResNeXt50 CNN ─► LSTM ─► Prediction + confidence
             (frames, face-only     (20-frame       (2048-d per      (temporal      ≥70% → REAL / FAKE
              crops 224×224)         sequences)       frame)          patterns)     <70% → human review
```

---

## 1. Project structure

```
celebrity-deepfake-detection/
├── config.yaml                 all paths + hyper-parameters
├── requirements.txt
├── deepfake/                   core Python package
│   ├── config.py               config loader, device selection (CUDA / Apple MPS / CPU)
│   ├── face_detector.py        YuNet (OpenCV DNN) face detector + Haar fallback
│   ├── video_utils.py          frame reading, face tracking & cropping, face-only video writer
│   ├── dataset.py              PyTorch datasets, augmentation, balanced sampler
│   ├── model.py                ResNeXt50 + LSTM model, checkpoint helpers
│   ├── training.py             train / eval loops, metrics, early stopping
│   └── inference.py            video → prediction (used by API, CLI, notebooks)
├── scripts/
│   ├── download_datasets.py    Kaggle download (Celeb-DF v2 + CelebA)
│   ├── preprocess_celebdf.py   face extraction → face-only videos (+ builds Global.csv)
│   ├── preprocess_celeba.py    CelebA face crops
│   ├── build_metadata.py       data/Global.csv (all videos + labels, shuffled, split)
│   ├── pretrain_frames.py      stage 1 (optional): frame-level ResNeXt50 pretraining
│   ├── train.py                stage 2: ResNeXt50 + LSTM training
│   ├── evaluate.py             test metrics, confusion matrix, ROC curve
│   └── predict.py              predict one video from the terminal
├── notebooks/                  01 exploration · 02 preprocessing · 03 training · 04 evaluation
├── backend/app.py              Flask REST API (+ sqlite prediction history)
├── frontend/                   Next.js web application
├── tests/                      pytest unit tests
├── docs/API.md                 API reference
├── data/  checkpoints/  results/  weights/
└── run_backend.(sh|bat)  run_frontend.(sh|bat)
```

## 2. Requirements

| | |
|---|---|
| OS | Windows / Linux / macOS |
| Python | 3.12 |
| GPU | NVIDIA GPU with CUDA 12.8 (≥ 8 GB VRAM recommended) — Apple Silicon (MPS) and CPU also work, slower |
| RAM | 8 GB min, 16 GB recommended |
| Disk | ~25 GB (datasets + processed faces) |
| Node.js | 18.18+ (20 LTS recommended) for the frontend |

## 3. Installation

```bash
cd celebrity-deepfake-detection
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate

# PyTorch with CUDA 12.8 (NVIDIA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# (Mac / CPU: pip install torch torchvision)

pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 4. Datasets

1. Create a Kaggle API token (Kaggle → Settings → API → *Create New Token*) and save
   `kaggle.json` to `~/.kaggle/` (Windows: `C:\Users\<you>\.kaggle\`).
2. Download both datasets:
   ```bash
   python scripts/download_datasets.py
   ```
   * Celeb-DF v2 → `data/raw/celeb-df-v2/` (Celeb-real, YouTube-real, Celeb-synthesis, List_of_testing_videos.txt)
   * CelebA → `data/raw/celeba/`

   Manual alternative: download the zips from the Kaggle pages and extract them into those folders.
   See `data/README.md` for the expected layout.

## 5. Pipeline — step by step

```bash
# 5.1  Face extraction (Celeb-DF v2) → data/processed/face_videos + data/Global.csv
python scripts/preprocess_celebdf.py --workers 8
#      quick test first:  python scripts/preprocess_celebdf.py --limit 50

# 5.2  CelebA face crops (extra REAL faces)
python scripts/preprocess_celeba.py            # 20,000 images by default

# 5.3  Stage 1 (optional, recommended): frame-level ResNeXt50 pretraining
python scripts/pretrain_frames.py

# 5.4  Stage 2: ResNeXt50 + LSTM training  (40 epochs, early stopping)
python scripts/train.py
#      sanity check: python scripts/train.py --quick
#      low VRAM:     python scripts/train.py --batch-size 2 --seq-len 16
#      resume:       python scripts/train.py --resume checkpoints/last_model.pt

# 5.5  Evaluation on the official Celeb-DF v2 test list (518 videos)
python scripts/evaluate.py

# 5.6  Predict a single video
python scripts/predict.py path/to/video.mp4
```

Outputs: `checkpoints/best_model.pt`, `results/history.csv`, `results/training_curves.png`,
`results/test_metrics.json`, `results/confusion_matrix.png`, `results/roc_curve.png`.

The same steps are available interactively in `notebooks/` (`jupyter lab`).

### Approximate run times (RTX 3060 12 GB)
| step | time |
|---|---|
| face extraction, all 6,529 videos, 8 workers | 2–4 h |
| stage 1 pretraining, 5 epochs | ~1 h |
| stage 2 training, per epoch | 15–25 min |

### 5.7  Training on Kaggle (no dataset download, free GPU)
Use `kaggle/train_on_kaggle.ipynb`: upload it to Kaggle, add this project zip + `reubensuju/celeb-df-v2`
+ `jessicali9530/celeba-dataset` as inputs, choose **GPU T4 x2**, run it, and download
`deepfake_outputs.zip`. Unzip it into the project folder so `checkpoints/best_model.pt` and
`results/` are in place. Instructions are inside the notebook.

## 6. Run the web application

**Terminal 1 — backend (Flask, port 5000)**
```bash
python backend/app.py          # or ./run_backend.sh / run_backend.bat
```
**Terminal 2 — frontend (Next.js, port 3000)**
```bash
cd frontend
cp .env.local.example .env.local   # Windows: copy .env.local.example .env.local
npm install
npm run dev                        # or ./run_frontend.sh / run_frontend.bat
```
Open **http://localhost:3000**, upload a video and get the verdict.

Pages: **Analyze** (upload, live progress, verdict gauge, probabilities, face crops, frame-by-frame
suspicion timeline) · **History** (all previous analyses, filters, statistics) · **How it works**.

> **No trained model yet?** `ALLOW_UNTRAINED=1 python backend/app.py` starts the server with an
> untrained network so you can try the interface. The UI shows a *demo mode* warning and the
> predictions are meaningless until you train.

Backend environment variables: `MODEL_PATH`, `PORT`, `DEVICE` (cuda/mps/cpu), `CORS_ORIGINS`,
`KEEP_UPLOADS=1`, `ALLOW_UNTRAINED=1`. API reference: `docs/API.md`.

## 7. Model details

| component | setting |
|---|---|
| face detector | OpenCV YuNet (auto-downloaded, 230 KB) → Haar cascade fallback; EMA-smoothed tracking |
| input | 20 consecutive face frames, 224×224, ImageNet normalisation |
| spatial | ResNeXt50_32x4d (ImageNet pretrained) → 2048-d per frame |
| temporal | LSTM, 1 layer, 512 hidden → mean over time → dropout 0.4 → FC (2) |
| loss / optim | cross-entropy (label smoothing 0.05), AdamW, backbone LR 2e-5, head LR 1e-4, cosine schedule, AMP |
| imbalance | Celeb-DF has ~6× more fakes → weighted random sampler (50/50 batches) |
| augmentation | same flip / brightness / contrast / JPEG / blur on every frame of a clip |
| backbone warm-up | backbone frozen for the first 2 epochs |
| inference | 3 sequences spread over the video, probabilities averaged; confidence < 70 % → "uncertain" |
| CelebA use | stage-1 frame pretraining as extra REAL faces, sampled 50 % fake / 25 % real video / 25 % CelebA |

Data split: official Celeb-DF v2 test list (518 videos) for **test**, 15 % stratified **val**, rest **train**.
`data/Global.csv` holds every usable video path with its label, shuffled.

## 8. Tests

```bash
pytest -q
```

## 9. Troubleshooting

| problem | fix |
|---|---|
| `CUDA out of memory` | `--batch-size 2 --seq-len 16`, or set `amp: true` |
| `No face detector available` | install `opencv-python>=4.9,<5`, or download the YuNet onnx into `weights/` |
| Windows `DataLoader` worker errors | set `training.num_workers: 0` in `config.yaml` |
| frontend shows *server offline* | start the backend first; check `NEXT_PUBLIC_API_URL` in `frontend/.env.local` |
| `422 No clear face was detected` | the video needs a visible face for at least ~5 frames |

## 10. References
* Li et al., *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics*, CVPR 2020
* Liu et al., *Deep Learning Face Attributes in the Wild* (CelebA), ICCV 2015
* Xie et al., *Aggregated Residual Transformations for Deep Neural Networks* (ResNeXt), CVPR 2017
* Hochreiter & Schmidhuber, *Long Short-Term Memory*, 1997
* Güera & Delp, *Deepfake Video Detection Using Recurrent Neural Networks*, AVSS 2018
