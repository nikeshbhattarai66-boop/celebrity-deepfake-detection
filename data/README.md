# Data folder

The datasets are **not** included in the project zip (≈11 GB). Download them with

    python scripts/download_datasets.py

or download the zips manually from Kaggle and extract them like this (sub-folder names
can differ — the scripts search recursively for them):

```
data/
├── raw/
│   ├── celeb-df-v2/                 https://www.kaggle.com/datasets/reubensuju/celeb-df-v2
│   │   ├── Celeb-real/              590 real celebrity videos      -> REAL
│   │   ├── YouTube-real/            300 real YouTube videos        -> REAL
│   │   ├── Celeb-synthesis/         5,639 deepfake videos          -> FAKE
│   │   └── List_of_testing_videos.txt   official test split
│   └── celeba/                      https://www.kaggle.com/datasets/jessicali9530/celeba-dataset
│       ├── img_align_celeba/img_align_celeba/*.jpg   202,599 faces -> REAL
│       └── list_eval_partition.csv
├── processed/                       created by the preprocessing scripts
│   ├── face_videos/<category>/*.mp4 face-only videos, 224x224
│   ├── celeba_faces/*.jpg           face crops, 224x224
│   └── preprocess_log.csv
├── Global.csv                       ALL videos + labels (shuffled) + train/val/test split
└── celeba_frames.csv                CelebA face list
```

`Global.csv` columns: `video_id, category, label, label_id, num_frames, source_path, face_path, split`
(label_id: 0 = REAL, 1 = FAKE)
