"""Download the two Kaggle datasets used by the project.

  * Celeb-DF v2  : https://www.kaggle.com/datasets/reubensuju/celeb-df-v2      (~9.5 GB, videos)
  * CelebA       : https://www.kaggle.com/datasets/jessicali9530/celeba-dataset (~1.4 GB, images)

Requirements:
  pip install kaggle
  Put your API token in ~/.kaggle/kaggle.json   (Kaggle > Settings > API > Create New Token)
  (Windows: C:\\Users\\<you>\\.kaggle\\kaggle.json)

Usage:
  python scripts/download_datasets.py            # both
  python scripts/download_datasets.py --only celebdf
  python scripts/download_datasets.py --only celeba

You can also download the zips manually from the Kaggle pages and extract them into
  data/raw/celeb-df-v2/   and   data/raw/celeba/
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

from _common import ROOT  # noqa: F401  (sets sys.path)
from deepfake.config import load_config

DATASETS = {
    "celebdf": ("reubensuju/celeb-df-v2", "raw_celebdf"),
    "celeba": ("jessicali9530/celeba-dataset", "raw_celeba"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=list(DATASETS), help="download only one dataset")
    args = ap.parse_args()
    cfg = load_config()

    if shutil.which("kaggle") is None:
        sys.exit("The `kaggle` CLI was not found. Run `pip install kaggle` and add ~/.kaggle/kaggle.json.")

    for key, (slug, path_key) in DATASETS.items():
        if args.only and key != args.only:
            continue
        dest = cfg.path(path_key)
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\n==> Downloading {slug} into {dest}")
        subprocess.run(["kaggle", "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"],
                       check=True)
    print("\nDone. Next: python scripts/preprocess_celebdf.py")


if __name__ == "__main__":
    main()
