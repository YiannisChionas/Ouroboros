"""Build the Fish_subset image-classification dataset, mirroring
HEST_subset's layout: <output_dir>/{train,test}/<class>/<idx>.jpg,
resized to 224x224 with PIL BICUBIC (same method src/resize_dataset.py
uses for iNat-500).

10 classes from two Kaggle sources, since neither alone has 10 clean
fish/seafood classes with 500+ images:
  - crowww/a-large-scale-fish-dataset: 7 fish species (1000 clean
    pre-cropped images each; dropped "Striped Red Mullet" as redundant
    with "Red Mullet" and "Shrimp" moved below to round out the seafood
    side) + Shrimp.
  - ismail703/marine-animals-dataset: Lobster, Crab (870+ images each).

Neither source has an official train/test split that matches our sizes,
so for each class: list all its files, shuffle (seed=0), take the first
500, split the first 400 as train and the remaining 100 as test -- same
scheme as the other *_subset datasets.
"""
import argparse
import concurrent.futures
import pathlib
import random
import time

import kaggle
from PIL import Image

FISH_DATASET = "crowww/a-large-scale-fish-dataset"
MARINE_DATASET = "ismail703/marine-animals-dataset"

FISH_SPECIES = [
    "Black Sea Sprat",
    "Gilt-Head Bream",
    "Hourse Mackerel",
    "Red Mullet",
    "Red Sea Bream",
    "Sea Bass",
    "Trout",
]
FISH_PREFIX = "Fish_Dataset/Fish_Dataset/{cls}/{cls}/"
EXTRA_FISH_CLASSES = ["Shrimp"]  # also from crowww, same path pattern

MARINE_CLASSES = ["Lobster", "Crab"]

N_TRAIN = 400
N_TEST = 100
SEED = 0
OUT_SIZE = 224


def safe_name(cls):
    return cls.replace(" ", "_").replace("-", "_")


def list_crowww_files(cls):
    prefix = FISH_PREFIX.format(cls=cls)
    names = []
    token = None
    while True:
        res = kaggle.api.dataset_list_files(FISH_DATASET, page_size=200, page_token=token)
        if not res.files:
            break
        for f in res.files:
            if f.name.startswith(prefix):
                names.append(f.name)
        token = getattr(res, "nextPageToken", None)
        if not token:
            break
    return names


def list_marine_files(cls):
    names = []
    token = None
    while True:
        res = kaggle.api.dataset_list_files(MARINE_DATASET, page_size=200, page_token=token)
        if not res.files:
            break
        for f in res.files:
            parts = f.name.split("/")
            if len(parts) == 3 and parts[1] == cls:
                names.append(f.name)
        token = getattr(res, "nextPageToken", None)
        if not token:
            break
    return names


def fetch_and_resize(job):
    dataset, rel_path, safe_cls, split, out_root, cache_dir = job
    ext = pathlib.Path(rel_path).suffix
    fname = pathlib.Path(rel_path).stem + ext.lower().replace(".jpeg", ".jpg").replace(".png", ".jpg")
    if not fname.endswith(".jpg"):
        fname += ".jpg"
    dest_path = out_root / split / safe_cls / fname
    if dest_path.exists():
        return fname, True, None
    raw_path = cache_dir / dataset.replace("/", "_") / rel_path
    last_err = None
    for attempt in range(4):
        try:
            if not raw_path.exists():
                kaggle.api.dataset_download_file(
                    dataset, rel_path, path=str(cache_dir / dataset.replace("/", "_")), force=False
                )
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(raw_path) as img:
                img = img.convert("RGB")
                img = img.resize((OUT_SIZE, OUT_SIZE), Image.BICUBIC)
                img.save(dest_path, "JPEG", quality=90)
            return fname, True, None
        except Exception as e:
            last_err = str(e)
            time.sleep(3 * (attempt + 1))
    return fname, False, last_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="../Fish_subset")
    ap.add_argument("--raw-cache", default="raw_cache")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    kaggle.api.authenticate()
    out_root = pathlib.Path(args.output_dir)
    cache_dir = pathlib.Path(args.raw_cache)
    rng = random.Random(SEED)

    class_sources = (
        [(FISH_DATASET, cls, list_crowww_files(cls)) for cls in FISH_SPECIES + EXTRA_FISH_CLASSES]
        + [(MARINE_DATASET, cls, list_marine_files(cls)) for cls in MARINE_CLASSES]
    )

    jobs = []
    for dataset, cls, files in class_sources:
        assert len(files) >= N_TRAIN + N_TEST, f"{cls}: only {len(files)} images"
        rng.shuffle(files)
        picks = files[: N_TRAIN + N_TEST]
        splits = ["train"] * N_TRAIN + ["test"] * N_TEST
        safe_cls = safe_name(cls)
        for rel_path, split in zip(picks, splits):
            jobs.append((dataset, rel_path, safe_cls, split, out_root, cache_dir))
        print(f"{cls}: {len(files)} available, {N_TRAIN + N_TEST} selected from {dataset}")

    failed = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fname, ok, err in ex.map(fetch_and_resize, jobs):
            done += 1
            if not ok:
                failed.append((fname, err))
            if done % 250 == 0:
                print(f"{done}/{len(jobs)} done, {len(failed)} failed so far", flush=True)

    print(f"finished: {len(jobs) - len(failed)}/{len(jobs)} succeeded")
    if failed:
        print(f"WARNING: {len(failed)} failed")
        for f in failed[:20]:
            print("  ", f)


if __name__ == "__main__":
    main()
