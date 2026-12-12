"""Build the Buildings_subset image-classification dataset, mirroring
HEST_subset's layout: <output_dir>/{train,test}/<class>/<idx>.jpg,
resized to 224x224 with PIL BICUBIC (same method src/resize_dataset.py
uses for iNat-500).

Source: mikhailma/house-rooms-streets-image-dataset on Kaggle -- flat
files named <class>_<idx>.jpg under kaggle_room_street_data/{house_data,
street_data}/. 10 classes used: the 8 building-exterior types under
street_data (apartment, church, garage, house, industrial,
officebuilding, retail, roof; 2200 images each) plus the 2 largest
room-interior types under house_data (living 1273, bed 1248).

Neither folder has an official train/test split matching our sizes, so
for each class: list all its files, shuffle (seed=0), take the first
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

DATASET = "mikhailma/house-rooms-streets-image-dataset"
CLASSES = {
    "apartment": "street_data",
    "church": "street_data",
    "garage": "street_data",
    "house": "street_data",
    "industrial": "street_data",
    "officebuilding": "street_data",
    "retail": "street_data",
    "roof": "street_data",
    "living": "house_data",
    "bed": "house_data",
}
N_TRAIN = 400
N_TEST = 100
SEED = 0
OUT_SIZE = 224


def list_all_files():
    """One full pagination pass over the whole dataset, bucketed by
    (folder, class prefix), so later lookups are local dict access, not
    10 more full re-paginations."""
    buckets = {}
    token = None
    while True:
        res = kaggle.api.dataset_list_files(DATASET, page_size=200, page_token=token)
        if not res.files:
            break
        for f in res.files:
            parts = f.name.split("/")
            if len(parts) != 3:
                continue
            _, folder, fname = parts
            cls = fname.split("_")[0]
            buckets.setdefault((folder, cls), []).append(f.name)
        token = getattr(res, "nextPageToken", None)
        if not token:
            break
    return buckets


def fetch_and_resize(job):
    rel_path, safe_cls, split, out_root, cache_dir = job
    fname = pathlib.Path(rel_path).name
    dest_path = out_root / split / safe_cls / fname
    if dest_path.exists():
        return fname, True, None
    raw_path = cache_dir / rel_path
    last_err = None
    for attempt in range(4):
        try:
            if not raw_path.exists():
                kaggle.api.dataset_download_file(DATASET, rel_path, path=str(cache_dir), force=False)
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
    ap.add_argument("--output-dir", default="../Buildings_subset")
    ap.add_argument("--raw-cache", default="raw_cache")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    kaggle.api.authenticate()
    out_root = pathlib.Path(args.output_dir)
    cache_dir = pathlib.Path(args.raw_cache)
    rng = random.Random(SEED)

    print("listing the full dataset once...")
    buckets = list_all_files()

    jobs = []
    for cls, folder in CLASSES.items():
        files = buckets.get((folder, cls), [])
        assert len(files) >= N_TRAIN + N_TEST, f"{cls}: only {len(files)} images"
        rng.shuffle(files)
        picks = files[: N_TRAIN + N_TEST]
        splits = ["train"] * N_TRAIN + ["test"] * N_TEST
        for rel_path, split in zip(picks, splits):
            jobs.append((rel_path, cls, split, out_root, cache_dir))
        print(f"{cls} ({folder}): {len(files)} available, {N_TRAIN + N_TEST} selected")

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
