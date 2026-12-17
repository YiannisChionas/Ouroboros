"""Build the Fish_subset image-classification dataset, mirroring
HEST_subset's layout: <output_dir>/{train,test}/<class>/<idx>.jpg,
resized to 224x224 with PIL BICUBIC (same method src/resize_dataset.py
uses for iNat-500).

10 marine-life classes, all from a single source:
ismail703/marine-animals-dataset on Kaggle (Clam, Shark, Eel, Puffer,
Octopus, Crab, Lobster, Squid, Jelly Fish, Sea Ray; 870+ images each).

An earlier version of this list used "Fish" instead of "Clam" as the
10th class, but "Fish" is a generic catch-all that overlaps the other
9 classes -- Shark, Eel and Puffer are fish too, so it has no clean
label boundary with them (label ambiguity, not just a hard class).
Clam (a bivalve mollusc) is taxonomically and visually disjoint from
all 9 other classes.

An earlier version of this subset mixed two sources -- 7 fish species
+ Shrimp from crowww/a-large-scale-fish-dataset, plus Lobster/Crab from
this same marine-animals-dataset -- which had two confirmed problems:
1. crowww's images are augmented (flips/rotations) from fewer originals
   with no filename trace back to the original, so the per-image split
   put near-duplicate copies of the same fish in both train and test.
2. Lobster/Crab came from a visually different source (natural photos)
   than the other 8 (supermarket fish on a tray), letting a model tell
   them apart by photo style alone rather than content.
Both are avoided by using one consistent source for all 10 classes
instead. See data/Fish_subset/README.md's git history for the former
version's build script and known issues.

This dataset's own train/test split only has 20 test images per class
(too few for our 100/class), and there's no known within-class
near-duplication like crowww's, so for each class: pool both of its
upstream splits, shuffle (seed=0), take the first 500, split the first
400 as train and the remaining 100 as test -- same scheme as the other
*_subset datasets.
"""
import argparse
import concurrent.futures
import pathlib
import random
import time

import kaggle
from PIL import Image

DATASET = "ismail703/marine-animals-dataset"
CLASSES = [
    "Clam",
    "Shark",
    "Eel",
    "Puffer",
    "Octopus",
    "Crab",
    "Lobster",
    "Squid",
    "Jelly Fish",
    "Sea Ray",
]
N_TRAIN = 400
N_TEST = 100
SEED = 0
OUT_SIZE = 224


def safe_name(cls):
    return cls.replace(" ", "_")


def list_all_files():
    """One full pagination pass over the whole dataset, bucketed by class
    (pooling across its train/ and test/ upstream splits), so later
    lookups are local dict access, not one more full re-pagination per
    class."""
    buckets = {cls: [] for cls in CLASSES}
    token = None
    while True:
        res = kaggle.api.dataset_list_files(DATASET, page_size=200, page_token=token)
        if not res.files:
            break
        for f in res.files:
            parts = f.name.split("/")
            if len(parts) == 3 and parts[1] in buckets:
                buckets[parts[1]].append(f.name)
        token = getattr(res, "nextPageToken", None)
        if not token:
            break
    return buckets


def fetch_and_resize(job):
    rel_path, safe_cls, split, out_root, cache_dir = job
    fname = pathlib.Path(rel_path).stem + ".jpg"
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
    ap.add_argument("--output-dir", default="../Fish_subset")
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
    for cls in CLASSES:
        files = buckets[cls]
        assert len(files) >= N_TRAIN + N_TEST, f"{cls}: only {len(files)} images"
        rng.shuffle(files)
        picks = files[: N_TRAIN + N_TEST]
        splits = ["train"] * N_TRAIN + ["test"] * N_TEST
        safe_cls = safe_name(cls)
        for rel_path, split in zip(picks, splits):
            jobs.append((rel_path, safe_cls, split, out_root, cache_dir))
        print(f"{cls}: {len(files)} available, {N_TRAIN + N_TEST} selected")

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
