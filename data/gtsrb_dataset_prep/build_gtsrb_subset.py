"""Build the GTSRB_subset image-classification dataset, mirroring
HEST_subset's layout: <output_dir>/{train,test}/<class>/<idx>.jpg,
resized to 224x224 with PIL BICUBIC (same method src/resize_dataset.py
uses for iNat-500).

Source: meowmeowmeowmeowmeow/gtsrb-german-traffic-sign on Kaggle (the
German Traffic Sign Recognition Benchmark, 43 classes). 10 of the 24
classes with 500+ images are used here, picked for sign-type diversity
rather than just the 10 largest (several of those are near-duplicate
speed-limit variants): Yield, Priority_road, Keep_right,
No_passing_over_3.5t, Road_work, General_caution, Ahead_only, No_entry,
Stop, Wild_animals_crossing.

GTSRB's images are consecutive video frames of the same physical sign
("tracks" of ~30 frames each), encoded in the filename as
<classId>_<trackId>_<frame>.png. Splitting by image alone would put
near-duplicate frames of the same sign in both train and test, so this
splits by track first (test_frac~0.2, same scheme as HEST_subset's
WSI-level split and ChestXray14_subset's patient-level split), then
pools and samples frames within each side down to 400 train / 100 test.
"""
import argparse
import concurrent.futures
import pathlib
import random
import time

import kaggle
from PIL import Image

DATASET = "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign"
CLASS_IDS = {
    "Yield": 13,
    "Priority_road": 12,
    "Keep_right": 38,
    "No_passing_over_3.5t": 10,
    "Road_work": 25,
    "General_caution": 18,
    "Ahead_only": 35,
    "No_entry": 17,
    "Stop": 14,
    "Wild_animals_crossing": 31,
}
N_TRAIN = 400
N_TEST = 100
TEST_FRAC = 0.2
SEED = 0
OUT_SIZE = 224


def list_all_train_files():
    """One full pagination pass over the whole dataset, bucketed by class id,
    so later lookups are local dict access, not one more full re-pagination
    per class."""
    buckets = {}
    token = None
    pages = 0
    while True:
        res = kaggle.api.dataset_list_files(DATASET, page_size=200, page_token=token)
        if not res.files:
            break
        for f in res.files:
            if f.name.startswith("Train/"):
                parts = f.name.split("/")
                if len(parts) == 3:
                    buckets.setdefault(parts[1], []).append(f.name)
        pages += 1
        if pages % 50 == 0:
            print(f"  listed {pages} pages...", flush=True)
        token = getattr(res, "nextPageToken", None)
        if not token:
            break
    return buckets


def split_train_test_tracks(files, rng):
    """files: list of 'Train/<id>/<classId>_<trackId>_<frame>.png'."""
    by_track = {}
    for f in files:
        track_id = pathlib.Path(f).stem.split("_")[1]
        by_track.setdefault(track_id, []).append(f)

    track_ids = list(by_track)
    rng.shuffle(track_ids)
    n_test_tracks = max(1, round(len(track_ids) * TEST_FRAC))
    test_tracks = track_ids[:n_test_tracks]
    train_tracks = track_ids[n_test_tracks:]

    train_pool = [f for t in train_tracks for f in by_track[t]]
    test_pool = [f for t in test_tracks for f in by_track[t]]

    rng_train = random.Random(SEED)
    rng_train.shuffle(train_pool)
    rng_test = random.Random(SEED + 1)
    rng_test.shuffle(test_pool)

    assert len(train_pool) >= N_TRAIN, f"only {len(train_pool)} train images after track split"
    assert len(test_pool) >= N_TEST, f"only {len(test_pool)} test images after track split"
    return train_pool[:N_TRAIN], test_pool[:N_TEST]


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
    ap.add_argument("--output-dir", default="../GTSRB_subset")
    ap.add_argument("--raw-cache", default="raw_cache")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    kaggle.api.authenticate()
    out_root = pathlib.Path(args.output_dir)
    cache_dir = pathlib.Path(args.raw_cache)
    rng = random.Random(SEED)

    print("listing the full Train/ tree once...")
    buckets = list_all_train_files()

    jobs = []
    for cls, class_id in CLASS_IDS.items():
        files = buckets.get(str(class_id), [])
        train_picks, test_picks = split_train_test_tracks(files, rng)
        for rel_path in train_picks:
            jobs.append((rel_path, cls, "train", out_root, cache_dir))
        for rel_path in test_picks:
            jobs.append((rel_path, cls, "test", out_root, cache_dir))
        print(f"{cls} (id {class_id}): {len(files)} available, 500 selected")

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
