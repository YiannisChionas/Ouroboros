"""Build the RESISC45_subset image-classification dataset, mirroring
HEST_subset's layout: <output_dir>/{train,test}/<class>/<name>.jpg,
resized to 224x224 the same way `src/resize_dataset.py` resizes
iNat-500 (PIL BICUBIC, JPEG quality 90) -- here a straight resize since
RESISC45 images are already square (256x256).

Source: blanchon/RESISC45 on Hugging Face (public mirror of NWPU-RESISC45,
45 classes x 700 images, 256x256). RESISC45 has no official train/test
split, so this picks 500 of each class's 700 images (seed=0) and splits
the first 400 as train, the remaining 100 as test -- same scheme as
GalaxyZoo2_subset/HEST_subset.
"""
import argparse
import concurrent.futures
import pathlib
import random

from huggingface_hub import hf_hub_download
from PIL import Image

REPO_ID = "blanchon/RESISC45"
CLASSES = [
    "airport",
    "beach",
    "forest",
    "harbor",
    "industrial_area",
    "lake",
    "dense_residential",
    "river",
    "snowberg",
    "stadium",
]
N_TRAIN = 400
N_TEST = 100
SEED = 0
OUT_SIZE = 224


def fetch_and_resize(job):
    cls, idx, split, out_root, cache_dir = job
    fname = f"{cls}_{idx:03d}.jpg"
    dest_path = out_root / split / cls / fname
    if dest_path.exists():
        return fname, True, None
    try:
        local_path = hf_hub_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            filename=f"data/{cls}/{fname}",
            cache_dir=cache_dir,
        )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(local_path) as img:
            img = img.convert("RGB")
            img = img.resize((OUT_SIZE, OUT_SIZE), Image.BICUBIC)
            img.save(dest_path, "JPEG", quality=90)
        return fname, True, None
    except Exception as e:
        return fname, False, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="../RESISC45_subset")
    ap.add_argument("--cache-dir", default="hf_cache")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    out_root = pathlib.Path(args.output_dir)
    rng = random.Random(SEED)

    jobs = []
    for cls in CLASSES:
        indices = list(range(1, 701))
        rng.shuffle(indices)
        picks = indices[: N_TRAIN + N_TEST]
        splits = ["train"] * N_TRAIN + ["test"] * N_TEST
        for idx, split in zip(picks, splits):
            jobs.append((cls, idx, split, out_root, args.cache_dir))

    failed = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fname, ok, err in ex.map(fetch_and_resize, jobs):
            done += 1
            if not ok:
                failed.append((fname, err))
            if done % 250 == 0:
                print(f"{done}/{len(jobs)} done, {len(failed)} failed so far")

    print(f"finished: {len(jobs) - len(failed)}/{len(jobs)} succeeded")
    if failed:
        print(f"WARNING: {len(failed)} failed")
        for f in failed[:20]:
            print("  ", f)


if __name__ == "__main__":
    main()
