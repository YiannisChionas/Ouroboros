"""Build the ChestXray14_subset image-classification dataset, mirroring
HEST_subset's layout: <output_dir>/{train,test}/<class>/<image_index>.jpg,
resized to 224x224 with PIL BICUBIC (same method src/resize_dataset.py
uses for iNat-500).

Source: alkzar90/NIH-Chest-X-ray-dataset on Hugging Face (public mirror
of the official NIH ChestX-ray14 release, images packed into 12
images_0XX.zip archives). The Kaggle mirror (nih-chest-xrays/data) was
tried first since it serves images as individually downloadable files,
but bursting ~5000 per-file download calls triggered what looks like an
infrastructure-level anti-abuse block (every per-file download call,
even to an unrelated dataset, started returning a generic HTML 404
instead of Kaggle's normal JSON error). Rather than hammering Kaggle
further, this reads each needed image directly out of the HF-hosted zip
archives via HTTP range requests (zipfile's central directory lookup +
per-entry read), never downloading a full zip (each is several GB).

ChestX-ray14 is multi-label (many images have 2+ findings), so this
subset only uses "single-finding" images -- those whose Finding Labels
field has exactly one label -- to keep classification unambiguous, same
spirit as GalaxyZoo2_subset's mutually-exclusive taxonomy.
"""
import argparse
import csv
import pathlib
import random

from huggingface_hub import HfFileSystem
from PIL import Image

import io
import zipfile

REPO = "datasets/alkzar90/NIH-Chest-X-ray-dataset"
ZIP_SHARDS = [f"data/images/images_{i:03d}.zip" for i in range(1, 13)]
CLASSES = [
    "No Finding",
    "Infiltration",
    "Atelectasis",
    "Effusion",
    "Nodule",
    "Pneumothorax",
    "Mass",
    "Consolidation",
    "Pleural_Thickening",
    "Cardiomegaly",
]
N_TRAIN = 400
N_TEST = 100
SEED = 0
OUT_SIZE = 224


def load_single_finding(entry_csv):
    by_class = {c: [] for c in CLASSES}
    with open(entry_csv, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            label = row["Finding Labels"]
            if "|" in label:
                continue
            if label in by_class:
                by_class[label].append(row["Image Index"])
    return by_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry-csv", default="Data_Entry_2017.csv")
    ap.add_argument("--output-dir", default="../ChestXray14_subset")
    args = ap.parse_args()

    by_class = load_single_finding(args.entry_csv)
    rng = random.Random(SEED)

    jobs_by_fname = {}  # fname -> (safe_cls, split)
    for cls in CLASSES:
        pool = by_class[cls]
        assert len(pool) >= N_TRAIN + N_TEST, f"{cls}: only {len(pool)} single-finding images"
        rng.shuffle(pool)
        picks = pool[: N_TRAIN + N_TEST]
        splits = ["train"] * N_TRAIN + ["test"] * N_TEST
        safe_cls = cls.replace(" ", "_")
        for fname, split in zip(picks, splits):
            jobs_by_fname[fname] = (safe_cls, split)

    out_root = pathlib.Path(args.output_dir)
    fs = HfFileSystem()

    already_done = set()
    for safe_cls, split in set(jobs_by_fname.values()):
        d = out_root / split / safe_cls
        if d.exists():
            already_done |= {p.stem + ".png" for p in d.glob("*.jpg")}
    remaining = {k: v for k, v in jobs_by_fname.items() if k not in already_done}
    print(f"{len(already_done)} already done, {len(remaining)} remaining")

    found = 0
    for shard in ZIP_SHARDS:
        if not remaining:
            break
        f = fs.open(f"{REPO}/{shard}", "rb")
        zf = zipfile.ZipFile(f)
        names_in_shard = {n.rsplit("/", 1)[-1]: n for n in zf.namelist() if n.endswith(".png")}
        matches = [fname for fname in remaining if fname in names_in_shard]
        print(f"{shard}: {len(matches)} of our targets present")
        for fname in matches:
            safe_cls, split = remaining[fname]
            dest_dir = out_root / split / safe_cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            raw = zf.read(names_in_shard[fname])
            with Image.open(io.BytesIO(raw)) as img:
                img = img.convert("RGB")
                img = img.resize((OUT_SIZE, OUT_SIZE), Image.BICUBIC)
                img.save(dest_dir / fname.replace(".png", ".jpg"), "JPEG", quality=90)
            found += 1
            del remaining[fname]
        print(f"  found so far: {found}, still missing: {len(remaining)}")

    if remaining:
        print(f"WARNING: {len(remaining)} images never found in any shard")
        for fname in list(remaining)[:20]:
            print("  ", fname)
    print(f"done: {found} newly written")


if __name__ == "__main__":
    main()
