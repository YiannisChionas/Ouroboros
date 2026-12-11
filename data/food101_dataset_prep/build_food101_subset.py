"""Build the Food101_subset image-classification dataset, mirroring
HEST_subset's layout: <output_dir>/{train,test}/<class>/<idx>.jpg,
resized to 224x224 with PIL BICUBIC (same method src/resize_dataset.py
uses for iNat-500).

Source: ethz/food101 on Hugging Face (official Food-101 mirror, stored
as parquet shards: 8 train + 3 validation, ~470MB each, 101 classes).
Rather than downloading the ~5GB of shards, this prunes by each shard's
per-row-group label min/max stats and only range-reads the row groups
that actually contain one of the 10 selected classes.
"""
import argparse
import io
import json
import pathlib
import random

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

REPO = "datasets/ethz/food101"
SHARDS = [f"data/train-{i:05d}-of-00008.parquet" for i in range(8)] + [
    f"data/validation-{i:05d}-of-00003.parquet" for i in range(3)
]
CLASSES = [
    "pizza",
    "sushi",
    "hamburger",
    "ice_cream",
    "tacos",
    "ramen",
    "waffles",
    "chocolate_cake",
    "caesar_salad",
    "french_fries",
]
N_TRAIN = 400
N_TEST = 100
SEED = 0
OUT_SIZE = 224


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="../Food101_subset")
    args = ap.parse_args()

    fs = HfFileSystem()
    label_names = None
    target_labels = None
    by_label_images = None  # label -> list[PIL.Image]

    for shard in SHARDS:
        path = f"{REPO}/{shard}"
        f = fs.open(path, "rb")
        pf = pq.ParquetFile(f)

        if label_names is None:
            meta = json.loads(pf.schema_arrow.metadata[b"huggingface"])
            label_names = meta["info"]["features"]["label"]["names"]
            target_labels = {label_names.index(c) for c in CLASSES}
            by_label_images = {lbl: [] for lbl in target_labels}

        md = pf.metadata
        for i in range(md.num_row_groups):
            rg = md.row_group(i)
            lo = hi = None
            for c in range(rg.num_columns):
                col = rg.column(c)
                if col.path_in_schema == "label":
                    lo, hi = col.statistics.min, col.statistics.max
                    break
            if lo is None or not (set(range(lo, hi + 1)) & target_labels):
                continue
            table = pf.read_row_group(i, columns=["image", "label"])
            labels = table.column("label").to_pylist()
            images = table.column("image").to_pylist()
            for lbl, img in zip(labels, images):
                if lbl in target_labels and len(by_label_images[lbl]) < 1000:
                    by_label_images[lbl].append(img["bytes"])
        print(f"{shard}: pool sizes so far {[len(by_label_images[l]) for l in target_labels]}")

    out_root = pathlib.Path(args.output_dir)
    rng = random.Random(SEED)
    for cls in CLASSES:
        lbl = label_names.index(cls)
        pool = by_label_images[lbl]
        assert len(pool) >= N_TRAIN + N_TEST, f"{cls}: only {len(pool)} images found"
        rng.shuffle(pool)
        picks = pool[: N_TRAIN + N_TEST]
        splits = ["train"] * N_TRAIN + ["test"] * N_TEST
        for idx, (raw, split) in enumerate(zip(picks, splits)):
            dest_dir = out_root / split / cls
            dest_dir.mkdir(parents=True, exist_ok=True)
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img = img.resize((OUT_SIZE, OUT_SIZE), Image.BICUBIC)
            img.save(dest_dir / f"{cls}_{idx:03d}.jpg", "JPEG", quality=90)
        print(f"{cls}: wrote {N_TRAIN + N_TEST} images (pool had {len(pool)})")

    print(f"wrote {len(CLASSES) * (N_TRAIN + N_TEST)} images to {out_root}")


if __name__ == "__main__":
    main()
