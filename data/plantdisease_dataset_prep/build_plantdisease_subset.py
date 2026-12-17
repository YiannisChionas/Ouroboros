"""Build the PlantDisease_subset image-classification dataset, mirroring
HEST_subset's layout: <output_dir>/{train,test}/<class>/<idx>.jpg,
resized to 224x224 with PIL BICUBIC (same method src/resize_dataset.py
uses for iNat-500).

Source: vipoooool/new-plant-diseases-dataset on Kaggle (an augmented
mirror of PlantVillage, 38 classes, folder-per-class under both train/
and valid/). 10 of the 38 classes are used here -- the 10 largest by
train-image count, all with 1900+ train images: Apple_scab,
Apple_healthy, Apple_Black_rot, Blueberry_healthy, Apple_Cedar_rust,
Cherry_Powdery_mildew, Cherry_healthy, Soybean_healthy,
Orange_Haunglongbing, Pepper_bell_healthy.

This dataset's own train/valid split does NOT guarantee independence:
images are "recreated using offline augmentation from the original
dataset" and only then "divided into 80/20 ratio" per the source page,
so rotated/flipped copies of the same source leaf can land in both
splits. Confirmed by checking: 8 of the 10 classes had train/test UUID
overlap (see data/PlantDisease_subset/README.md's "Known issue"
section this replaces). Fixed the same way as ChestXray14's patients
and GTSRB's tracks: pool both splits per class, group by the source
photo's UUID (the first 36 characters of each filename, e.g.
"01a66316-0e98-4d3b-a56f-d78752cd043f" in
"01a66316-...-d78752cd043f___FREC_Scab 3003_270deg.JPG"), split UUIDs
~80/20 (seed=0), then pool and sample images within each side
independently down to 400 train / 100 test. No UUID appears in both
splits.

The full dataset is a single ~2.7GB zip, not individually downloadable
files (unlike RESISC45/Fashion/GTSRB/Buildings) -- fetching 5000 files
one at a time over the Kaggle API was far slower than just downloading
the whole archive once and reading the needed entries out of it
locally, so that's what this does.
"""
import argparse
import pathlib
import random
import zipfile

from PIL import Image

ROOT_PREFIX = "New Plant Diseases Dataset(Augmented)/New Plant Diseases Dataset(Augmented)"
CLASSES = {
    "Apple_scab": "Apple___Apple_scab",
    "Apple_healthy": "Apple___healthy",
    "Apple_Black_rot": "Apple___Black_rot",
    "Blueberry_healthy": "Blueberry___healthy",
    "Apple_Cedar_rust": "Apple___Cedar_apple_rust",
    "Cherry_Powdery_mildew": "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_healthy": "Cherry_(including_sour)___healthy",
    "Soybean_healthy": "Soybean___healthy",
    "Orange_Haunglongbing": "Orange___Haunglongbing_(Citrus_greening)",
    "Pepper_bell_healthy": "Pepper,_bell___healthy",
}
N_TRAIN = 400
N_TEST = 100
TEST_FRAC = 0.2
SEED = 0
OUT_SIZE = 224


def split_train_test_uuids(members, rng):
    """members: list of zip entry names for one class, pooled across both
    upstream splits. Groups by source-photo UUID, splits by UUID (mirrors
    HEST_subset's WSI-level split / ChestXray14's patient-level split /
    GTSRB's track-level split), then pools+samples within each side."""
    by_uuid = {}
    for m in members:
        uuid = pathlib.Path(m).name[:36]
        by_uuid.setdefault(uuid, []).append(m)

    uuids = list(by_uuid)
    rng.shuffle(uuids)
    n_test_uuids = max(1, round(len(uuids) * TEST_FRAC))
    test_uuids = uuids[:n_test_uuids]
    train_uuids = uuids[n_test_uuids:]

    train_pool = [m for u in train_uuids for m in by_uuid[u]]
    test_pool = [m for u in test_uuids for m in by_uuid[u]]

    rng_train = random.Random(SEED)
    rng_train.shuffle(train_pool)
    rng_test = random.Random(SEED + 1)
    rng_test.shuffle(test_pool)

    assert len(train_pool) >= N_TRAIN, f"only {len(train_pool)} train images after UUID split"
    assert len(test_pool) >= N_TEST, f"only {len(test_pool)} test images after UUID split"
    return train_pool[:N_TRAIN], test_pool[:N_TEST]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip-path", default="kaggle_zip/new-plant-diseases-dataset.zip")
    ap.add_argument("--output-dir", default="../PlantDisease_subset")
    args = ap.parse_args()

    out_root = pathlib.Path(args.output_dir)
    rng = random.Random(SEED)

    with zipfile.ZipFile(args.zip_path) as zf:
        buckets = {}
        for name in zf.namelist():
            if not name.startswith(ROOT_PREFIX + "/"):
                continue
            parts = name[len(ROOT_PREFIX) + 1 :].split("/")
            if len(parts) != 3:
                continue
            _split, cls, _fname = parts
            buckets.setdefault(cls, []).append(name)

        written = 0
        for cls, upstream_cls in CLASSES.items():
            members = buckets.get(upstream_cls, [])
            train_picks, test_picks = split_train_test_uuids(members, rng)

            for split, picks in (("train", train_picks), ("test", test_picks)):
                dest_dir = out_root / split / cls
                dest_dir.mkdir(parents=True, exist_ok=True)
                for member in picks:
                    fname = pathlib.Path(member).stem.replace(" ", "_") + ".jpg"
                    with zf.open(member) as src:
                        img = Image.open(src).convert("RGB")
                        img = img.resize((OUT_SIZE, OUT_SIZE), Image.BICUBIC)
                        img.save(dest_dir / fname, "JPEG", quality=90)
                    written += 1
            print(f"{cls}: {len(members)} pooled images available, 500 written")

    print(f"wrote {written} images to {out_root}")


if __name__ == "__main__":
    main()
