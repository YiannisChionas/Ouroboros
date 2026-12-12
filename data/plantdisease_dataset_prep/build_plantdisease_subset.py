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

This dataset ships its own train/ and valid/ split (augmentation was
applied independently within each split by the dataset's author, so
unlike GTSRB's video-frame tracks or ChestXray14's multi-visit
patients, there's no known same-source-image leakage risk to split
around here): 400 of each class's train/ images, 100 of its valid/
images, both shuffled with seed=0.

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
SEED = 0
OUT_SIZE = 224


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
            split, cls, _ = parts
            buckets.setdefault((split, cls), []).append(name)

        written = 0
        for cls, upstream_cls in CLASSES.items():
            train_files = buckets.get(("train", upstream_cls), [])
            valid_files = buckets.get(("valid", upstream_cls), [])
            assert len(train_files) >= N_TRAIN, f"{cls}: only {len(train_files)} train images"
            assert len(valid_files) >= N_TEST, f"{cls}: only {len(valid_files)} valid images"
            rng.shuffle(train_files)
            rng.shuffle(valid_files)

            for split, picks in (("train", train_files[:N_TRAIN]), ("test", valid_files[:N_TEST])):
                dest_dir = out_root / split / cls
                dest_dir.mkdir(parents=True, exist_ok=True)
                for member in picks:
                    fname = pathlib.Path(member).stem.replace(" ", "_") + ".jpg"
                    with zf.open(member) as src:
                        img = Image.open(src).convert("RGB")
                        img = img.resize((OUT_SIZE, OUT_SIZE), Image.BICUBIC)
                        img.save(dest_dir / fname, "JPEG", quality=90)
                    written += 1
            print(f"{cls}: {len(train_files)} train / {len(valid_files)} valid available, 500 written")

    print(f"wrote {written} images to {out_root}")


if __name__ == "__main__":
    main()
