# PlantDisease_subset

An image-classification subset of plant disease photos, matching
[`HEST_subset`](../HEST_subset/README.md)'s schema: 10 classes, 500
images each (400 train / 100 test), 224x224px.

## Contents

```
PlantDisease_subset/
  train/<class>/<idx>.jpg   (400 per class, 224x224px)
  test/<class>/<idx>.jpg    (100 per class, 224x224px)
```

Classes (10 of 38 in the source, the largest by train-image count):
`Apple_scab`, `Apple_healthy`, `Apple_Black_rot`, `Blueberry_healthy`,
`Apple_Cedar_rust`, `Cherry_Powdery_mildew`, `Cherry_healthy`,
`Soybean_healthy`, `Orange_Haunglongbing`, `Pepper_bell_healthy`.

## How it was built

Script: `data/plantdisease_dataset_prep/build_plantdisease_subset.py`.

Source: [`vipoooool/new-plant-diseases-dataset`](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
on Kaggle -- an augmented mirror of PlantVillage, 38 classes,
folder-per-class under both `train/` and `valid/`, shipped as a single
~2.7GB zip (not individually downloadable files like RESISC45/Fashion/
GTSRB/Buildings). Fetching 5000 files one at a time over the Kaggle API
was far slower than downloading the whole archive once and reading the
needed entries out of it locally, so that's what this script does.

```
python3 -c "import kaggle; kaggle.api.authenticate(); kaggle.api.dataset_download_files('vipoooool/new-plant-diseases-dataset', path='kaggle_zip', unzip=False)"
python3 build_plantdisease_subset.py --zip-path kaggle_zip/new-plant-diseases-dataset.zip --output-dir <this folder>
```

1. The dataset ships its own `train/` and `valid/` split, with
   augmentation applied independently within each split by the
   dataset's author -- so unlike GTSRB's video-frame tracks or
   ChestXray14's multi-visit patients, there's no known
   same-source-image leakage risk to split around here. This script
   uses that split directly: 400 of each class's `train/` images, 100
   of its `valid/` images, both shuffled with seed=0 (real per-class
   availability: 1683-2022 train, 421-505 valid -- comfortably above
   what's needed).
2. Each selected entry is read straight out of the zip (no full
   extraction), resized to 224x224 with PIL `BICUBIC` (same method
   `src/resize_dataset.py` uses for iNat-500), and saved as JPEG
   quality 90. Source filenames can contain spaces (e.g.
   `..._Scab 3003_270deg.JPG`); these are replaced with underscores so
   `multidomain_prep/build_lists.py`'s no-whitespace-in-paths check
   doesn't fail on them.

## Note

An earlier version of this script listed the Kaggle dataset's files
through the API instead of reading the zip directly; that listing
appeared to double-count some classes (e.g. it reported ~4000 train
images for `Apple_scab` where the zip actually has 2016), likely from
a duplicate path elsewhere in the dataset's file listing. The counts
quoted above come from the zip itself and are the real ones.

## Known issue (to verify): train/test may share source leaves

The source page describes the dataset as "recreated using offline augmentation from the original dataset" and
then "divided into 80/20 ratio of training and validation set". If the augmentation came before the split,
rotated / flipped copies of the same PlantVillage leaf sit in both `train/` and `valid/`, so the 100 test images
per class here are not independent of the 400 train images (same problem as ChestXray14 patients and GTSRB
tracks). Point 1 above assumes the opposite order; nothing in the source confirms it.

Check: PlantVillage file names start with a UUID of the source photo
(`<uuid>___<tag>_<n>_<aug>.jpg`, kept by the build script). The subset is clean if no UUID appears in both splits:

```
cd data/PlantDisease_subset
for c in train/*; do c=${c#train/}
  comm -12 <(ls train/$c | cut -c1-36 | sort -u) <(ls test/$c | cut -c1-36 | sort -u) | wc -l | sed "s|^|$c |"
done
```

If any count is above 0: rebuild by pooling `train/` + `valid/` per class, grouping by UUID, and splitting
UUIDs ~80/20 (seed 0) before sampling 400 / 100, as for ChestXray14 and GTSRB. The original PlantVillage
(un-augmented, https://github.com/spMohanty/PlantVillage-Dataset) avoids the issue altogether.
