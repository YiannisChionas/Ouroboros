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

Classes (10 of 38 in the source, the largest by image count):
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

1. **This dataset's own train/valid split does not guarantee
   independence.** The source page describes the images as "recreated
   using offline augmentation from the original dataset" and only then
   "divided into 80/20 ratio of training and validation set" -- if
   augmentation came before the split, rotated/flipped copies of the
   same source leaf can land in both. An earlier version of this
   subset used that split directly and was checked: **8 of the 10
   classes had train/test overlap** (14-65 shared source photos per
   class, out of ~2500 pooled images/class) -- confirmed via each
   filename's leading UUID (`<uuid>___<tag>_<n>_<aug>.jpg`, the
   PlantVillage source photo's id), e.g.:
   ```
   cd data/PlantDisease_subset
   for c in train/*; do c=${c#train/}
     comm -12 <(ls train/$c | cut -c1-36 | sort -u) <(ls test/$c | cut -c1-36 | sort -u) | wc -l | sed "s|^|$c |"
   done
   ```
2. **Fixed the same way as `ChestXray14_subset`'s patients and
   `GTSRB_subset`'s tracks**: pool both the source's `train/` and
   `valid/` images per class, group by the source photo's UUID, split
   UUIDs ~80/20 (seed=0), then pool and sample images within each side
   independently down to 400 train / 100 test. Re-running the check
   above now reports 0 overlap for all 10 classes.
3. Each selected entry is read straight out of the zip (no full
   extraction), resized to 224x224 with PIL `BICUBIC` (same method
   `src/resize_dataset.py` uses for iNat-500), and saved as JPEG
   quality 90. Filenames can contain spaces (e.g.
   `..._Scab 3003_270deg.JPG`); these are replaced with underscores so
   `multidomain_prep/build_lists.py`'s no-whitespace-in-paths check
   doesn't fail on them.

## Note

An earlier version of this script listed the Kaggle dataset's files
through the API instead of reading the zip directly; that listing
appeared to double-count some classes (e.g. it reported ~4000 train
images for `Apple_scab` where the zip actually has 2016 under `train/`
alone), likely from a duplicate path elsewhere in the dataset's file
listing. The pooled-image counts quoted in the build script's own
output (~2100-2530 per class) come from the zip itself and are the
real ones.
