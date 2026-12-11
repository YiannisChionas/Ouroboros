# ChestXray14_subset

An image-classification subset built from NIH ChestX-ray14, matching
[`HEST_subset`](../HEST_subset/README.md)'s schema: 10 classes, 500
images each (400 train / 100 test), 224x224px.

## Contents

```
ChestXray14_subset/
  train/<class>/<image_index>.jpg   (400 per class, 224x224px)
  test/<class>/<image_index>.jpg    (100 per class, 224x224px)
```

Classes (the 10 most common *single-finding* labels in ChestX-ray14's
14 disease labels + "No Finding" -- see "How it was built" for why only
single-finding images are used): `No_Finding`, `Infiltration`,
`Atelectasis`, `Effusion`, `Nodule`, `Pneumothorax`, `Mass`,
`Consolidation`, `Pleural_Thickening`, `Cardiomegaly`. `Pneumonia` (322
single-finding images) and `Hernia` (110) were excluded for having too
few to reach 500.

## How it was built

Script: `data/xray_dataset_prep/build_xray_subset.py`.

ChestX-ray14 is multi-label -- many images have 2+ findings -- so this
subset only uses "single-finding" images (`Finding Labels` has exactly
one entry) to keep classification unambiguous, same spirit as
`GalaxyZoo2_subset`'s mutually-exclusive taxonomy.

ChestX-ray14 also has many images per patient (follow-up visits), so an
earlier version of this split (image-level random, same as the other
`*_subset` datasets) let the same patient's images land in both train
and test -- patient-level leakage. Fixed by splitting **patients**
first, same scheme as `HEST_subset`'s WSI-level split: for each class,
shuffle patients (seed=0), hold out ~20% of them, then pool and sample
images within each side independently (train pool shuffled with
seed=0, test pool with seed=1) down to 400 train / 100 test. No patient
appears in both splits for a given class (verified: zero overlap across
all 10 classes).

Source data: `Data_Entry_2017_v2020.csv` (per-image finding labels +
`Patient ID`) and the images themselves both come from the
[`alkzar90/NIH-Chest-X-ray-dataset`](https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset)
mirror on Hugging Face (12 `images_0XX.zip` archives, several GB each).

```
curl -sL -H "Accept-Encoding: identity" -o Data_Entry_2017_v2020.csv \
  "https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset/resolve/main/data/Data_Entry_2017_v2020.csv"

python3 build_xray_subset.py --output-dir <this folder>
```

(The CSV is fetched with `curl` rather than `huggingface_hub`'s own
downloader because that library's gzip decompression path currently
errors on this particular file; range-reads of the zip archives below
are unaffected.)

1. For each of the 10 classes, pool every single-finding image, grouped
   by patient, then split by patient as described above.
2. **Images are never fully downloaded.** Each `images_0XX.zip` is
   several GB, so instead of fetching a whole archive this reads its
   central directory over HTTP range requests (a couple of seconds
   regardless of archive size) to see which of the 5000 selected
   filenames it contains, then range-reads only those specific entries.
3. Decode each image, resize to 224x224 with PIL `BICUBIC` (same method
   `src/resize_dataset.py` uses for iNat-500), save as JPEG quality 90.

## Note

The Kaggle mirror (`nih-chest-xrays/data`) serves images as
individually downloadable files and was tried first, but firing ~5000
per-file download calls triggered what looked like an infrastructure-
level anti-abuse block: afterward, every per-file download call failed
with a generic HTML 404, even to an unrelated dataset. All images here
come from the Hugging Face mirror instead, via the zip range-read
approach described above, which never hits that kind of
per-file-request limit.
