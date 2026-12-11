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

Source data: `Data_Entry_2017.csv` (per-image finding labels) from
either the official NIH release or the Kaggle mirror
(`nih-chest-xrays/data`); images themselves come from the
[`alkzar90/NIH-Chest-X-ray-dataset`](https://huggingface.co/datasets/alkzar90/NIH-Chest-X-ray-dataset)
mirror on Hugging Face (12 `images_0XX.zip` archives, several GB each).

```
python3 -c "import kaggle; kaggle.api.authenticate(); kaggle.api.dataset_download_file('nih-chest-xrays/data', 'Data_Entry_2017.csv', path='.')"
unzip Data_Entry_2017.csv.zip

python3 build_xray_subset.py --output-dir <this folder>
```

1. For each of the 10 classes, pool every single-finding image with
   that label, shuffle (seed=0), and split the first 400 as train, the
   next 100 as test -- same scheme as the other `*_subset` datasets.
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
with a generic HTML 404, even to an unrelated dataset. 496 images had
already landed by then; the rest (4504) were fetched from the Hugging
Face mirror instead, using the zip range-read approach described above,
which never hits that kind of per-file-request limit.
