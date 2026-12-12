# GTSRB_subset

An image-classification subset of German traffic signs, matching
[`HEST_subset`](../HEST_subset/README.md)'s schema: 10 classes, 500
images each (400 train / 100 test), 224x224px.

## Contents

```
GTSRB_subset/
  train/<class>/<idx>.jpg   (400 per class, 224x224px)
  test/<class>/<idx>.jpg    (100 per class, 224x224px)
```

Classes (10 of the 24 classes with 500+ images out of 43 total, picked
for sign-type diversity rather than just the 10 largest, since several
of those are near-duplicate speed-limit variants): `Yield`,
`Priority_road`, `Keep_right`, `No_passing_over_3.5t`, `Road_work`,
`General_caution`, `Ahead_only`, `No_entry`, `Stop`,
`Wild_animals_crossing`.

## How it was built

Script: `data/gtsrb_dataset_prep/build_gtsrb_subset.py`.

Source: [`meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
on Kaggle (the German Traffic Sign Recognition Benchmark), images
individually downloadable, folder-per-class under `Train/<classId>/`.

```
python3 build_gtsrb_subset.py --output-dir <this folder>
```

1. GTSRB's images are consecutive video frames of the same physical
   sign ("tracks" of ~30 frames each), encoded in the filename as
   `<classId>_<trackId>_<frame>.png`. Splitting by image alone would
   put near-duplicate frames of the same sign in both train and test,
   so this splits by **track** first (test_frac~0.2, same scheme as
   `HEST_subset`'s WSI-level split and `ChestXray14_subset`'s
   patient-level split), then pools and samples frames within each
   side down to 400 train / 100 test.
2. The full file listing is paginated once (not once per class --
   an earlier version of this script did that and was far slower than
   necessary) and bucketed locally by class id.
3. Each selected image is downloaded individually via the Kaggle API (6
   parallel workers, with a retry pass at lower concurrency for
   ordinary `429` rate-limit responses -- same approach as
   `Fashion_subset`/`Fish_subset`), resized to 224x224 with PIL
   `BICUBIC`, and saved as `.jpg` (the source files are `.png`, but
   everything in this repo's `*_subset` datasets is saved as JPEG for
   consistency -- an earlier version of this script kept the `.png`
   extension while saving JPEG-encoded data, a mismatch that's since
   been fixed).
