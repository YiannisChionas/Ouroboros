# RESISC45_subset

An image-classification subset built from NWPU-RESISC45, matching
[`HEST_subset`](../HEST_subset/README.md)'s schema: 10 classes, 500
images each (400 train / 100 test), 224x224px.

## Contents

```
RESISC45_subset/
  train/<class>/<class>_<idx>.jpg   (400 per class, 224x224px)
  test/<class>/<class>_<idx>.jpg    (100 per class, 224x224px)
```

Classes (10 of RESISC45's 45, picked for visual/semantic diversity):
`airport`, `beach`, `forest`, `harbor`, `industrial_area`, `lake`,
`dense_residential`, `river`, `snowberg`, `stadium`.

## How it was built

Script: `data/resisc45_dataset_prep/build_resisc45_subset.py`.

Source: [`blanchon/RESISC45`](https://huggingface.co/datasets/blanchon/RESISC45)
on Hugging Face -- a public mirror of NWPU-RESISC45 (45 scene classes,
700 images each, native 256x256px, no auth required).

```
python3 build_resisc45_subset.py --output-dir <this folder> --workers 16
```

1. RESISC45 ships with no official train/test split, so for each of the
   10 chosen classes: shuffle its 700 image indices (seed=0), take the
   first 500, split the first 400 as train and the remaining 100 as
   test -- same scheme as `GalaxyZoo2_subset`/`HEST_subset`.
2. Download each selected image from the Hugging Face repo (16 parallel
   workers; the HF cache used during download is scratch and not kept).
3. Resize 256x256 -> 224x224 with PIL `BICUBIC`, saved as JPEG quality
   90 -- the same resize method `src/resize_dataset.py` uses for
   iNat-500 (shorter-side resize; here a plain resize since RESISC45
   images are already square, so it reduces to the same operation).

## Note

RESISC45 has no canonical train/test split (unlike HEST-bench's
WSI-level split or RESISC45-adjacent benchmarks that invent their own);
the 400/100 split here is this subset's own, not drawn from any
upstream file.
