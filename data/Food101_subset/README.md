# Food101_subset

An image-classification subset built from Food-101, matching
[`HEST_subset`](../HEST_subset/README.md)'s schema: 10 classes, 500
images each (400 train / 100 test), 224x224px.

## Contents

```
Food101_subset/
  train/<class>/<class>_<idx>.jpg   (400 per class, 224x224px)
  test/<class>/<class>_<idx>.jpg    (100 per class, 224x224px)
```

Classes (10 of Food-101's 101, picked for visual diversity across
cuisines/dish types): `pizza`, `sushi`, `hamburger`, `ice_cream`,
`tacos`, `ramen`, `waffles`, `chocolate_cake`, `caesar_salad`,
`french_fries`.

## How it was built

Script: `data/food101_dataset_prep/build_food101_subset.py`.

Source: [`ethz/food101`](https://huggingface.co/datasets/ethz/food101)
on Hugging Face -- the official Food-101 mirror, stored as 11 parquet
shards (8 train + 3 validation, ~470MB each, ~5GB total, 101 classes,
1000 images/class across both splits).

```
python3 build_food101_subset.py --output-dir <this folder>
```

1. Rather than downloading the full ~5GB of shards, each shard's
   per-row-group `label` min/max statistics are read first (a cheap
   metadata-only read), and only the row groups that actually contain
   one of the 10 selected classes get range-read -- the rest of each
   shard is never fetched.
2. Food-101's own train(750)/test(250) split is **not** used here (same
   choice as `RESISC45_subset`): all 1000 images per selected class
   (750 train + 250 validation) are pooled, shuffled (seed=0), and the
   first 400 become this subset's train, the next 100 its test.
3. Each image is decoded from its parquet-embedded bytes, converted to
   RGB, and resized to 224x224 with PIL `BICUBIC` -- the same method
   `src/resize_dataset.py` uses for iNat-500 -- then saved as JPEG
   quality 90.

## Note

Food-101's images vary in native size (max side 512px, JPEG, with some
intentional noise in the training labels per the original dataset);
this subset resizes all of them to 224x224 regardless of original size.
