# Fashion_subset

An image-classification subset built from a clothing-image dataset,
matching [`HEST_subset`](../HEST_subset/README.md)'s schema: 10 classes,
500 images each (400 train / 100 test), 224x224px.

## Contents

```
Fashion_subset/
  train/<class>/<hash>.jpg   (400 per class, 224x224px)
  test/<class>/<hash>.jpg    (100 per class, 224x224px)
```

Classes (the 10 largest color+garment categories out of 24 in the
source, all with 500+ images; see "Note" below for why color+garment
rather than garment-type alone): `black_pants`, `white_dress`,
`red_dress`, `blue_pants`, `black_shoes`, `blue_shirt`, `black_shirt`,
`red_shoes`, `white_shoes`, `blue_shoes`.

## How it was built

Script: `data/fashion_dataset_prep/build_fashion_subset.py`.

Source: [`trolukovich/apparel-images-dataset`](https://www.kaggle.com/datasets/trolukovich/apparel-images-dataset)
on Kaggle -- 24 folders named `<color>_<garment>` (e.g. `black_pants`),
individually downloadable JPGs, 120-870 images per folder.

```
python3 build_fashion_subset.py --output-dir <this folder>
```

1. The dataset has no official train/test split, so for each of the 10
   classes: list all its files, shuffle (seed=0), take the first 500,
   split the first 400 as train and the remaining 100 as test -- same
   scheme as the other `*_subset` datasets.
2. Download each selected image individually via the Kaggle API (6
   parallel workers; lower concurrency than other builds, learned from
   an earlier throttling incident on a different dataset -- see
   `ChestXray14_subset`'s README). A couple of retry passes at lower
   concurrency were needed to clear ordinary `429` rate-limit responses.
3. Resize to 224x224 with PIL `BICUBIC` (same method
   `src/resize_dataset.py` uses for iNat-500), save as JPEG quality 90.

## Note

The source dataset's 24 classes are `<color>_<garment>` combinations
(e.g. `red_dress`, `blue_shoes`), not pure garment types -- there's no
single `dress` or `shoes` folder to draw 500+ images from directly.
Picking the top 10 by count, as done here, happens to land on 4
garment types (`pants`, `dress`, `shoes`, `shirt`) each split across 2-3
colors, rather than 10 distinct garment types.
