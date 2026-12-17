# Fish_subset

An image-classification subset of fish and seafood, matching
[`HEST_subset`](../HEST_subset/README.md)'s schema: 10 classes, 500
images each (400 train / 100 test), 224x224px.

## Contents

```
Fish_subset/
  train/<class>/<idx>.jpg   (400 per class, 224x224px)
  test/<class>/<idx>.jpg    (100 per class, 224x224px)
```

Classes (7 fish species + 3 other seafood -- see "How it was built" for
why two sources were needed): `Black_Sea_Sprat`, `Gilt_Head_Bream`,
`Hourse_Mackerel`, `Red_Mullet`, `Red_Sea_Bream`, `Sea_Bass`, `Trout`,
`Shrimp`, `Lobster`, `Crab`.

## How it was built

Script: `data/fish_dataset_prep/build_fish_subset.py`.

No single clean dataset had 10 fish/seafood classes with 500+ images
each, so this pulls from two Kaggle sources:

- [`crowww/a-large-scale-fish-dataset`](https://www.kaggle.com/datasets/crowww/a-large-scale-fish-dataset) --
  9 total classes (8 fish species + Shrimp), 1000 clean pre-cropped
  images each. 7 of the 8 species are used here (`Striped Red Mullet`
  dropped as redundant with `Red Mullet`), plus `Shrimp`.
- [`ismail703/marine-animals-dataset`](https://www.kaggle.com/datasets/ismail703/marine-animals-dataset) --
  20 marine-animal categories; `Lobster` and `Crab` (870-2200+ images
  each) fill out the other two seafood classes.

```
python3 build_fish_subset.py --output-dir <this folder>
```

1. Neither source has an official train/test split matching our sizes,
   so for each class: list all its files, shuffle (seed=0), take the
   first 500, split the first 400 as train and the remaining 100 as
   test -- same scheme as the other `*_subset` datasets.
2. Download each selected image individually via the Kaggle API (6
   parallel workers, with retry passes at lower concurrency for
   ordinary `429` rate-limit responses -- same approach as
   `Fashion_subset`).
3. Resize to 224x224 with PIL `BICUBIC` (same method
   `src/resize_dataset.py` uses for iNat-500), save as JPEG quality 90.

## Note

A few images in `ismail703/marine-animals-dataset` are large enough
that Kaggle's API auto-wraps them in a `.zip` on download (the same
behavior seen for small text files elsewhere, just triggered by size
here instead); the build script does not currently auto-detect this,
so two such files needed a one-off manual `unzip` during the original
build. If a future rebuild hits a `FileNotFoundError` pointing at a
`.zip` sibling of the expected image, that is this same case.

## Known issues (to verify)

1. **Near-duplicates across train/test (7 fish + Shrimp).** Descriptions of `crowww/a-large-scale-fish-dataset`
   (Ulucan et al., ASYU 2020) say the 1000 images per class were reached by augmentation (flips and rotations) of
   fewer originals. The random per-image split above then puts flipped / rotated copies of the same fish in
   both train and test. The file names (`00001.png`, ...) do not identify the original, so the check needs
   image hashes that ignore flips and 90-degree rotations (e.g. the minimum perceptual hash over the 8
   dihedral transforms), grouping, then a split by group.
2. **Source shortcut (Lobster, Crab).** These two classes come from `ismail703/marine-animals-dataset` (natural
   photos), the other eight from `crowww` (supermarket fish on a tray, same setup). A model can tell
   Lobster/Crab apart from the rest by photo style alone, so they are easier than the other eight for the
   wrong reason. Per-class accuracy on this domain will show it (Lobster/Crab near 100% from the first epoch).
