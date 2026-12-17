# Fish_subset

An image-classification subset of marine life, matching
[`HEST_subset`](../HEST_subset/README.md)'s schema: 10 classes, 500
images each (400 train / 100 test), 224x224px.

## Contents

```
Fish_subset/
  train/<class>/<idx>.jpg   (400 per class, 224x224px)
  test/<class>/<idx>.jpg    (100 per class, 224x224px)
```

Classes: `Fish`, `Shark`, `Eel`, `Puffer`, `Octopus`, `Crab`, `Lobster`,
`Squid`, `Jelly_Fish`, `Sea_Ray`.

## How it was built

Script: `data/fish_dataset_prep/build_fish_subset.py`.

Source: [`ismail703/marine-animals-dataset`](https://www.kaggle.com/datasets/ismail703/marine-animals-dataset)
on Kaggle -- a single source covering all 10 classes (870+ images
each), individually downloadable JPGs, `<split>/<class>/<class>_<idx>.jpg`.

```
python3 build_fish_subset.py --output-dir <this folder>
```

1. The dataset's own split only has 20 test images per class (too few
   for our 100/class), and there's no known within-class
   near-duplication issue for this source, so for each class: pool
   both of its upstream splits, shuffle (seed=0), take the first 500,
   split the first 400 as train and the remaining 100 as test -- same
   scheme as the other `*_subset` datasets.
2. The full file listing is paginated once (not once per class) and
   bucketed locally by class, pooling across upstream splits.
3. Each selected image is downloaded individually via the Kaggle API (6
   parallel workers, with a retry pass at lower concurrency for
   ordinary `429` rate-limit responses), resized to 224x224 with PIL
   `BICUBIC` (same method `src/resize_dataset.py` uses for iNat-500),
   and saved as JPEG quality 90.

## Note

An earlier version of this subset mixed two sources -- 7 fish species
+ Shrimp from `crowww/a-large-scale-fish-dataset`, plus Lobster/Crab
from this same marine-animals-dataset, to reach 10 classes since
neither source alone had enough. That version had two confirmed
problems, found by inspection after the fact:

1. **Near-duplicate leakage.** `crowww`'s images are augmented
   (flips/rotations) from fewer originals, with no filename trace back
   to the original, so the per-image train/test split put near-
   duplicate copies of the same fish in both splits.
2. **Style shortcut.** Lobster/Crab came from a visually different
   source (natural photos) than the other 8 classes (supermarket fish
   on a tray), letting a model separate them by photo style alone
   rather than content.

Both problems are specific to mixing sources; using one consistent
source for all 10 classes (this version) avoids both rather than
patching either individually. A perceptual-hash dedup of `crowww`'s
images (to fix problem 1 while keeping fish-species-specific classes)
was considered and rejected in favor of the simpler single-source fix,
since problem 2 would have remained regardless.

## Open points (review 2026-12-17, round 2) -- status, suggested fix

| # | Point | Status | Suggested fix |
|---|---|---|---|
| 1 | **Two-source version: near-duplicates** (augmented `crowww` images across the per-image split). | Fixed (single source) | Done. |
| 2 | **Two-source version: style shortcut** (Lobster/Crab from another source). | Fixed (single source) | Done. |
| 3 | **`Fish` overlaps other classes.** Shark, Eel and Puffer are fish too, so `Fish` has no clean boundary with three other classes: label ambiguity, not just a hard class. | Open | Replace `Fish` with another of the source's 20 categories that is disjoint from the other nine and has 500+ images, or keep it and report per-class confusion with Shark/Eel/Puffer. |
| 4 | **Duplicates not checked.** The source is web-scraped; "no known near-duplication issue" is untested. | Open | (a) Exact: MD5 of the source bytes of every selected image, flag any hash seen twice (within a class across train/test, and across classes). (b) Near: perceptual hash (`imagehash.phash`, Hamming distance <= 6) on the 224px outputs, same comparisons. Drop or re-split duplicate groups before sampling 400/100, as for PlantDisease. |
