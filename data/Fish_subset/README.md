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

Classes: `Clam`, `Shark`, `Eel`, `Puffer`, `Octopus`, `Crab`, `Lobster`,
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
   for our 100/class), so for each class: pool both of its upstream
   splits, shuffle (seed=0), take the first 500, split the first 400
   as train and the remaining 100 as test -- same scheme as the other
   `*_subset` datasets.
2. The full file listing is paginated once (not once per class) and
   bucketed locally by class, pooling across upstream splits.
3. Each selected image is downloaded individually via the Kaggle API (6
   parallel workers, with a retry pass at lower concurrency for
   ordinary `429` rate-limit responses). A few of this source's larger
   files get auto-wrapped in a `.zip` by Kaggle's API on download (the
   same behavior seen elsewhere in this repo for small text files,
   just triggered by size here instead); if a rebuild hits a
   `FileNotFoundError` pointing at a `.zip` sibling of the expected
   image, extract it and re-run (the script skips files that already
   exist, so it resumes cleanly).
4. Each image is resized to 224x224 with PIL `BICUBIC` (same method
   `src/resize_dataset.py` uses for iNat-500) and saved as JPEG
   quality 90.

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
patching either individually.

A later version of this single-source subset used `Fish` as the 10th
class instead of `Clam`. That was also a problem: `Fish` is a generic
catch-all that overlaps `Shark`/`Eel`/`Puffer` (they're fish too), so
it had no clean label boundary with three of the other nine classes --
label ambiguity, not just a hard class. `Clam` (a bivalve mollusc) is
taxonomically and visually disjoint from all 9 other classes instead.

## Open points

- **Duplicates not checked.** The source is web-scraped; "no known
  near-duplication issue" (used to justify the simple per-image
  random split above, rather than grouping by some identifier first
  like `PlantDisease_subset`/`ChestXray14_subset`/`GTSRB_subset` do)
  is untested, not confirmed. Checking it needs: (a) exact duplicates
  -- hash the source bytes of every selected image, flag any hash seen
  twice (within a class across train/test, and across classes); (b)
  near duplicates -- perceptual hash (e.g. `imagehash.phash`, Hamming
  distance <= 6) on the 224px outputs, same comparisons. Any duplicate
  groups found would need re-splitting (group first, then sample),
  same as the fixes already applied to `PlantDisease_subset`/
  `GTSRB_subset`.
