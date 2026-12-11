# HEST_subset

An image-classification subset built from the local `hest-bench` dataset
(HEST-bench, not the full HEST-1k). For a standalone image-classification
experiment -- unrelated to the HEST-1k RNA-CDM diffusion reproduction, so
patches are kept at their native resolution rather than resized to match
that project's 256x256/128um convention.

## Contents

10 cancer types, 500 patches each (400 train / 100 test), all at native
224x224px (0.5um/px effective resolution, per HEST-bench's own patch
extraction -- no resizing applied here):

```
HEST_subset/
  train/<cancer_type>/<wsi_id>_<patch_idx>.png   (400 per type)
  test/<cancer_type>/<wsi_id>_<patch_idx>.png    (100 per type)
```

Cancer types: CCRCC, COAD, HCC, IDC, LUNG, LYMPH_IDC, PAAD, PRAD, READ, SKCM.

## How it was built

Script: `hest_dataset_prep/build_hest_classification_subset.py` in the
MM-SDG repo, run locally (no cluster/HPC involvement):

```
python build_hest_classification_subset.py --hest-bench-dir hest-bench --output-dir <this folder>
```

1. For each cancer type, list all WSI ids from `hest-bench/<type>/patches/*.h5`.
2. **Split WSIs into train/test** (WSI-level fallback, `test_frac=0.2`,
   seed=0) -- the same algorithm as
   `hpc_experiment_multicancer/data_utils_multicancer.py`'s
   `split_train_test_wsis` uses when no `patient` metadata is available
   (confirmed: the local hest-bench `.h5ad` files have no patient field).
   No single WSI's patches end up in both train and test.
3. Pool all patches across the train-split WSIs, shuffle (seed=0), and
   take the first 400. Same for the test-split WSIs (seed=1), taking 100.
4. Save each picked patch directly from its `.h5` file's `img` dataset as
   a PNG, named `<wsi_id>_<patch_idx>.png` -- no resizing or other
   preprocessing.

## Note

HEST-bench's own `splits/train_*.csv` / `test_*.csv` files (inside each
cancer-type folder) are a different, k-fold benchmark split used for
HEST's own regression/classification benchmarks -- not used here. This
dataset uses its own WSI-level split as described above.
