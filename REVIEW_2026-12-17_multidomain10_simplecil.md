# Review 2026-12-17: SimpleCIL configs for multidomain10 + interclass-distance round 3

Covers commits `1e0a6ae` (SimpleCIL configs) and `b634824` (Fish -> Clam, interclass-distance round 2).
Kept as a separate file so that re-running `src/analyze_interclass_distance.py` does not overwrite it.

## How it was checked

- `configs/vit_small_in1k/multidomain10/simplecil.json` run end to end (`src/main_incremental.py`) on a fake
  100-class dataset with the multidomain10 layout (`train.txt` / `test.txt` / `classes.txt`, 224x224): 10 tasks of
  10 classes, 10 prototypes stored per task, `class_order` [0..99] kept unshuffled, `normalize: in21k` = (0.5, 0.5, 0.5)
  applied, exit 0. Re-run after the fixes below with `validation: 0.0`: same result.
- The iNat-500 config could not be run locally (the Hub repo is private and the local HF token had expired); it
  differs from the in1k config only in `network`, `normalize: in1k` (correct for that backbone) and the fixes below.
- New linear probe: `domain_difficulty()` run on synthetic data (20 classes sharing one direction, unit-norm
  features, 384-d), next to the old `LogisticRegression()` default. The full script was not run locally: scipy in
  the local test env fails to load on this macOS version (unrelated to the script).

## SimpleCIL configs

| # | Point | Status | Fix |
|---|---|---|---|
| 1 | **iNat-500 results path invalid on Windows.** With `experiment_path: null` the trainer builds `results/<network>/...`, i.e. `results/hf-hub:YiannisChionas/vit_small_patch16_224.inat500/multidomain10/simplecil/10`; `:` is not allowed in Windows folder names, so the logger fails when it creates the folder (on Linux it works but nests an odd `hf-hub:YiannisChionas/` folder). | Fixed | `"experiment_path": "vit_small_inat500/multidomain10/simplecil/10"`. |
| 2 | **Private Hub repo.** `hf-hub:YiannisChionas/vit_small_patch16_224.inat500` needs a Hugging Face login on every machine that runs it (an `HF_TOKEN` on the HPC). | Note | None needed in the config. |
| 3 | **`last_layer_analysis: true` plots untrained heads.** SimpleCIL never trains the linear heads, so the weight/bias plots show their random initialization. Earlier SimpleCIL configs left it off. | Fixed | `false` in both configs. |
| 4 | **Prototypes used 360 of 400 train images.** The loader's default `validation: 0.1` holds out 10% of train; SimpleCIL never uses the validation split for anything but its transform. | Fixed | `"validation": 0.0` in both configs: prototypes from all 400 images per class. |
| 5 | **Older config with the normalization bug.** `configs/vit_small_in1k/food101/simplecil.json` uses `normalize: in1k` with `vit_small_patch16_224.augreg_in1k`, which expects (0.5, 0.5, 0.5); any past result from it ran on off-distribution inputs. | Open (outside this commit) | Switch it to `in21k` before re-running; treat its past numbers as affected. |

## Interclass-distance script (round 3)

| # | Point | Status | Fix |
|---|---|---|---|
| 6 | **Linear probe used a fixed C=1.** `LogisticRegression()` on unit-norm features with the default C: one fixed penalty can over- or under-regularize depending on how close a domain's classes sit, and the ChestXray14 / GalaxyZoo2 probe numbers (~0.22-0.35) depend on it. | Fixed | `LogisticRegressionCV(Cs=[0.1, 1, 10, 100, 1000], cv=5)` on train; the grid contains 1, so CV can fall back to the old setting. The chosen C is reported per domain (new "Probe C" column). Standardizing the features was tried and dropped: on the synthetic test it scored at or below the old default (0.67 vs 0.73), while the CV-only version matched or beat it (0.73 / 0.67 and 0.25 / 0.27 vs 0.73 and 0.26). Whether the real reports change is unknown until the script is re-run. |
| 7 | **Unused constant.** `AGREE_THRESHOLD = 0.7` was not used, and its comment described the bootstrap overlap check; the 0.7 threshold that is used lives in `compare_interclass_distance.py`. | Fixed | Removed. |
| 8 | **Fish duplicates unchecked** (web-scraped source). | Open | Exact (MD5) and near (perceptual hash) duplicate check, see `data/Fish_subset/README.md`. |

## To do on the Windows PC

1. Re-run `src/analyze_interclass_distance.py` for both backbones and `src/compare_interclass_distance.py` (point 6
   changes the probe column; the rest of the report is unchanged).
2. Run both SimpleCIL configs.
