# Backbone comparison: inter-class distance report

Comparing `ImageNet` (results/analysis/interclass_distance) vs `iNat500` (results/analysis/interclass_distance_inat500) -- same classes, same images, different frozen feature extractor.

## Agreement between the two backbones

| | In-domain spread (10 domains) | Between-domain distance (90 off-diagonal pairs) |
|---|---|---|
| Pearson r | 0.869 | 0.371 |
| Spearman rho | 0.842 | 0.291 |

High correlation means the two backbones agree on *which* domains/pairs are more or less separable, even if the absolute numbers differ -- i.e. the finding is about the data, not an artifact of one backbone's blind spots.

## In-dataset spread, side by side

| Domain | ImageNet | iNat500 | Rank (ImageNet) | Rank (iNat500) |
|---|---|---|---|---|
| Fish_subset | 0.506 | 0.487 | 1 | 3 |
| Fashion_subset | 0.504 | 0.507 | 2 | 2 |
| RESISC45_subset | 0.456 | 0.662 | 3 | 1 |
| Food101_subset | 0.382 | 0.422 | 4 | 5 |
| Buildings_subset | 0.308 | 0.276 | 5 | 8 |
| HEST_subset | 0.266 | 0.457 | 6 | 4 |
| GTSRB_subset | 0.252 | 0.278 | 7 | 7 |
| PlantDisease_subset | 0.161 | 0.397 | 8 | 6 |
| GalaxyZoo2_subset | 0.023 | 0.019 | 9 | 9 |
| ChestXray14_subset | 0.014 | 0.014 | 10 | 10 |

## Full domain x domain matrix, both backbones in one cell

Each cell: `ImageNet / iNat500`. Diagonal = in-domain spread (same numbers as the table above).

| | HEST_subset | GalaxyZoo2_subset | Food101_subset | ChestXray14_subset | RESISC45_subset | Fashion_subset | Fish_subset | PlantDisease_subset | GTSRB_subset | Buildings_subset |
|---|---|---|---|---|---|---|---|---|---|---|
| HEST_subset | 0.27 / 0.46 | 0.78 / 0.84 | 0.85 / 0.93 | 0.77 / 0.96 | 0.89 / 0.91 | 0.87 / 0.91 | 0.73 / 0.81 | 0.78 / 0.95 | 1.07 / 0.91 | 1.04 / 1.02 |
| GalaxyZoo2_subset | 0.78 / 0.84 | 0.02 / 0.02 | 0.91 / 0.95 | 0.83 / 0.92 | 0.79 / 0.96 | 0.95 / 0.90 | 0.84 / 0.90 | 0.92 / 0.88 | 0.74 / 0.76 | 0.82 / 0.90 |
| Food101_subset | 0.85 / 0.93 | 0.91 / 0.95 | 0.38 / 0.42 | 0.92 / 0.85 | 0.96 / 0.94 | 0.91 / 0.80 | 0.83 / 0.78 | 0.83 / 0.97 | 0.94 / 0.85 | 0.94 / 0.92 |
| ChestXray14_subset | 0.77 / 0.96 | 0.83 / 0.92 | 0.92 / 0.85 | 0.01 / 0.01 | 0.95 / 0.91 | 0.82 / 0.71 | 0.93 / 0.86 | 0.99 / 1.03 | 0.92 / 0.83 | 0.93 / 0.84 |
| RESISC45_subset | 0.89 / 0.91 | 0.79 / 0.96 | 0.96 / 0.94 | 0.95 / 0.91 | 0.46 / 0.66 | 0.95 / 0.91 | 0.85 / 0.85 | 0.90 / 0.98 | 0.91 / 0.91 | 0.70 / 0.80 |
| Fashion_subset | 0.87 / 0.91 | 0.95 / 0.90 | 0.91 / 0.80 | 0.82 / 0.71 | 0.95 / 0.91 | 0.50 / 0.51 | 0.95 / 0.80 | 0.94 / 0.96 | 0.90 / 0.85 | 0.96 / 0.93 |
| Fish_subset | 0.73 / 0.81 | 0.84 / 0.90 | 0.83 / 0.78 | 0.93 / 0.86 | 0.85 / 0.85 | 0.95 / 0.80 | 0.51 / 0.49 | 0.83 / 1.00 | 0.94 / 0.86 | 0.90 / 0.92 |
| PlantDisease_subset | 0.78 / 0.95 | 0.92 / 0.88 | 0.83 / 0.97 | 0.99 / 1.03 | 0.90 / 0.98 | 0.94 / 0.96 | 0.83 / 1.00 | 0.16 / 0.40 | 1.07 / 0.97 | 0.96 / 0.97 |
| GTSRB_subset | 1.07 / 0.91 | 0.74 / 0.76 | 0.94 / 0.85 | 0.92 / 0.83 | 0.91 / 0.91 | 0.90 / 0.85 | 0.94 / 0.86 | 1.07 / 0.97 | 0.25 / 0.28 | 0.79 / 0.84 |
| Buildings_subset | 1.04 / 1.02 | 0.82 / 0.90 | 0.94 / 0.92 | 0.93 / 0.84 | 0.70 / 0.80 | 0.96 / 0.93 | 0.90 / 0.92 | 0.96 / 0.97 | 0.79 / 0.84 | 0.31 / 0.28 |

## Review notes (2026-12-17)

- **Normalization bug -- fixed.** The ImageNet column used to come from a normalization bug
  (ImageNet mean/std fed to `augreg_in1k`, which actually expects 0.5/0.5/0.5 -- see
  `interclass_distance/REPORT.md`). The correlations and ranks above are from the corrected
  re-run; the Hub config for the iNat500 model was also fixed (it had the same wrong
  mean/std, from a different cause -- see `interclass_distance_inat500/REPORT.md`).
- **Only the in-domain ranking agrees across backbones (still true after the fix).** Pearson
  0.869 / Spearman 0.842 for in-domain spread, vs. 0.371 / 0.291 for between-domain distance
  (even weaker than before the fix). Most between-domain values also sit in a narrow 0.7-1.0
  band, so "closest domain" and any task order derived from it are not robust -- that
  conclusion holds, if anything more strongly, after the fix.
- **In-domain distance is not a difficulty measure (still open).** Prototypes are means of
  L2-normalized features, and all classes of a domain share a large common direction, so
  in-domain distances shrink towards 0 regardless of real separability; the scale is also not
  comparable across domains. A per-domain k-NN / linear-probe accuracy on the frozen features
  would measure task difficulty directly; not done here.
- **Test split (still open).** Prototypes are computed on `test.txt`; recompute on `train.txt`
  if these numbers are used to choose a task order.
