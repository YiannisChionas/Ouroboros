# Backbone comparison: inter-class distance report

Comparing `ImageNet` (results/analysis/interclass_distance) vs `iNat500` (results/analysis/interclass_distance_inat500) -- same classes, same images, different frozen feature extractor.

## Agreement between the two backbones

| | In-domain spread (10 domains) | Between-domain distance (90 off-diagonal pairs) |
|---|---|---|
| Pearson r | 0.848 | 0.375 |
| Spearman rho | 0.830 | 0.286 |

**In-domain spread: the backbones agree** (Spearman 0.830 >= 0.7) on *which* domains/pairs are more or less separable, even though the absolute numbers differ -- this finding is about the data, not one backbone's blind spots.

**Between-domain distance: the backbones do not agree** (Spearman 0.286 < 0.7) on which domains/pairs rank where. Any conclusion drawn from this column (e.g. "closest domain", a task order) is backbone-dependent and should not be trusted.

## In-dataset spread, side by side

| Domain | ImageNet | iNat500 | Rank (ImageNet) | Rank (iNat500) |
|---|---|---|---|---|
| Fashion_subset | 0.502 | 0.513 | 1 | 2 |
| Fish_subset | 0.498 | 0.474 | 2 | 3 |
| RESISC45_subset | 0.454 | 0.654 | 3 | 1 |
| Food101_subset | 0.369 | 0.395 | 4 | 5 |
| Buildings_subset | 0.304 | 0.261 | 5 | 7 |
| GTSRB_subset | 0.220 | 0.251 | 6 | 8 |
| HEST_subset | 0.207 | 0.441 | 7 | 4 |
| PlantDisease_subset | 0.156 | 0.388 | 8 | 6 |
| GalaxyZoo2_subset | 0.024 | 0.017 | 9 | 9 |
| ChestXray14_subset | 0.011 | 0.011 | 10 | 10 |

## Full domain x domain matrix, both backbones in one cell

Each cell: `ImageNet / iNat500`. Diagonal = in-domain spread (same numbers as the table above).

| | HEST_subset | GalaxyZoo2_subset | Food101_subset | ChestXray14_subset | RESISC45_subset | Fashion_subset | Fish_subset | PlantDisease_subset | GTSRB_subset | Buildings_subset |
|---|---|---|---|---|---|---|---|---|---|---|
| HEST_subset | 0.21 / 0.44 | 0.77 / 0.83 | 0.85 / 0.91 | 0.77 / 0.95 | 0.88 / 0.90 | 0.87 / 0.92 | 0.70 / 0.79 | 0.77 / 0.97 | 1.07 / 0.90 | 1.04 / 1.03 |
| GalaxyZoo2_subset | 0.77 / 0.83 | 0.02 / 0.02 | 0.91 / 0.95 | 0.82 / 0.92 | 0.79 / 0.96 | 0.95 / 0.90 | 0.84 / 0.90 | 0.92 / 0.88 | 0.72 / 0.73 | 0.81 / 0.91 |
| Food101_subset | 0.85 / 0.91 | 0.91 / 0.95 | 0.37 / 0.40 | 0.92 / 0.85 | 0.96 / 0.93 | 0.91 / 0.80 | 0.82 / 0.75 | 0.83 / 0.98 | 0.95 / 0.84 | 0.94 / 0.92 |
| ChestXray14_subset | 0.77 / 0.95 | 0.82 / 0.92 | 0.92 / 0.85 | 0.01 / 0.01 | 0.95 / 0.90 | 0.82 / 0.71 | 0.93 / 0.85 | 1.00 / 1.03 | 0.92 / 0.80 | 0.93 / 0.85 |
| RESISC45_subset | 0.88 / 0.90 | 0.79 / 0.96 | 0.96 / 0.93 | 0.95 / 0.90 | 0.45 / 0.65 | 0.95 / 0.90 | 0.85 / 0.84 | 0.89 / 0.98 | 0.90 / 0.90 | 0.70 / 0.78 |
| Fashion_subset | 0.87 / 0.92 | 0.95 / 0.90 | 0.91 / 0.80 | 0.82 / 0.71 | 0.95 / 0.90 | 0.50 / 0.51 | 0.95 / 0.81 | 0.94 / 0.96 | 0.89 / 0.83 | 0.96 / 0.92 |
| Fish_subset | 0.70 / 0.79 | 0.84 / 0.90 | 0.82 / 0.75 | 0.93 / 0.85 | 0.85 / 0.84 | 0.95 / 0.81 | 0.50 / 0.47 | 0.82 / 1.01 | 0.93 / 0.83 | 0.90 / 0.91 |
| PlantDisease_subset | 0.77 / 0.97 | 0.92 / 0.88 | 0.83 / 0.98 | 1.00 / 1.03 | 0.89 / 0.98 | 0.94 / 0.96 | 0.82 / 1.01 | 0.16 / 0.39 | 1.08 / 0.97 | 0.96 / 0.97 |
| GTSRB_subset | 1.07 / 0.90 | 0.72 / 0.73 | 0.95 / 0.84 | 0.92 / 0.80 | 0.90 / 0.90 | 0.89 / 0.83 | 0.93 / 0.83 | 1.08 / 0.97 | 0.22 / 0.25 | 0.78 / 0.83 |
| Buildings_subset | 1.04 / 1.03 | 0.81 / 0.91 | 0.94 / 0.92 | 0.93 / 0.85 | 0.70 / 0.78 | 0.96 / 0.92 | 0.90 / 0.91 | 0.96 / 0.97 | 0.78 / 0.83 | 0.30 / 0.26 |
