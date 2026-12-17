# Backbone comparison: inter-class distance report

Comparing `ImageNet` (results/analysis/interclass_distance) vs `iNat500` (results/analysis/interclass_distance_inat500) -- same classes, same images, different frozen feature extractor.

## Agreement between the two backbones

| | In-domain spread (10 domains) | Between-domain distance (90 off-diagonal pairs) |
|---|---|---|
| Pearson r | 0.895 | 0.456 |
| Spearman rho | 0.818 | 0.372 |

High correlation means the two backbones agree on *which* domains/pairs are more or less separable, even if the absolute numbers differ -- i.e. the finding is about the data, not an artifact of one backbone's blind spots.

## In-dataset spread, side by side

| Domain | ImageNet | iNat500 | Rank (ImageNet) | Rank (iNat500) |
|---|---|---|---|---|
| Fish_subset | 0.444 | 0.487 | 1 | 3 |
| RESISC45_subset | 0.443 | 0.662 | 2 | 1 |
| Fashion_subset | 0.438 | 0.507 | 3 | 2 |
| Food101_subset | 0.300 | 0.422 | 4 | 5 |
| Buildings_subset | 0.293 | 0.276 | 5 | 8 |
| GTSRB_subset | 0.248 | 0.278 | 6 | 7 |
| HEST_subset | 0.238 | 0.457 | 7 | 4 |
| PlantDisease_subset | 0.174 | 0.397 | 8 | 6 |
| GalaxyZoo2_subset | 0.014 | 0.019 | 9 | 9 |
| ChestXray14_subset | 0.013 | 0.014 | 10 | 10 |

## Full domain x domain matrix, both backbones in one cell

Each cell: `ImageNet / iNat500`. Diagonal = in-domain spread (same numbers as the table above).

| | HEST_subset | GalaxyZoo2_subset | Food101_subset | ChestXray14_subset | RESISC45_subset | Fashion_subset | Fish_subset | PlantDisease_subset | GTSRB_subset | Buildings_subset |
|---|---|---|---|---|---|---|---|---|---|---|
| HEST_subset | 0.24 / 0.46 | 0.74 / 0.84 | 0.79 / 0.93 | 0.76 / 0.96 | 0.79 / 0.91 | 0.80 / 0.91 | 0.70 / 0.81 | 0.70 / 0.95 | 0.95 / 0.91 | 1.02 / 1.02 |
| GalaxyZoo2_subset | 0.74 / 0.84 | 0.01 / 0.02 | 0.85 / 0.95 | 0.73 / 0.92 | 0.75 / 0.96 | 0.85 / 0.90 | 0.83 / 0.90 | 0.92 / 0.88 | 0.71 / 0.76 | 0.77 / 0.90 |
| Food101_subset | 0.79 / 0.93 | 0.85 / 0.95 | 0.30 / 0.42 | 0.82 / 0.85 | 0.88 / 0.94 | 0.82 / 0.80 | 0.72 / 0.78 | 0.78 / 0.97 | 0.85 / 0.85 | 0.89 / 0.92 |
| ChestXray14_subset | 0.76 / 0.96 | 0.73 / 0.92 | 0.82 / 0.85 | 0.01 / 0.01 | 0.88 / 0.91 | 0.76 / 0.71 | 0.84 / 0.86 | 0.92 / 1.03 | 0.84 / 0.83 | 0.90 / 0.84 |
| RESISC45_subset | 0.79 / 0.91 | 0.75 / 0.96 | 0.88 / 0.94 | 0.88 / 0.91 | 0.44 / 0.66 | 0.86 / 0.91 | 0.74 / 0.85 | 0.84 / 0.98 | 0.83 / 0.91 | 0.71 / 0.80 |
| Fashion_subset | 0.80 / 0.91 | 0.85 / 0.90 | 0.82 / 0.80 | 0.76 / 0.71 | 0.86 / 0.91 | 0.44 / 0.51 | 0.87 / 0.80 | 0.92 / 0.96 | 0.80 / 0.85 | 0.89 / 0.93 |
| Fish_subset | 0.70 / 0.81 | 0.83 / 0.90 | 0.72 / 0.78 | 0.84 / 0.86 | 0.74 / 0.85 | 0.87 / 0.80 | 0.44 / 0.49 | 0.79 / 1.00 | 0.86 / 0.86 | 0.84 / 0.92 |
| PlantDisease_subset | 0.70 / 0.95 | 0.92 / 0.88 | 0.78 / 0.97 | 0.92 / 1.03 | 0.84 / 0.98 | 0.92 / 0.96 | 0.79 / 1.00 | 0.17 / 0.40 | 1.03 / 0.97 | 0.97 / 0.97 |
| GTSRB_subset | 0.95 / 0.91 | 0.71 / 0.76 | 0.85 / 0.85 | 0.84 / 0.83 | 0.83 / 0.91 | 0.80 / 0.85 | 0.86 / 0.86 | 1.03 / 0.97 | 0.25 / 0.28 | 0.77 / 0.84 |
| Buildings_subset | 1.02 / 1.02 | 0.77 / 0.90 | 0.89 / 0.92 | 0.90 / 0.84 | 0.71 / 0.80 | 0.89 / 0.93 | 0.84 / 0.92 | 0.97 / 0.97 | 0.77 / 0.84 | 0.29 / 0.28 |
