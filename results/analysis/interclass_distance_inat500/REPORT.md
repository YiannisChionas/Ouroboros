# Inter-class distance report

Backbone: `hf-hub:YiannisChionas/vit_small_patch16_224.inat500` (frozen, pretrained from scratch on iNat-500, not domain-specific). Prototypes/bootstrap from `train.txt`; difficulty numbers always fit on train, evaluate on test.

## Within-domain difficulty: k-NN and linear probe (the actual difficulty measure)

10-way classification within each domain's own classes, frozen features, fit on train / evaluated on test. k-NN: k=20, cosine distance. Linear probe: logistic regression. This replaces in-domain prototype distance as the number to trust for "how hard is this domain" -- see the note below on why that one isn't a difficulty measure.

| Domain | k-NN acc | Linear-probe acc | In-domain prototype distance (spread, not difficulty) |
|---|---|---|---|
| ChestXray14_subset | 0.171 | 0.223 | 0.011 |
| GalaxyZoo2_subset | 0.230 | 0.300 | 0.017 |
| Buildings_subset | 0.450 | 0.514 | 0.261 |
| Fish_subset | 0.608 | 0.680 | 0.474 |
| HEST_subset | 0.673 | 0.709 | 0.441 |
| Food101_subset | 0.658 | 0.758 | 0.395 |
| GTSRB_subset | 0.621 | 0.759 | 0.251 |
| Fashion_subset | 0.847 | 0.901 | 0.513 |
| RESISC45_subset | 0.895 | 0.922 | 0.654 |
| PlantDisease_subset | 0.975 | 0.987 | 0.388 |

## In-dataset: prototype spread within each domain (not a difficulty measure)

Mean pairwise cosine distance between a domain's own 10 class prototypes. All classes of a domain share a large common direction (the "domain mean"), so this shrinks toward 0 regardless of real separability, and the scale is not comparable across domains -- use the k-NN / linear-probe table above for actual difficulty.

| Domain | Mean in-domain distance |
|---|---|
| RESISC45_subset | 0.654 |
| Fashion_subset | 0.513 |
| Fish_subset | 0.474 |
| HEST_subset | 0.441 |
| Food101_subset | 0.395 |
| PlantDisease_subset | 0.388 |
| Buildings_subset | 0.261 |
| GTSRB_subset | 0.251 |
| GalaxyZoo2_subset | 0.017 |
| ChestXray14_subset | 0.011 |

## Between tasks: how different each domain is from the others

Mean distance from a domain's classes to every other domain's classes. Closer domains (lower distance) are more likely to interfere with each other during continual learning. "Closest"/"farthest" are only reported when their 200-resample bootstrap 95% confidence intervals don't overlap the next domain's -- otherwise the raw numbers sit too close together in a narrow 0.7-1.0 band to trust the ranking.

| Domain | Mean distance to other domains | Closest domain | Farthest domain |
|---|---|---|---|
| HEST_subset | 0.912 | Fish_subset | Buildings_subset |
| GalaxyZoo2_subset | 0.886 | GTSRB_subset | RESISC45_subset (not confident vs Food101_subset) |
| Food101_subset | 0.881 | Fish_subset | PlantDisease_subset |
| ChestXray14_subset | 0.873 | Fashion_subset | PlantDisease_subset |
| RESISC45_subset | 0.899 | Buildings_subset | PlantDisease_subset |
| Fashion_subset | 0.860 | ChestXray14_subset | PlantDisease_subset |
| Fish_subset | 0.855 | Food101_subset | PlantDisease_subset |
| PlantDisease_subset | 0.972 | GalaxyZoo2_subset | ChestXray14_subset |
| GTSRB_subset | 0.848 | GalaxyZoo2_subset | PlantDisease_subset |
| Buildings_subset | 0.902 | RESISC45_subset | HEST_subset |

## Full domain x domain matrix

Rows/cols in task order; diagonal = in-domain spread (same numbers as above). Each cell: point estimate [200-resample 95% CI].

| | HEST_subset | GalaxyZoo2_subset | Food101_subset | ChestXray14_subset | RESISC45_subset | Fashion_subset | Fish_subset | PlantDisease_subset | GTSRB_subset | Buildings_subset |
|---|---|---|---|---|---|---|---|---|---|---|
| HEST_subset | 0.44 [0.44,0.45] | 0.83 [0.83,0.83] | 0.91 [0.91,0.92] | 0.95 [0.95,0.96] | 0.90 [0.90,0.91] | 0.92 [0.92,0.92] | 0.79 [0.79,0.80] | 0.97 [0.97,0.97] | 0.90 [0.89,0.90] | 1.03 [1.02,1.03] |
| GalaxyZoo2_subset | 0.83 [0.83,0.83] | 0.02 [0.02,0.02] | 0.95 [0.95,0.95] | 0.92 [0.92,0.92] | 0.96 [0.95,0.96] | 0.90 [0.90,0.90] | 0.90 [0.89,0.90] | 0.88 [0.88,0.88] | 0.73 [0.73,0.73] | 0.91 [0.91,0.92] |
| Food101_subset | 0.91 [0.91,0.92] | 0.95 [0.95,0.95] | 0.40 [0.40,0.41] | 0.85 [0.84,0.85] | 0.93 [0.93,0.94] | 0.80 [0.80,0.81] | 0.75 [0.75,0.76] | 0.98 [0.97,0.98] | 0.84 [0.83,0.85] | 0.92 [0.91,0.92] |
| ChestXray14_subset | 0.95 [0.95,0.96] | 0.92 [0.92,0.92] | 0.85 [0.84,0.85] | 0.01 [0.01,0.01] | 0.90 [0.90,0.91] | 0.71 [0.71,0.71] | 0.85 [0.85,0.86] | 1.03 [1.03,1.03] | 0.80 [0.80,0.81] | 0.85 [0.84,0.85] |
| RESISC45_subset | 0.90 [0.90,0.91] | 0.96 [0.95,0.96] | 0.93 [0.93,0.94] | 0.90 [0.90,0.91] | 0.65 [0.65,0.66] | 0.90 [0.90,0.90] | 0.84 [0.84,0.85] | 0.98 [0.98,0.98] | 0.90 [0.90,0.90] | 0.78 [0.78,0.79] |
| Fashion_subset | 0.92 [0.92,0.92] | 0.90 [0.90,0.90] | 0.80 [0.80,0.81] | 0.71 [0.71,0.71] | 0.90 [0.90,0.90] | 0.51 [0.51,0.52] | 0.81 [0.80,0.82] | 0.96 [0.96,0.96] | 0.83 [0.83,0.84] | 0.92 [0.92,0.93] |
| Fish_subset | 0.79 [0.79,0.80] | 0.90 [0.89,0.90] | 0.75 [0.75,0.76] | 0.85 [0.85,0.86] | 0.84 [0.84,0.85] | 0.81 [0.80,0.82] | 0.47 [0.48,0.50] | 1.01 [1.00,1.01] | 0.83 [0.83,0.84] | 0.91 [0.90,0.92] |
| PlantDisease_subset | 0.97 [0.97,0.97] | 0.88 [0.88,0.88] | 0.98 [0.97,0.98] | 1.03 [1.03,1.03] | 0.98 [0.98,0.98] | 0.96 [0.96,0.96] | 1.01 [1.00,1.01] | 0.39 [0.39,0.39] | 0.97 [0.97,0.97] | 0.97 [0.97,0.97] |
| GTSRB_subset | 0.90 [0.89,0.90] | 0.73 [0.73,0.73] | 0.84 [0.83,0.85] | 0.80 [0.80,0.81] | 0.90 [0.90,0.90] | 0.83 [0.83,0.84] | 0.83 [0.83,0.84] | 0.97 [0.97,0.97] | 0.25 [0.25,0.26] | 0.83 [0.83,0.84] |
| Buildings_subset | 1.03 [1.02,1.03] | 0.91 [0.91,0.92] | 0.92 [0.91,0.92] | 0.85 [0.84,0.85] | 0.78 [0.78,0.79] | 0.92 [0.92,0.93] | 0.91 [0.90,0.92] | 0.97 [0.97,0.97] | 0.83 [0.83,0.84] | 0.26 [0.26,0.27] |

## Files

- `domain_distance_heatmap.png` -- the 10x10 domain matrix above, as a heatmap.
- `class_distance_heatmap.png` -- all 100x100 class prototypes, full detail.
- `class_distance_matrix.npy`, `domain_distance_matrix.npy`, `domain_distance_bootstrap.npy` (shape `[B, n_domains, n_domains]`), `domain_names.json` -- raw arrays.
