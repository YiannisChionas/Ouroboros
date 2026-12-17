# Inter-class distance report

Backbone: `vit_small_patch16_224.augreg_in1k` (frozen, ImageNet-pretrained, not domain-specific). Prototypes/bootstrap from `train.txt`; difficulty numbers always fit on train, evaluate on test.

## Within-domain difficulty: k-NN and linear probe (the actual difficulty measure)

10-way classification within each domain's own classes, frozen features, fit on train / evaluated on test. k-NN: k=20, cosine distance. Linear probe: logistic regression. This replaces in-domain prototype distance as the number to trust for "how hard is this domain" -- see the note below on why that one isn't a difficulty measure.

| Domain | k-NN acc | Linear-probe acc | In-domain prototype distance (spread, not difficulty) |
|---|---|---|---|
| ChestXray14_subset | 0.148 | 0.228 | 0.011 |
| GalaxyZoo2_subset | 0.255 | 0.347 | 0.024 |
| Buildings_subset | 0.583 | 0.604 | 0.304 |
| HEST_subset | 0.715 | 0.720 | 0.207 |
| Fish_subset | 0.845 | 0.871 | 0.498 |
| GTSRB_subset | 0.721 | 0.885 | 0.220 |
| Food101_subset | 0.845 | 0.887 | 0.369 |
| RESISC45_subset | 0.945 | 0.955 | 0.454 |
| Fashion_subset | 0.908 | 0.964 | 0.502 |
| PlantDisease_subset | 0.974 | 0.980 | 0.156 |

## In-dataset: prototype spread within each domain (not a difficulty measure)

Mean pairwise cosine distance between a domain's own 10 class prototypes. All classes of a domain share a large common direction (the "domain mean"), so this shrinks toward 0 regardless of real separability, and the scale is not comparable across domains -- use the k-NN / linear-probe table above for actual difficulty.

| Domain | Mean in-domain distance |
|---|---|
| Fashion_subset | 0.502 |
| Fish_subset | 0.498 |
| RESISC45_subset | 0.454 |
| Food101_subset | 0.369 |
| Buildings_subset | 0.304 |
| GTSRB_subset | 0.220 |
| HEST_subset | 0.207 |
| PlantDisease_subset | 0.156 |
| GalaxyZoo2_subset | 0.024 |
| ChestXray14_subset | 0.011 |

## Between tasks: how different each domain is from the others

Mean distance from a domain's classes to every other domain's classes. Closer domains (lower distance) are more likely to interfere with each other during continual learning. "Closest"/"farthest" are only reported when their 200-resample bootstrap 95% confidence intervals don't overlap the next domain's -- otherwise the raw numbers sit too close together in a narrow 0.7-1.0 band to trust the ranking.

| Domain | Mean distance to other domains | Closest domain | Farthest domain |
|---|---|---|---|
| HEST_subset | 0.858 | Fish_subset | GTSRB_subset |
| GalaxyZoo2_subset | 0.837 | GTSRB_subset | Fashion_subset |
| Food101_subset | 0.899 | Fish_subset | RESISC45_subset |
| ChestXray14_subset | 0.896 | HEST_subset | PlantDisease_subset |
| RESISC45_subset | 0.875 | Buildings_subset | Food101_subset (not confident vs ChestXray14_subset) |
| Fashion_subset | 0.915 | ChestXray14_subset | Buildings_subset |
| Fish_subset | 0.860 | HEST_subset | Fashion_subset |
| PlantDisease_subset | 0.911 | HEST_subset | GTSRB_subset |
| GTSRB_subset | 0.915 | GalaxyZoo2_subset | PlantDisease_subset |
| Buildings_subset | 0.891 | RESISC45_subset | HEST_subset |

## Full domain x domain matrix

Rows/cols in task order; diagonal = in-domain spread (same numbers as above). Each cell: point estimate [200-resample 95% CI].

| | HEST_subset | GalaxyZoo2_subset | Food101_subset | ChestXray14_subset | RESISC45_subset | Fashion_subset | Fish_subset | PlantDisease_subset | GTSRB_subset | Buildings_subset |
|---|---|---|---|---|---|---|---|---|---|---|
| HEST_subset | 0.21 [0.20,0.21] | 0.77 [0.77,0.77] | 0.85 [0.85,0.86] | 0.77 [0.77,0.77] | 0.88 [0.88,0.89] | 0.87 [0.87,0.87] | 0.70 [0.70,0.70] | 0.77 [0.76,0.77] | 1.07 [1.06,1.07] | 1.04 [1.04,1.04] |
| GalaxyZoo2_subset | 0.77 [0.77,0.77] | 0.02 [0.02,0.03] | 0.91 [0.91,0.92] | 0.82 [0.82,0.83] | 0.79 [0.79,0.79] | 0.95 [0.94,0.95] | 0.84 [0.83,0.84] | 0.92 [0.92,0.92] | 0.72 [0.72,0.73] | 0.81 [0.81,0.82] |
| Food101_subset | 0.85 [0.85,0.86] | 0.91 [0.91,0.92] | 0.37 [0.36,0.38] | 0.92 [0.91,0.92] | 0.96 [0.95,0.96] | 0.91 [0.91,0.91] | 0.82 [0.82,0.82] | 0.83 [0.83,0.84] | 0.95 [0.94,0.95] | 0.94 [0.94,0.94] |
| ChestXray14_subset | 0.77 [0.77,0.77] | 0.82 [0.82,0.83] | 0.92 [0.91,0.92] | 0.01 [0.01,0.01] | 0.95 [0.95,0.96] | 0.82 [0.82,0.82] | 0.93 [0.93,0.93] | 1.00 [1.00,1.00] | 0.92 [0.91,0.92] | 0.93 [0.93,0.93] |
| RESISC45_subset | 0.88 [0.88,0.89] | 0.79 [0.79,0.79] | 0.96 [0.95,0.96] | 0.95 [0.95,0.96] | 0.45 [0.45,0.46] | 0.95 [0.95,0.95] | 0.85 [0.85,0.86] | 0.89 [0.89,0.90] | 0.90 [0.89,0.90] | 0.70 [0.70,0.70] |
| Fashion_subset | 0.87 [0.87,0.87] | 0.95 [0.94,0.95] | 0.91 [0.91,0.91] | 0.82 [0.82,0.82] | 0.95 [0.95,0.95] | 0.50 [0.50,0.51] | 0.95 [0.95,0.95] | 0.94 [0.94,0.94] | 0.89 [0.89,0.90] | 0.96 [0.96,0.96] |
| Fish_subset | 0.70 [0.70,0.70] | 0.84 [0.83,0.84] | 0.82 [0.82,0.82] | 0.93 [0.93,0.93] | 0.85 [0.85,0.86] | 0.95 [0.95,0.95] | 0.50 [0.49,0.51] | 0.82 [0.82,0.82] | 0.93 [0.93,0.94] | 0.90 [0.90,0.90] |
| PlantDisease_subset | 0.77 [0.76,0.77] | 0.92 [0.92,0.92] | 0.83 [0.83,0.84] | 1.00 [1.00,1.00] | 0.89 [0.89,0.90] | 0.94 [0.94,0.94] | 0.82 [0.82,0.82] | 0.16 [0.15,0.16] | 1.08 [1.07,1.08] | 0.96 [0.95,0.96] |
| GTSRB_subset | 1.07 [1.06,1.07] | 0.72 [0.72,0.73] | 0.95 [0.94,0.95] | 0.92 [0.91,0.92] | 0.90 [0.89,0.90] | 0.89 [0.89,0.90] | 0.93 [0.93,0.94] | 1.08 [1.07,1.08] | 0.22 [0.22,0.23] | 0.78 [0.78,0.79] |
| Buildings_subset | 1.04 [1.04,1.04] | 0.81 [0.81,0.82] | 0.94 [0.94,0.94] | 0.93 [0.93,0.93] | 0.70 [0.70,0.70] | 0.96 [0.96,0.96] | 0.90 [0.90,0.90] | 0.96 [0.95,0.96] | 0.78 [0.78,0.79] | 0.30 [0.30,0.31] |

## Files

- `domain_distance_heatmap.png` -- the 10x10 domain matrix above, as a heatmap.
- `class_distance_heatmap.png` -- all 100x100 class prototypes, full detail.
- `class_distance_matrix.npy`, `domain_distance_matrix.npy`, `domain_distance_bootstrap.npy` (shape `[B, n_domains, n_domains]`), `domain_names.json` -- raw arrays.
