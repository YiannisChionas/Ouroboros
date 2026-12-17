# Inter-class distance report

Backbone: `vit_small_patch16_224.augreg_in1k` (frozen, ImageNet-pretrained, not domain-specific). Distance: cosine distance between L2-normalized class-prototype (mean test-image feature) pairs, in [0, 2] -- 0 = identical direction, 1 = orthogonal, 2 = opposite.

## In-dataset: class spread within each domain

How separable a domain's own 10 classes are from each other (mean pairwise distance, higher = classes look more different to the backbone, so the domain is probably easier to tell its classes apart within once learned).

| Domain | Mean in-domain distance |
|---|---|
| Fish_subset | 0.444 |
| RESISC45_subset | 0.443 |
| Fashion_subset | 0.438 |
| Food101_subset | 0.300 |
| Buildings_subset | 0.293 |
| GTSRB_subset | 0.248 |
| HEST_subset | 0.238 |
| PlantDisease_subset | 0.174 |
| GalaxyZoo2_subset | 0.014 |
| ChestXray14_subset | 0.013 |

## Between tasks: how different each domain is from the others

Mean distance from a domain's classes to every other domain's classes. Closer domains (lower distance) are more likely to interfere with each other during continual learning (more forgetting risk when task order puts them close together).

| Domain | Mean distance to other domains | Closest domain | Farthest domain |
|---|---|---|---|
| HEST_subset | 0.805 | PlantDisease_subset | Buildings_subset |
| GalaxyZoo2_subset | 0.794 | GTSRB_subset | PlantDisease_subset |
| Food101_subset | 0.822 | Fish_subset | Buildings_subset |
| ChestXray14_subset | 0.827 | GalaxyZoo2_subset | PlantDisease_subset |
| RESISC45_subset | 0.809 | Buildings_subset | ChestXray14_subset |
| Fashion_subset | 0.840 | ChestXray14_subset | PlantDisease_subset |
| Fish_subset | 0.799 | HEST_subset | Fashion_subset |
| PlantDisease_subset | 0.873 | HEST_subset | GTSRB_subset |
| GTSRB_subset | 0.847 | GalaxyZoo2_subset | PlantDisease_subset |
| Buildings_subset | 0.863 | RESISC45_subset | HEST_subset |

## Full domain x domain matrix

Rows/cols in task order; diagonal = in-domain spread (same numbers as above).

| | HEST_subset | GalaxyZoo2_subset | Food101_subset | ChestXray14_subset | RESISC45_subset | Fashion_subset | Fish_subset | PlantDisease_subset | GTSRB_subset | Buildings_subset |
|---|---|---|---|---|---|---|---|---|---|---|
| HEST_subset | 0.24 | 0.74 | 0.79 | 0.76 | 0.79 | 0.80 | 0.70 | 0.70 | 0.95 | 1.02 |
| GalaxyZoo2_subset | 0.74 | 0.01 | 0.85 | 0.73 | 0.75 | 0.85 | 0.83 | 0.92 | 0.71 | 0.77 |
| Food101_subset | 0.79 | 0.85 | 0.30 | 0.82 | 0.88 | 0.82 | 0.72 | 0.78 | 0.85 | 0.89 |
| ChestXray14_subset | 0.76 | 0.73 | 0.82 | 0.01 | 0.88 | 0.76 | 0.84 | 0.92 | 0.84 | 0.90 |
| RESISC45_subset | 0.79 | 0.75 | 0.88 | 0.88 | 0.44 | 0.86 | 0.74 | 0.84 | 0.83 | 0.71 |
| Fashion_subset | 0.80 | 0.85 | 0.82 | 0.76 | 0.86 | 0.44 | 0.87 | 0.92 | 0.80 | 0.89 |
| Fish_subset | 0.70 | 0.83 | 0.72 | 0.84 | 0.74 | 0.87 | 0.44 | 0.79 | 0.86 | 0.84 |
| PlantDisease_subset | 0.70 | 0.92 | 0.78 | 0.92 | 0.84 | 0.92 | 0.79 | 0.17 | 1.03 | 0.97 |
| GTSRB_subset | 0.95 | 0.71 | 0.85 | 0.84 | 0.83 | 0.80 | 0.86 | 1.03 | 0.25 | 0.77 |
| Buildings_subset | 1.02 | 0.77 | 0.89 | 0.90 | 0.71 | 0.89 | 0.84 | 0.97 | 0.77 | 0.29 |

## Files

- `domain_distance_heatmap.png` -- the 10x10 domain matrix above, as a heatmap.
- `class_distance_heatmap.png` -- all 100x100 class prototypes, full detail.
- `class_distance_matrix.npy`, `domain_distance_matrix.npy`, `domain_names.json` -- raw arrays.

## Review notes (2026-12-17) -- caveats, not yet fixed

- **Wrong input normalization (bug).** `src/analyze_interclass_distance.py` hardcodes the ImageNet mean/std.
  `vit_small_patch16_224.augreg_in1k` expects mean = std = (0.5, 0.5, 0.5) (its timm `pretrained_cfg`), so every
  number in this report comes from off-distribution inputs. Re-run with mean/std taken from `model.pretrained_cfg`.
- **In-domain distance is not a difficulty measure.** Prototypes are means of L2-normalized features, and all classes
  of a domain share a large common direction, so in-domain distances shrink towards 0. GalaxyZoo2 (~0.01) and
  ChestXray14 (~0.01) mean "the backbone sees the whole domain as one cluster", not "the classes cannot be
  separated"; the scale is also not comparable across domains. A per-domain k-NN / linear-probe accuracy on the
  frozen features (train -> test) measures task difficulty directly; at minimum, subtract the domain mean before
  computing in-domain distances.
- **Test split.** Prototypes are computed on `test.txt`. Fine for a descriptive report; if these numbers are used to
  choose the task order, recompute them on `train.txt`.
