# Inter-class distance report

Backbone: `vit_small_patch16_224.augreg_in1k` (frozen, ImageNet-pretrained, not domain-specific). Distance: cosine distance between L2-normalized class-prototype (mean test-image feature) pairs, in [0, 2] -- 0 = identical direction, 1 = orthogonal, 2 = opposite.

## In-dataset: class spread within each domain

How separable a domain's own 10 classes are from each other (mean pairwise distance, higher = classes look more different to the backbone, so the domain is probably easier to tell its classes apart within once learned).

| Domain | Mean in-domain distance |
|---|---|
| Fish_subset | 0.506 |
| Fashion_subset | 0.504 |
| RESISC45_subset | 0.456 |
| Food101_subset | 0.382 |
| Buildings_subset | 0.308 |
| HEST_subset | 0.266 |
| GTSRB_subset | 0.252 |
| PlantDisease_subset | 0.161 |
| GalaxyZoo2_subset | 0.023 |
| ChestXray14_subset | 0.014 |

## Between tasks: how different each domain is from the others

Mean distance from a domain's classes to every other domain's classes. Closer domains (lower distance) are more likely to interfere with each other during continual learning (more forgetting risk when task order puts them close together).

| Domain | Mean distance to other domains | Closest domain | Farthest domain |
|---|---|---|---|
| HEST_subset | 0.864 | Fish_subset | GTSRB_subset |
| GalaxyZoo2_subset | 0.841 | GTSRB_subset | Fashion_subset |
| Food101_subset | 0.899 | Fish_subset | RESISC45_subset |
| ChestXray14_subset | 0.894 | HEST_subset | PlantDisease_subset |
| RESISC45_subset | 0.878 | Buildings_subset | Food101_subset |
| Fashion_subset | 0.916 | ChestXray14_subset | Buildings_subset |
| Fish_subset | 0.865 | HEST_subset | Fashion_subset |
| PlantDisease_subset | 0.911 | HEST_subset | GTSRB_subset |
| GTSRB_subset | 0.920 | GalaxyZoo2_subset | PlantDisease_subset |
| Buildings_subset | 0.892 | RESISC45_subset | HEST_subset |

## Full domain x domain matrix

Rows/cols in task order; diagonal = in-domain spread (same numbers as above).

| | HEST_subset | GalaxyZoo2_subset | Food101_subset | ChestXray14_subset | RESISC45_subset | Fashion_subset | Fish_subset | PlantDisease_subset | GTSRB_subset | Buildings_subset |
|---|---|---|---|---|---|---|---|---|---|---|
| HEST_subset | 0.27 | 0.78 | 0.85 | 0.77 | 0.89 | 0.87 | 0.73 | 0.78 | 1.07 | 1.04 |
| GalaxyZoo2_subset | 0.78 | 0.02 | 0.91 | 0.83 | 0.79 | 0.95 | 0.84 | 0.92 | 0.74 | 0.82 |
| Food101_subset | 0.85 | 0.91 | 0.38 | 0.92 | 0.96 | 0.91 | 0.83 | 0.83 | 0.94 | 0.94 |
| ChestXray14_subset | 0.77 | 0.83 | 0.92 | 0.01 | 0.95 | 0.82 | 0.93 | 0.99 | 0.92 | 0.93 |
| RESISC45_subset | 0.89 | 0.79 | 0.96 | 0.95 | 0.46 | 0.95 | 0.85 | 0.90 | 0.91 | 0.70 |
| Fashion_subset | 0.87 | 0.95 | 0.91 | 0.82 | 0.95 | 0.50 | 0.95 | 0.94 | 0.90 | 0.96 |
| Fish_subset | 0.73 | 0.84 | 0.83 | 0.93 | 0.85 | 0.95 | 0.51 | 0.83 | 0.94 | 0.90 |
| PlantDisease_subset | 0.78 | 0.92 | 0.83 | 0.99 | 0.90 | 0.94 | 0.83 | 0.16 | 1.07 | 0.96 |
| GTSRB_subset | 1.07 | 0.74 | 0.94 | 0.92 | 0.91 | 0.90 | 0.94 | 1.07 | 0.25 | 0.79 |
| Buildings_subset | 1.04 | 0.82 | 0.94 | 0.93 | 0.70 | 0.96 | 0.90 | 0.96 | 0.79 | 0.31 |

## Files

- `domain_distance_heatmap.png` -- the 10x10 domain matrix above, as a heatmap.
- `class_distance_heatmap.png` -- all 100x100 class prototypes, full detail.
- `class_distance_matrix.npy`, `domain_distance_matrix.npy`, `domain_names.json` -- raw arrays.

## Review notes (2026-12-17, round 2) -- every point, status, suggested fix

| # | Point | Status | Suggested fix |
|---|---|---|---|
| 1 | **Normalization.** The script hardcoded ImageNet mean/std; `augreg_in1k` expects (0.5, 0.5, 0.5), so the ImageNet backbone saw off-distribution inputs. | Fixed in `f0e27be` | Done: mean/std from `timm.data.resolve_data_config(model=...)`; reports re-run. |
| 2 | **Backbone label is hardcoded.** `src/analyze_interclass_distance.py` (docstring and line 175) writes "ImageNet-pretrained" for any `--model`, so every re-run mislabels the iNat-500 backbone (the hand fix of `7e87331` was overwritten by the `f0e27be` re-run). | Open (header corrected by hand again below; will regress on re-run) | Add `--backbone-desc` (free text written into the header), or derive it from the model: `.augreg_in1k` / `.in1k` -> "ImageNet-1k pretrained", `.inat500` -> "pretrained from scratch on iNat-500". |
| 3 | **Comparison text overstates agreement.** `src/compare_interclass_distance.py` (line 56) always writes that high correlation shows "the finding is about the data". That holds for the in-domain ranking (Pearson 0.869 / Spearman 0.842), not for between-domain distance (0.371 / 0.291). | Open | Make the sentence conditional per column (e.g. "agree" if Spearman >= 0.7, "do not agree" otherwise) and state that "closest domain" and any task order derived from between-domain distance are backbone-dependent. |
| 4 | **Between-domain values sit in a narrow 0.7-1.0 band** in both backbones, so the "closest / farthest domain" columns rank small differences. | Open | Report a bootstrap interval over images per class (resample, recompute prototypes) and mark a "closest domain" only when its interval does not overlap the next one. |
| 5 | **In-domain distance is not a difficulty measure.** Prototypes are means of L2-normalized features; all classes of a domain share a large common direction, so in-domain distances shrink towards 0 regardless of separability (GalaxyZoo2 ~0.02, ChestXray14 ~0.01 = "one cluster to this backbone", not "inseparable"), and the scale is not comparable across domains. | Open | (a) Per-domain k-NN (k=20, cosine) and linear-probe accuracy on frozen features, train -> test, 10-way within the domain: measures task difficulty directly. (b) At minimum, subtract the domain mean feature before computing in-domain prototype distances. |
| 6 | **Prototypes use `test.txt`.** Fine for a descriptive report, but any design choice (task order, domain swap) taken from these numbers would be tuned on the test set. | Open | Add `--split {train,test}` (default `train`) and re-run; keep test only for the final description. |
