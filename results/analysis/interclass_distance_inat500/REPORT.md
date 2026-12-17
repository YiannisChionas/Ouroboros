# Inter-class distance report

Backbone: `hf-hub:YiannisChionas/vit_small_patch16_224.inat500` (frozen, pretrained from scratch on iNat-500, not domain-specific; header corrected by hand, see point 3). Distance: cosine distance between L2-normalized class-prototype (mean test-image feature) pairs, in [0, 2] -- 0 = identical direction, 1 = orthogonal, 2 = opposite.

## In-dataset: class spread within each domain

How separable a domain's own 10 classes are from each other (mean pairwise distance, higher = classes look more different to the backbone, so the domain is probably easier to tell its classes apart within once learned).

| Domain | Mean in-domain distance |
|---|---|
| RESISC45_subset | 0.662 |
| Fashion_subset | 0.507 |
| Fish_subset | 0.487 |
| HEST_subset | 0.457 |
| Food101_subset | 0.422 |
| PlantDisease_subset | 0.397 |
| GTSRB_subset | 0.278 |
| Buildings_subset | 0.276 |
| GalaxyZoo2_subset | 0.019 |
| ChestXray14_subset | 0.014 |

## Between tasks: how different each domain is from the others

Mean distance from a domain's classes to every other domain's classes. Closer domains (lower distance) are more likely to interfere with each other during continual learning (more forgetting risk when task order puts them close together).

| Domain | Mean distance to other domains | Closest domain | Farthest domain |
|---|---|---|---|
| HEST_subset | 0.918 | Fish_subset | Buildings_subset |
| GalaxyZoo2_subset | 0.890 | GTSRB_subset | RESISC45_subset |
| Food101_subset | 0.887 | Fish_subset | PlantDisease_subset |
| ChestXray14_subset | 0.880 | Fashion_subset | PlantDisease_subset |
| RESISC45_subset | 0.907 | Buildings_subset | PlantDisease_subset |
| Fashion_subset | 0.863 | ChestXray14_subset | PlantDisease_subset |
| Fish_subset | 0.866 | Food101_subset | PlantDisease_subset |
| PlantDisease_subset | 0.969 | GalaxyZoo2_subset | ChestXray14_subset |
| GTSRB_subset | 0.865 | GalaxyZoo2_subset | PlantDisease_subset |
| Buildings_subset | 0.905 | RESISC45_subset | HEST_subset |

## Full domain x domain matrix

Rows/cols in task order; diagonal = in-domain spread (same numbers as above).

| | HEST_subset | GalaxyZoo2_subset | Food101_subset | ChestXray14_subset | RESISC45_subset | Fashion_subset | Fish_subset | PlantDisease_subset | GTSRB_subset | Buildings_subset |
|---|---|---|---|---|---|---|---|---|---|---|
| HEST_subset | 0.46 | 0.84 | 0.93 | 0.96 | 0.91 | 0.91 | 0.81 | 0.95 | 0.91 | 1.02 |
| GalaxyZoo2_subset | 0.84 | 0.02 | 0.95 | 0.92 | 0.96 | 0.90 | 0.90 | 0.88 | 0.76 | 0.90 |
| Food101_subset | 0.93 | 0.95 | 0.42 | 0.85 | 0.94 | 0.80 | 0.78 | 0.97 | 0.85 | 0.92 |
| ChestXray14_subset | 0.96 | 0.92 | 0.85 | 0.01 | 0.91 | 0.71 | 0.86 | 1.03 | 0.83 | 0.84 |
| RESISC45_subset | 0.91 | 0.96 | 0.94 | 0.91 | 0.66 | 0.91 | 0.85 | 0.98 | 0.91 | 0.80 |
| Fashion_subset | 0.91 | 0.90 | 0.80 | 0.71 | 0.91 | 0.51 | 0.80 | 0.96 | 0.85 | 0.93 |
| Fish_subset | 0.81 | 0.90 | 0.78 | 0.86 | 0.85 | 0.80 | 0.49 | 1.00 | 0.86 | 0.92 |
| PlantDisease_subset | 0.95 | 0.88 | 0.97 | 1.03 | 0.98 | 0.96 | 1.00 | 0.40 | 0.97 | 0.97 |
| GTSRB_subset | 0.91 | 0.76 | 0.85 | 0.83 | 0.91 | 0.85 | 0.86 | 0.97 | 0.28 | 0.84 |
| Buildings_subset | 1.02 | 0.90 | 0.92 | 0.84 | 0.80 | 0.93 | 0.92 | 0.97 | 0.84 | 0.28 |

## Files

- `domain_distance_heatmap.png` -- the 10x10 domain matrix above, as a heatmap.
- `class_distance_heatmap.png` -- all 100x100 class prototypes, full detail.
- `class_distance_matrix.npy`, `domain_distance_matrix.npy`, `domain_names.json` -- raw arrays.

## Review notes (2026-12-17, round 2) -- every point, status, suggested fix

| # | Point | Status | Suggested fix |
|---|---|---|---|
| 1 | **Normalization.** The script hardcoded ImageNet mean/std; `augreg_in1k` expects (0.5, 0.5, 0.5), so the ImageNet backbone saw off-distribution inputs. | Fixed in `f0e27be` | Done: mean/std from `timm.data.resolve_data_config(model=...)`; reports re-run. |
| 2 | **Hub `config.json` of `vit_small_patch16_224.inat500`** carried the default `augreg_in21k_ft_in1k` cfg (mean/std 0.5, wrong tag, 1000 classes) while training used ImageNet mean/std. | Fixed in `f0e27be` | Done: corrected `config.json` pushed; `resolve_data_config` verified. |
| 3 | **Backbone label is hardcoded.** `src/analyze_interclass_distance.py` (docstring and line 175) writes "ImageNet-pretrained" for any `--model`, so every re-run mislabels the iNat-500 backbone (the hand fix of `7e87331` was overwritten by the `f0e27be` re-run). | Open (header corrected by hand again below; will regress on re-run) | Add `--backbone-desc` (free text written into the header), or derive it from the model: `.augreg_in1k` / `.in1k` -> "ImageNet-1k pretrained", `.inat500` -> "pretrained from scratch on iNat-500". |
| 4 | **Between-domain values sit in a narrow 0.7-1.0 band** in both backbones, so the "closest / farthest domain" columns rank small differences. | Open | Report a bootstrap interval over images per class (resample, recompute prototypes) and mark a "closest domain" only when its interval does not overlap the next one. |
| 5 | **In-domain distance is not a difficulty measure.** Prototypes are means of L2-normalized features; all classes of a domain share a large common direction, so in-domain distances shrink towards 0 regardless of separability (GalaxyZoo2 ~0.02, ChestXray14 ~0.01 = "one cluster to this backbone", not "inseparable"), and the scale is not comparable across domains. | Open | (a) Per-domain k-NN (k=20, cosine) and linear-probe accuracy on frozen features, train -> test, 10-way within the domain: measures task difficulty directly. (b) At minimum, subtract the domain mean feature before computing in-domain prototype distances. |
| 6 | **Prototypes use `test.txt`.** Fine for a descriptive report, but any design choice (task order, domain swap) taken from these numbers would be tuned on the test set. | Open | Add `--split {train,test}` (default `train`) and re-run; keep test only for the final description. |

This backbone was trained with ImageNet mean/std, which the old hardcoded script also used, so its numbers did not change with the normalization fix.
