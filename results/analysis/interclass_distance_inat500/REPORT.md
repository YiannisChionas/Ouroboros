# Inter-class distance report

Backbone: `hf-hub:YiannisChionas/vit_small_patch16_224.inat500` (frozen, ImageNet-pretrained, not domain-specific). Distance: cosine distance between L2-normalized class-prototype (mean test-image feature) pairs, in [0, 2] -- 0 = identical direction, 1 = orthogonal, 2 = opposite.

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

## Review notes (2026-12-17)

- **Not affected by the normalization bug, but the root cause is also fixed now.** This
  backbone's numbers were already correct by coincidence -- `pretrain_vit_small.py` trained
  with ImageNet mean/std, which is what the old hardcoded version of
  `src/analyze_interclass_distance.py` happened to use. But the Hub model's own `config.json`
  had the *wrong* `pretrained_cfg` (mean=std=0.5, a misleading `augreg_in21k_ft_in1k` tag) left
  over from a default `timm.create_model` instantiation -- anyone loading it via
  `timm.data.resolve_data_config` would have normalized incorrectly. Fixed and pushed; verified
  `resolve_data_config` now returns the correct ImageNet mean/std. `analyze_interclass_distance.py`
  itself now also resolves mean/std per-model instead of hardcoding, so it no longer depends on
  this coincidence either way.
- **In-domain distance is not a difficulty measure (still open).** Prototypes are means of
  L2-normalized features, and all classes of a domain share a large common direction, so
  in-domain distances shrink towards 0 regardless of real separability. GalaxyZoo2 (~0.02) and
  ChestXray14 (~0.01) mean "the backbone sees the whole domain as one cluster", not "the classes
  cannot be separated"; the scale is also not comparable across domains. A per-domain k-NN /
  linear-probe accuracy on the frozen features (train -> test) would measure task difficulty
  directly; not done here.
- **Test split (still open).** Prototypes are computed on `test.txt`. Fine for a descriptive
  report; if these numbers are used to choose a task order, recompute on `train.txt`.
