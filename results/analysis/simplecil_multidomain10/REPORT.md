# SimpleCIL backbone comparison: ImageNet vs iNat500, 10-domain benchmark

Frozen-backbone cosine nearest-class-mean (SimpleCIL, no training, prototypes from all 400 train
images/class) run end to end over all 10 tasks of the multidomain10 benchmark, once per backbone:

- `vit_small_patch16_224.augreg_in1k` -- generic ImageNet-pretrained ViT-S/16.
- `hf-hub:YiannisChionas/vit_small_patch16_224.inat500` -- our ViT-S/16 trained from scratch on
  iNat-500 (500-class subset of iNaturalist).

Configs: `configs/vit_small_in1k/multidomain10/simplecil.json`,
`configs/vit_small_inat500/multidomain10/simplecil.json`. Raw logs/metrics under
`results/vit_small_patch16_224.augreg_in1k/multidomain10/simplecil/10/` and
`results/vit_small_inat500/multidomain10/simplecil/10/` (not tracked in git).

## Question

Is the iNat500 backbone a genuine "specialist" -- strong on animal/species-adjacent domains,
weaker elsewhere -- compared to how generalizable the ImageNet backbone is across all 10 domains?

## Final per-domain accuracy (TAw, after all 10 tasks seen)

| Task | Domain | ImageNet | iNat500 | Delta (ImageNet - iNat500) |
|---|---|---|---|---|
| 0 | HEST_subset | 58.4% | 57.1% | +1.3 |
| 1 | GalaxyZoo2_subset | 27.7% | 25.8% | +1.9 |
| 2 | Food101_subset | 83.6% | 68.4% | +15.2 |
| 3 | ChestXray14_subset | 16.9% | 17.4% | -0.5 |
| 4 | RESISC45_subset | 88.3% | 83.9% | +4.4 |
| 5 | Fashion_subset | 81.5% | 80.5% | +1.0 |
| 6 | **Fish_subset** | **82.5%** | **58.6%** | **+23.9** |
| 7 | PlantDisease_subset | 92.5% | 94.1% | -1.6 |
| 8 | GTSRB_subset | 69.3% | 62.4% | +6.9 |
| 9 | Buildings_subset | 55.4% | 40.9% | +14.5 |
| **Avg (TAw)** | | **65.61%** | **58.91%** | **+6.70** |
| **Avg (TAg)** | | **65.27%** | **57.54%** | **+7.73** |

(TAw/TAg nearly identical throughout -- SimpleCIL's own prediction already picks the right task
head almost every time, so task-aware and task-agnostic accuracy track each other closely; see
the forgetting matrices in the raw logs for the small task-order-dependent drift.)

## Finding

The ImageNet backbone wins on 8 of the 10 domains and has the higher overall average by 6.7-7.7
points. iNat500 only comes out ahead on PlantDisease (+1.6 pts) and is roughly level on
ChestXray14 (-0.5 pts, within noise for a 100-image test split).

This does not support the "specialist" framing: the one domain closest to iNat500's own training
distribution -- **Fish_subset**, the only other benchmark domain made of animal photographs -- is
where it loses the most ground (-23.9 pts, the single largest gap in the table). If iNat500's
500-way species pretraining produced features specialized for recognizing animals, Fish_subset is
exactly where that specialization should show up as an advantage, and it does not.

A more likely explanation is capacity and diversity, not specialism: ImageNet-21k/1k pretraining
(`augreg_in1k`) sees far more images, classes, and visual diversity than iNat-500's 500 classes
of a single broad category (animals), so its features generalize better across *all* of the
benchmark's domains, animal or not. The interclass-distance analysis
(`results/analysis/interclass_distance_comparison/REPORT.md`) is consistent with this: the two
backbones disagree on between-domain distances (Spearman 0.286 on 90 pairs) but agree on which
domains have tighter or looser in-domain class clusters (Spearman 0.830) -- i.e. the domains
themselves, not one backbone's narrow expertise, mostly drive how separable a task is.

## Caveats

- Single run per backbone (SimpleCIL has no stochastic training step, but data loading/transform
  order could still introduce minor nondeterminism not checked here).
- No class-level breakdown within Fish_subset -- the -23.9 pt gap could be concentrated in a
  subset of its 10 classes rather than spread evenly; not investigated in this report.
- iNat500 was trained for 300 epochs on 500 classes with standard ImageNet-style augmentation;
  the comparison is "our specific run" vs. "a standard public checkpoint," not a controlled
  ablation of pretraining data alone (model size, augmentation and schedule were not matched to
  an iNat500-sized ImageNet subset).

## Review notes (2026-12-17)

| # | Point | Suggested fix |
|---|---|---|
| 1 | **Fish is not the domain closest to iNat-500.** Per its dataset card, iNat-500 is 200 mammals + 100 insects + 100 plants + 100 fungi: no fish or other marine animals. Fish_subset (sharks, eels, crabs, octopus, squid, jellyfish; mostly underwater web photos) is out of iNat-500's distribution, so the -23.9 pt gap says nothing for or against specialization. The closest domain is PlantDisease (plants are in pretraining), the one domain where iNat500 wins (94.1 vs 92.5), but that win is small and near ceiling. "iNat-500's 500 classes of a single broad category (animals)" is also wrong. | Rewrite the Finding: specialization is *not tested* by this benchmark, rather than evidence against it. |
| 2 | **`augreg_in1k` is ImageNet-1k only, not ImageNet-21k/1k.** | Scale comparison: ~1.28M images / 1000 classes (IN-1k) vs ~200k train images / 500 classes (iNat-500): ~6x the images, 2x the classes. |
| 3 | **Noise overstated.** Each domain's test set has 1000 images (100/class x 10), not 100: at ~60% accuracy the standard error is ~1.5 pts. Gaps under ~3 pts (HEST, GalaxyZoo2, ChestXray14, Fashion, PlantDisease) are not separable; Fish, Food101, Buildings, GTSRB, RESISC45 are. | Both backbones are scored on the same images: McNemar test per domain. |
| 4 | **Wrong supporting measure cited.** The in-domain prototype-spread agreement (Spearman 0.830) is not a difficulty measure (see the interclass reports). | Cite the k-NN / linear-probe tables instead; they agree with SimpleCIL (e.g. Fish k-NN 0.845 ImageNet vs 0.608 iNat500). Re-run the interclass reports first (CV-chosen probe C, `b31478a`). |
| 5 | **Nondeterminism caveat unnecessary.** SimpleCIL with fixed features and test transforms is deterministic. | Drop it. |
| 6 | **No real specialization test.** | A domain in iNat-500's distribution but not its classes: held-out mammal / insect / plant / fungus species. |
