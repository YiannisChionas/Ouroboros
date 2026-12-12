# data/

Image-classification subsets used for continual-learning experiments.
Every subset below shares the same schema: 10 classes, 500 images each
(400 train / 100 test), 224x224px, laid out as
`<dataset>/{train,test}/<class>/*`. Each dataset's own README documents
its class list, source, and exact build steps; the `*_dataset_prep/`
folders hold the scripts that built them (not the downloaded images
themselves -- those are reproducible from source and gitignored).

| Dataset | Domain | Classes | Train / class | Test / class |
| --- | --- | --- | --- | --- |
| [`HEST_subset`](HEST_subset/README.md) | Histopathology (cancer types) | 10 | 400 | 100 |
| [`GalaxyZoo2_subset`](GalaxyZoo2_subset/README.md) | Galaxy morphology | 10 | 400 | 100 |
| [`RESISC45_subset`](RESISC45_subset/README.md) | Satellite/aerial scenes | 10 | 400 | 100 |
| [`Food101_subset`](Food101_subset/README.md) | Food dishes | 10 | 400 | 100 |
| [`ChestXray14_subset`](ChestXray14_subset/README.md) | Chest X-ray diagnoses | 10 | 400 | 100 |
| [`Fashion_subset`](Fashion_subset/README.md) | Clothing (color+garment) | 10 | 400 | 100 |
| [`Fish_subset`](Fish_subset/README.md) | Fish & seafood | 10 | 400 | 100 |
| [`PlantDisease_subset`](PlantDisease_subset/README.md) | Plant disease photos | 10 | 400 | 100 |
| [`GTSRB_subset`](GTSRB_subset/README.md) | Traffic signs | 10 | 400 | 100 |
| [`Buildings_subset`](Buildings_subset/README.md) | Buildings & rooms | 10 | 400 | 100 |

5000 images per dataset, 50,000 images total across all ten -- the
planned 10-domain/10-task benchmark is complete.

## Build scripts

| Script | Builds |
| --- | --- |
| `galaxyzoo2_dataset_prep/assign_classes.py`, `select_samples.py`, `build_galaxyzoo2_subset.py` | `GalaxyZoo2_subset` |
| `resisc45_dataset_prep/build_resisc45_subset.py` | `RESISC45_subset` |
| `food101_dataset_prep/build_food101_subset.py` | `Food101_subset` |
| `xray_dataset_prep/build_xray_subset.py` | `ChestXray14_subset` |
| `fashion_dataset_prep/build_fashion_subset.py` | `Fashion_subset` |
| `fish_dataset_prep/build_fish_subset.py` | `Fish_subset` |
| `plantdisease_dataset_prep/build_plantdisease_subset.py` | `PlantDisease_subset` |
| `gtsrb_dataset_prep/build_gtsrb_subset.py` | `GTSRB_subset` |
| `buildings_dataset_prep/build_buildings_subset.py` | `Buildings_subset` |
| `multidomain_prep/build_lists.py` | `train.txt` / `test.txt` / `classes.txt` / `domains.json` over a chosen set of subsets (task = domain) — see [`multidomain_prep/README.md`](multidomain_prep/README.md). Its default `--domains` currently covers only the original five; pass `--domains` explicitly (10 names, in task order) to build the full 10-task benchmark. |

`HEST_subset` was built outside this repo (see its own README for the
script and steps, in the MM-SDG repo).
