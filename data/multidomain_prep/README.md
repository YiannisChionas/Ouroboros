# Multi-domain CIL benchmark — list files

Turns the ten domain subsets (`data/*_subset`, 10 classes × 400 train / 100 test, 224×224) into the list
files the framework reads, so that **task d = domain d** in a 10-task class-incremental sequence (100 classes,
`increment: 10`).

| Task | Domain folder | Global class ids |
|---|---|---|
| 0 | `HEST_subset` | 0–9 |
| 1 | `GalaxyZoo2_subset` | 10–19 |
| 2 | `Food101_subset` | 20–29 |
| 3 | `ChestXray14_subset` | 30–39 |
| 4 | `RESISC45_subset` | 40–49 |
| 5 | `Fashion_subset` | 50–59 |
| 6 | `Fish_subset` | 60–69 |
| 7 | `PlantDisease_subset` | 70–79 |
| 8 | `GTSRB_subset` | 80–89 |
| 9 | `Buildings_subset` | 90–99 |

Order = `--domains` (default above); classes inside a domain are sorted by folder name.

## 1. Put the ten subsets under one root

```
<root>/
  HEST_subset/{train,test}/<class>/*.png
  GalaxyZoo2_subset/{train,test}/<class>/*.jpg
  Food101_subset/...   ChestXray14_subset/...   RESISC45_subset/...
  Fashion_subset/...   Fish_subset/...   PlantDisease_subset/...
  GTSRB_subset/...   Buildings_subset/...
```

`data/` itself works as the root (the images are gitignored there). No spaces anywhere in the paths: the loader
splits each list line on whitespace.

## 2. Build the lists (from the repository root)

```
python data/multidomain_prep/build_lists.py --root data --check-images
```

Writes into `<root>`: `train.txt`, `test.txt` (`<relative/path> <global id>`), `classes.txt` (`<id> <domain>/<class>`),
`domains.json`. These are generated files (gitignored); rebuild them whenever a subset changes (e.g. after
re-splitting ChestXray14 by patient or HEST by WSI).

The build **fails and writes nothing** if a domain is missing, train/test class folders differ, a class does not
have exactly 400 / 100 images (`--train-per-class` / `--test-per-class`), a path contains whitespace, or — with
`--check-images` — an image does not open or is not 224×224. `--no-strict` writes anyway.
Another order, or a subset of domains: `--domains GalaxyZoo2_subset HEST_subset ...`.

## 3. Config keys for the CIL runs

```json
"dataset": "multidomain10",
"data_path": "<root, absolute>",
"increment": 10,
"classes_first_task": null,
"class_order": [0, 1, 2, ..., 99],
"resize": null,
"crop": 224,
"normalize": "in1k"
```

- `class_order` **must** be given: without it the loader shuffles the classes and the tasks no longer match the
  domains. The script prints the exact line at the end.
- `dataset` is only a name here (results paths, job names): any name that is not a built-in dataset uses the
  generic list-file branch of `get_dataset`.
- The images are already 224×224: `resize: null` + `crop: 224` gives RandomResizedCrop(224) for training and a
  no-op center crop for test (a `resize: 256` would upsample and cut the borders).
- Grayscale X-rays are converted to RGB by the loader (`Image.open(...).convert('RGB')`).
- The framework holds out 10% of each class's train images for validation (`validation: 0.1` default):
  360 train / 40 validation / 100 test per class.

## Check

`python -c "import sys; sys.path.insert(0,'src'); from datasets.base_dataset import get_data; d,c,_ = get_data('<root>', None, 10, 0.1, False, list(range(100))); print(c)"`
should print `[(0, 10), (1, 10), ..., (9, 10)]` (10 entries).
