# Buildings_subset

An image-classification subset of building exteriors and room
interiors, matching [`HEST_subset`](../HEST_subset/README.md)'s schema:
10 classes, 500 images each (400 train / 100 test), 224x224px.

## Contents

```
Buildings_subset/
  train/<class>/<idx>.jpg   (400 per class, 224x224px)
  test/<class>/<idx>.jpg    (100 per class, 224x224px)
```

Classes: 8 building-exterior types -- `apartment`, `church`, `garage`,
`house`, `industrial`, `officebuilding`, `retail`, `roof` (2200 images
each in the source) -- plus the 2 largest room-interior types,
`living` (1273) and `bed` (1248).

## How it was built

Script: `data/buildings_dataset_prep/build_buildings_subset.py`.

Source: [`mikhailma/house-rooms-streets-image-dataset`](https://www.kaggle.com/datasets/mikhailma/house-rooms-streets-image-dataset)
on Kaggle -- flat files named `<class>_<idx>.jpg` under
`kaggle_room_street_data/{house_data,street_data}/`, individually
downloadable.

```
python3 build_buildings_subset.py --output-dir <this folder>
```

1. Neither folder has an official train/test split matching our sizes,
   and each image is an independent photo (no track/patient-style
   leakage risk like GTSRB or ChestXray14), so for each class: list all
   its files, shuffle (seed=0), take the first 500, split the first 400
   as train and the remaining 100 as test -- same scheme as the other
   `*_subset` datasets.
2. The full file listing is paginated once (not once per class) and
   bucketed locally by `(folder, class)`.
3. Each selected image is downloaded individually via the Kaggle API (6
   parallel workers, with a retry pass at lower concurrency for
   ordinary `429` rate-limit responses), resized to 224x224 with PIL
   `BICUBIC` (same method `src/resize_dataset.py` uses for iNat-500),
   and saved as JPEG quality 90.

## Note

This domain mixes two photographic contexts from the same source --
building exteriors (`street_data`) and room interiors (`house_data`) --
rather than 10 classes of one type. The source only has 5 room-interior
types with 500+ images (`living`, `bed`, `din`, `kitchen`, `bath`); the
2 largest were picked to minimize how much the domain leans on
interiors vs. exteriors.
