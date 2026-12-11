# GalaxyZoo2_subset

An image-classification subset built from the full Galaxy Zoo 2 (GZ2)
catalog, matching [`HEST_subset`](../HEST_subset/README.md)'s schema:
10 classes, 500 images each (400 train / 100 test), 224x224px.

## Contents

```
GalaxyZoo2_subset/
  train/<class>/<dr7objid>.jpg   (400 per class, 224x224px)
  test/<class>/<dr7objid>.jpg    (100 per class, 224x224px)
```

Classes: `disturbed`, `merging`, `round_smooth`, `in_between_smooth`,
`cigar_shaped_smooth`, `barred_spiral`, `unbarred_tight_spiral`,
`unbarred_loose_spiral`, `edgeon_no_bulge`, `edgeon_with_bulge`.

These mirror the Galaxy10 DECals taxonomy (astroNN), but labels here are
recomputed directly from GZ2's debiased vote fractions rather than taken
from Galaxy10's own (imbalanced) label assignment -- Galaxy10's smallest
class has too few images to reach 500, so it couldn't supply every class
at this subset's size.

## How it was built

Scripts: `data/galaxyzoo2_dataset_prep/*.py` in this repo. An earlier
version of this dataset pulled 424x424 JPGs directly from the Kaggle
`images_gz2` mirror (the original GZ2/SDSS cutouts); it was superseded
by this 224x224 version to match HEST_subset's pixel dimensions, and
deleted.

Run from a scratch working directory (not kept in the repo -- the
intermediate catalog/filename-mapping total a few hundred MB):

```
curl -sL -o gz2_hart16.csv.gz https://gz2hart.s3.amazonaws.com/gz2_hart16.csv.gz
gunzip -k gz2_hart16.csv.gz

python3 -c "import kaggle; kaggle.api.authenticate(); kaggle.api.dataset_download_file('jaimetrickz/galaxy-zoo-2-images', 'gz2_filename_mapping.csv', path='.')"
unzip gz2_filename_mapping.csv.zip

python3 assign_classes.py 0.8
python3 -c "
import pandas as pd
a = pd.read_csv('gz2_10class_assignments.csv')
m = pd.read_csv('gz2_filename_mapping.csv')
m = m[m['sample'] == 'original'][['objid', 'asset_id']].rename(columns={'objid': 'dr7objid'})
a.merge(m, on='dr7objid', how='inner').to_csv('gz2_10class_with_images.csv', index=False)
"
python3 select_samples.py

python3 build_galaxyzoo2_subset.py --output-dir <this folder> --workers 4
```

Requires a Kaggle account with an API token at `~/.kaggle/kaggle.json`
(`pip install kaggle`) for the filename mapping, and `requests`/`pandas`
for the fetch.

1. Download the `gz2_hart16` debiased morphology catalog (Hart et al.
   2016; 239,696 galaxies) and the Kaggle `images_gz2` filename mapping
   (`dr7objid` -> `asset_id`, `sample == "original"` only; only used to
   confirm each galaxy has an image somewhere -- the images themselves
   now come from Legacy Survey, see step 4).
2. **Classify each galaxy into one of the 10 classes** from its debiased
   vote fractions, checked in a fixed priority order so assignment is
   mutually exclusive (merger/disturbed odd-features first, then
   smooth-vs-features+disk, then edge-on vs face-on, etc.), at a vote
   threshold of 0.8 and requiring >=20 classifications per galaxy. Every
   class clears 1000+ galaxies at this threshold (smallest:
   `cigar_shaped_smooth` at 1135), so no threshold relaxation was needed.
3. Sample 500 per class (seed=0, no train/test identity-leakage concern
   here since each GZ2 image is an independent sky object, unlike
   HEST's per-WSI patches) and split the first 400 as train, the
   remaining 100 as test.
4. Fetch each selected galaxy's image from the Legacy Survey (DECaLS)
   cutout service (`legacysurvey.org/viewer/jpeg-cutout`, `layer=ls-dr9`,
   `pixscale=0.4` arcsec/px, `size=224` -> ~89.6 arcsec field of view) by
   RA/Dec, natively at 224x224 -- not a resize. The legacy SDSS DR7
   cutout servers (`skyservice.pha.jhu.edu`, `skyserver.sdss.org`) that
   produced the original GZ2 424px images are unreachable (timed out on
   every host/retry tried, while general internet access was fine, so
   this looks like those specific legacy services being offline).
   Legacy Survey rate-limits hard above a few parallel workers (HTTP
   429); 4 workers with exponential backoff cleared all 5000 after two
   retry passes.

## Note

This is a from-scratch taxonomy applied to the full GZ2 catalog, not the
pre-built Galaxy10 DECals dataset -- see "How it was built" above for
why. Images come from Legacy Survey (DECaLS), a different imaging survey
than GZ2's original SDSS cutouts, so framing/field-of-view and pixel
scale reflect that source rather than being a resize of the SDSS images.
