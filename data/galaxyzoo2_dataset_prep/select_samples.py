"""Pick 500 galaxies per class (400 train / 100 test) from the joined
catalog+filename-mapping table, mirroring HEST_subset's per-class pooling
(shuffle with a fixed seed, no identity leakage concern here since each
GZ2 image is an independent sky object, unlike HEST's per-WSI patches)."""
import pandas as pd

N_TRAIN = 400
N_TEST = 100
SEED = 0

df = pd.read_csv("gz2_10class_with_images.csv")

rows = []
for cls, group in df.groupby("gz2_class_10"):
    picked = group.sample(n=N_TRAIN + N_TEST, random_state=SEED).reset_index(drop=True)
    picked["split"] = ["train"] * N_TRAIN + ["test"] * N_TEST
    rows.append(picked)

out = pd.concat(rows, ignore_index=True)
out.to_csv("gz2_selected.csv", index=False)
print(out.groupby(["gz2_class_10", "split"]).size())
print(f"wrote gz2_selected.csv with {len(out)} rows")
