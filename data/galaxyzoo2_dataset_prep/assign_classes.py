"""Assign each GZ2 galaxy to one of 10 mutually-exclusive morphology classes
from the gz2_hart16 debiased vote fractions. Mirrors the Galaxy10 DECals
taxonomy but is recomputed from the full catalog so class sizes aren't
bound to Galaxy10's (imbalanced) original counts.

Checked in priority order per galaxy; first match wins, so classes are
mutually exclusive by construction.
"""
import sys

import pandas as pd

THRESH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
MIN_VOTES = 20  # drop galaxies with too few classifications to trust debiased fractions

CLASS_NAMES = [
    "disturbed",
    "merging",
    "round_smooth",
    "in_between_smooth",
    "cigar_shaped_smooth",
    "barred_spiral",
    "unbarred_tight_spiral",
    "unbarred_loose_spiral",
    "edgeon_no_bulge",
    "edgeon_with_bulge",
]


def classify(df, thresh):
    smooth = df["t01_smooth_or_features_a01_smooth_debiased"]
    features = df["t01_smooth_or_features_a02_features_or_disk_debiased"]
    edgeon = df["t02_edgeon_a04_yes_debiased"]
    not_edgeon = df["t02_edgeon_a05_no_debiased"]
    bar = df["t03_bar_a06_bar_debiased"]
    no_bar = df["t03_bar_a07_no_bar_debiased"]
    spiral = df["t04_spiral_a08_spiral_debiased"]
    disturbed = df["t08_odd_feature_a21_disturbed_debiased"]
    irregular = df["t08_odd_feature_a22_irregular_debiased"]
    merger = df["t08_odd_feature_a24_merger_debiased"]
    round_ = df["t07_rounded_a16_completely_round_debiased"]
    in_between = df["t07_rounded_a17_in_between_debiased"]
    cigar = df["t07_rounded_a18_cigar_shaped_debiased"]
    bulge_round = df["t09_bulge_shape_a25_rounded_debiased"]
    bulge_boxy = df["t09_bulge_shape_a26_boxy_debiased"]
    no_bulge = df["t09_bulge_shape_a27_no_bulge_debiased"]
    tight = df["t10_arms_winding_a28_tight_debiased"]
    medium = df["t10_arms_winding_a29_medium_debiased"]
    loose = df["t10_arms_winding_a30_loose_debiased"]

    label = pd.Series([""] * len(df), index=df.index, dtype=object)
    unset = label == ""

    def take(mask, name):
        nonlocal unset
        m = mask & unset
        label[m] = name
        unset &= ~m

    take(merger >= thresh, "merging")
    take((disturbed >= thresh) | (irregular >= thresh), "disturbed")
    take((smooth >= thresh) & (round_ >= thresh), "round_smooth")
    take((smooth >= thresh) & (in_between >= thresh), "in_between_smooth")
    take((smooth >= thresh) & (cigar >= thresh), "cigar_shaped_smooth")
    take((edgeon >= thresh) & (no_bulge >= thresh), "edgeon_no_bulge")
    take((edgeon >= thresh) & ((bulge_round >= thresh) | (bulge_boxy >= thresh)), "edgeon_with_bulge")
    take(
        (features >= thresh) & (not_edgeon >= thresh) & (spiral >= thresh) & (bar >= thresh),
        "barred_spiral",
    )
    take(
        (features >= thresh) & (not_edgeon >= thresh) & (spiral >= thresh) & (no_bar >= thresh) & (tight >= thresh),
        "unbarred_tight_spiral",
    )
    take(
        (features >= thresh)
        & (not_edgeon >= thresh)
        & (spiral >= thresh)
        & (no_bar >= thresh)
        & ((medium + loose) >= thresh),
        "unbarred_loose_spiral",
    )
    return label


def main():
    df = pd.read_csv("gz2_hart16.csv", low_memory=False)
    df = df[df["total_classifications"] >= MIN_VOTES].copy()
    df["gz2_class_10"] = classify(df, THRESH)
    counts = df["gz2_class_10"].value_counts()
    print(f"threshold={THRESH} min_votes={MIN_VOTES} total_galaxies={len(df)}")
    for c in CLASS_NAMES:
        print(f"  {c}: {counts.get(c, 0)}")
    out = df[df["gz2_class_10"] != ""][["dr7objid", "ra", "dec", "gz2_class_10"]]
    out.to_csv("gz2_10class_assignments.csv", index=False)
    print(f"wrote gz2_10class_assignments.csv with {len(out)} rows")


if __name__ == "__main__":
    main()
