"""Compare two inter-class distance reports (see analyze_interclass_distance.py) produced
with different backbones, to see how much the backbone choice actually changes the
in-dataset / between-tasks conclusions, rather than trusting either one alone.

Usage:
    python src/compare_interclass_distance.py \
        --a results/analysis/interclass_distance --a-name ImageNet \
        --b results/analysis/interclass_distance_inat500 --b-name iNat500 \
        --out results/analysis/interclass_distance_comparison
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    dom_a = np.load(os.path.join(args.a, "domain_distance_matrix.npy"))
    dom_b = np.load(os.path.join(args.b, "domain_distance_matrix.npy"))
    with open(os.path.join(args.a, "domain_names.json")) as f:
        names = json.load(f)
    assert names == json.load(open(os.path.join(args.b, "domain_names.json")))
    n = len(names)

    in_domain_a = np.diag(dom_a)
    in_domain_b = np.diag(dom_b)

    off_a = dom_a[~np.eye(n, dtype=bool)]
    off_b = dom_b[~np.eye(n, dtype=bool)]

    pear_in, _ = pearsonr(in_domain_a, in_domain_b)
    spear_in, _ = spearmanr(in_domain_a, in_domain_b)
    pear_off, _ = pearsonr(off_a, off_b)
    spear_off, _ = spearmanr(off_a, off_b)

    lines = [
        "# Backbone comparison: inter-class distance report\n",
        f"Comparing `{args.a_name}` ({args.a}) vs `{args.b_name}` ({args.b}) -- same classes, "
        "same images, different frozen feature extractor.\n",
        "## Agreement between the two backbones\n",
        "| | In-domain spread (10 domains) | Between-domain distance (90 off-diagonal pairs) |",
        "|---|---|---|",
        f"| Pearson r | {pear_in:.3f} | {pear_off:.3f} |",
        f"| Spearman rho | {spear_in:.3f} | {spear_off:.3f} |",
        "",
    ]
    AGREE_THRESHOLD = 0.7  # Spearman rho at/above this: treat the two backbones as agreeing

    def verdict(rho, label):
        if rho >= AGREE_THRESHOLD:
            return (
                f"**{label}: the backbones agree** (Spearman {rho:.3f} >= {AGREE_THRESHOLD}) on "
                "*which* domains/pairs are more or less separable, even though the absolute "
                "numbers differ -- this finding is about the data, not one backbone's blind spots."
            )
        return (
            f"**{label}: the backbones do not agree** (Spearman {rho:.3f} < {AGREE_THRESHOLD}) on "
            "which domains/pairs rank where. Any conclusion drawn from this column (e.g. "
            "\"closest domain\", a task order) is backbone-dependent and should not be trusted."
        )

    lines += [
        verdict(spear_in, "In-domain spread"),
        "",
        verdict(spear_off, "Between-domain distance"),
        "",
        "## In-dataset spread, side by side\n",
        f"| Domain | {args.a_name} | {args.b_name} | Rank ({args.a_name}) | Rank ({args.b_name}) |",
        "|---|---|---|---|---|",
    ]
    order = sorted(range(n), key=lambda i: -in_domain_a[i])
    rank_a = {i: r + 1 for r, i in enumerate(sorted(range(n), key=lambda i: -in_domain_a[i]))}
    rank_b = {i: r + 1 for r, i in enumerate(sorted(range(n), key=lambda i: -in_domain_b[i]))}
    for i in order:
        lines.append(f"| {names[i]} | {in_domain_a[i]:.3f} | {in_domain_b[i]:.3f} | {rank_a[i]} | {rank_b[i]} |")

    lines += [
        "\n## Full domain x domain matrix, both backbones in one cell\n",
        f"Each cell: `{args.a_name} / {args.b_name}`. Diagonal = in-domain spread "
        "(same numbers as the table above).\n",
        "| | " + " | ".join(names) + " |",
        "|---|" + "---|" * n,
    ]
    for i, d in enumerate(names):
        row = " | ".join(f"{dom_a[i, j]:.2f} / {dom_b[i, j]:.2f}" for j in range(n))
        lines.append(f"| {d} | " + row + " |")

    report = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "REPORT.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
