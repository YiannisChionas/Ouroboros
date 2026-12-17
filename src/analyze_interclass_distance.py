"""Inter-class distance report for the 10-domain multi-domain CIL benchmark: how separable
classes are within each domain ("in-dataset"), and how different the domains are from each
other ("between tasks") -- useful as a rough predictor of forgetting severity (nearby tasks
interfere more) and within-task difficulty (nearby classes confuse more).

Features: frozen general-purpose ImageNet-pretrained backbone (not a domain-specific one --
the point is a neutral embedding space usable across X-rays, traffic signs, galaxies, etc.),
default timm `vit_small_patch16_224.augreg_in1k`, CLS token, L2-normalized. Per-class
prototype = mean of its (test-split) images' normalized features, re-normalized. Distance
between two classes = cosine distance (1 - cosine similarity) between their prototypes, in
[0, 2].

Reads data/test.txt, data/classes.txt, data/domains.json (written by
data/multidomain_prep/build_lists.py).

Usage:
    python src/analyze_interclass_distance.py --root data --out results/analysis/interclass_distance
    python src/analyze_interclass_distance.py --root data --out <dir> --model vit_small_patch16_224.augreg_in1k
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


class ListDataset(Dataset):
    def __init__(self, root, list_file, transform):
        self.samples = []
        with open(os.path.join(root, list_file)) as f:
            for line in f:
                path, label = line.split()
                self.samples.append((os.path.join(root, path), int(label)))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), y


def extract_prototypes(root, device, model_name, batch_size, workers):
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()

    # Each model's own pretrained_cfg, not a hardcoded ImageNet assumption -- augreg_in1k's is
    # mean=std=(0.5, 0.5, 0.5), not ImageNet stats, and a wrong constant here would silently
    # feed every model off-distribution inputs.
    data_cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = data_cfg["mean"], data_cfg["std"]
    print(f"  normalization for {model_name}: mean={mean} std={std}")
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    ds = ListDataset(root, "test.txt", transform)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=workers, pin_memory=device.type == "cuda")

    sums, counts = defaultdict(lambda: 0), defaultdict(int)
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feats = model(images)
            feats = F.normalize(feats.float(), dim=1)
            for f_vec, y in zip(feats.cpu(), labels.tolist()):
                sums[y] = sums[y] + f_vec if y in sums else f_vec.clone()
                counts[y] += 1

    num_classes = max(sums) + 1
    dim = next(iter(sums.values())).shape[0]
    prototypes = torch.zeros(num_classes, dim)
    for y in sums:
        prototypes[y] = sums[y] / counts[y]
    prototypes = F.normalize(prototypes, dim=1)
    return prototypes, dict(counts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="results/analysis/interclass_distance")
    ap.add_argument("--model", default="vit_small_patch16_224.augreg_in1k")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.root, "classes.txt")) as f:
        class_names = [line.split(" ", 1)[1].strip() for line in f]
    with open(os.path.join(args.root, "domains.json")) as f:
        domains = json.load(f)
    domain_names = [d["domain"] for d in domains]
    domain_of_class = {}
    for d in domains:
        lo, hi = d["ids"]
        for c in range(lo, hi + 1):
            domain_of_class[c] = d["domain"]

    print(f"extracting features with {args.model} on {device} ...")
    prototypes, counts = extract_prototypes(args.root, device, args.model, args.batch_size, args.workers)
    n = prototypes.shape[0]
    print(f"{n} class prototypes, {dict(sorted(((domain_of_class[c], counts.get(c, 0)) for c in range(n))))}")

    # cosine distance matrix between all class prototypes, 100x100
    sim = prototypes @ prototypes.T
    dist = (1 - sim).clamp(min=0).numpy()
    np.fill_diagonal(dist, np.nan)

    # domain-level n_domains x n_domains matrix: mean distance between every class pair
    # across the two domains (diagonal = mean pairwise distance among a domain's own classes,
    # i.e. "in-dataset" spread; off-diagonal = "between tasks")
    n_dom = len(domain_names)
    dom_dist = np.zeros((n_dom, n_dom))
    for i, di in enumerate(domains):
        lo_i, hi_i = di["ids"]
        for j, dj in enumerate(domains):
            lo_j, hi_j = dj["ids"]
            block = dist[lo_i : hi_i + 1, lo_j : hi_j + 1]
            dom_dist[i, j] = np.nanmean(block)

    np.save(os.path.join(args.out, "class_distance_matrix.npy"), dist)
    np.save(os.path.join(args.out, "domain_distance_matrix.npy"), dom_dist)
    with open(os.path.join(args.out, "domain_names.json"), "w") as f:
        json.dump(domain_names, f)

    # --- heatmaps ---
    for mat, names, title, fname in [
        (dom_dist, domain_names, "Mean cosine distance between domains (diag = in-domain class spread)",
         "domain_distance_heatmap.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 7))
        im = ax.imshow(mat, cmap="viridis")
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                         color="white" if mat[i, j] < mat.max() * 0.6 else "black", fontsize=8)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="cosine distance")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, fname), dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 11))
    im = ax.imshow(np.nan_to_num(dist, nan=0.0), cmap="viridis")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=5)
    ax.set_yticklabels(class_names, fontsize=5)
    ax.set_title("Cosine distance between all 100 class prototypes")
    fig.colorbar(im, ax=ax, label="cosine distance")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "class_distance_heatmap.png"), dpi=150)
    plt.close(fig)

    # --- markdown report ---
    in_domain_spread = {domain_names[i]: dom_dist[i, i] for i in range(n_dom)}
    between_domain = dom_dist.copy()
    np.fill_diagonal(between_domain, np.nan)

    lines = ["# Inter-class distance report\n",
             f"Backbone: `{args.model}` (frozen, ImageNet-pretrained, not domain-specific). "
             f"Distance: cosine distance between L2-normalized class-prototype (mean test-image "
             f"feature) pairs, in [0, 2] -- 0 = identical direction, 1 = orthogonal, 2 = opposite.\n",
             "## In-dataset: class spread within each domain\n",
             "How separable a domain's own 10 classes are from each other (mean pairwise distance, "
             "higher = classes look more different to the backbone, so the domain is probably easier "
             "to tell its classes apart within once learned).\n",
             "| Domain | Mean in-domain distance |", "|---|---|"]
    for d, v in sorted(in_domain_spread.items(), key=lambda x: -x[1]):
        lines.append(f"| {d} | {v:.3f} |")

    lines += ["\n## Between tasks: how different each domain is from the others\n",
              "Mean distance from a domain's classes to every other domain's classes. Closer domains "
              "(lower distance) are more likely to interfere with each other during continual "
              "learning (more forgetting risk when task order puts them close together).\n",
              "| Domain | Mean distance to other domains | Closest domain | Farthest domain |",
              "|---|---|---|---|"]
    for i, d in enumerate(domain_names):
        row = between_domain[i]
        mean_other = np.nanmean(row)
        closest = domain_names[int(np.nanargmin(row))]
        farthest = domain_names[int(np.nanargmax(row))]
        lines.append(f"| {d} | {mean_other:.3f} | {closest} | {farthest} |")

    lines += ["\n## Full domain x domain matrix\n",
              "Rows/cols in task order; diagonal = in-domain spread (same numbers as above).\n",
              "| | " + " | ".join(domain_names) + " |",
              "|---|" + "---|" * n_dom]
    for i, d in enumerate(domain_names):
        lines.append(f"| {d} | " + " | ".join(f"{dom_dist[i, j]:.2f}" for j in range(n_dom)) + " |")

    lines += ["\n## Files\n",
              "- `domain_distance_heatmap.png` -- the 10x10 domain matrix above, as a heatmap.",
              "- `class_distance_heatmap.png` -- all 100x100 class prototypes, full detail.",
              "- `class_distance_matrix.npy`, `domain_distance_matrix.npy`, `domain_names.json` -- raw arrays."]

    report = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "REPORT.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
