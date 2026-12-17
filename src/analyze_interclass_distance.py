"""Inter-class distance report for the 10-domain multi-domain CIL benchmark: how separable
classes are within each domain ("in-dataset"), and how different the domains are from each
other ("between tasks") -- useful as a rough predictor of forgetting severity (nearby tasks
interfere more) and within-task difficulty (nearby classes confuse more).

Features: frozen general-purpose ImageNet-pretrained backbone (not a domain-specific one --
the point is a neutral embedding space usable across X-rays, traffic signs, galaxies, etc.),
default timm `vit_small_patch16_224.augreg_in1k`, CLS token, L2-normalized. Per-class
prototype = mean of its images' normalized features, re-normalized. Distance between two
classes = cosine distance (1 - cosine similarity) between their prototypes, in [0, 2].

Review feedback on an earlier version of this script: prototype distance conflates "classes
share one domain-wide direction" with "classes are hard to tell apart", and is not comparable
across domains. This version adds two things that actually measure difficulty instead:
  - k-NN (k=20, cosine) and a linear probe (logistic regression) on frozen features, fit on
    train and evaluated on test, 10-way within each domain -- a real train->test difficulty
    number, not a proxy.
  - A bootstrap (resample each class's images with replacement, B times) confidence interval
    on the domain-distance matrix, so "closest domain" claims can be checked against the
    narrow 0.7-1.0 band the raw numbers sit in rather than taken at face value.
The prototype-distance numbers are kept (not everything needs replacing), but are now
explicitly labelled as a *spread* measure, not a difficulty measure.

Reads data/train.txt, data/test.txt, data/classes.txt, data/domains.json (written by
data/multidomain_prep/build_lists.py). --split picks which one feeds the prototypes/bootstrap
(default train, to avoid tuning on the test set); the difficulty measures always fit on train
and evaluate on test regardless, since that is what they are for.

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
from sklearn.linear_model import LogisticRegressionCV
from sklearn.neighbors import KNeighborsClassifier
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

KNN_K = 20
PROBE_CS = [0.1, 1.0, 10.0, 100.0, 1000.0]  # linear-probe C grid (includes the old default 1), 5-fold CV on train
BOOTSTRAP_B = 200
BOOTSTRAP_SEED = 0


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


def extract_features(root, device, model, split, batch_size, workers):
    """All per-image L2-normalized features + labels for one split (not aggregated into
    prototypes) -- needed for the bootstrap and the k-NN / linear-probe difficulty measures,
    not just the mean used for the distance report."""
    data_cfg = timm.data.resolve_data_config({}, model=model)
    mean, std = data_cfg["mean"], data_cfg["std"]
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    ds = ListDataset(root, f"{split}.txt", transform)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=workers, pin_memory=device.type == "cuda")

    all_feats, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                feats = model(images)
            feats = F.normalize(feats.float(), dim=1)
            all_feats.append(feats.cpu())
            all_labels.append(labels)
    return torch.cat(all_feats), torch.cat(all_labels)


def compute_prototypes(feats, labels, num_classes):
    dim = feats.shape[1]
    prototypes = torch.zeros(num_classes, dim)
    counts = {}
    for y in range(num_classes):
        mask = labels == y
        counts[y] = int(mask.sum())
        if counts[y] > 0:
            prototypes[y] = feats[mask].mean(0)
    return F.normalize(prototypes, dim=1), counts


def domain_distance_from_prototypes(prototypes, domains):
    n = prototypes.shape[0]
    sim = prototypes @ prototypes.T
    dist = (1 - sim).clamp(min=0).numpy()
    np.fill_diagonal(dist, np.nan)

    n_dom = len(domains)
    dom_dist = np.zeros((n_dom, n_dom))
    for i, di in enumerate(domains):
        lo_i, hi_i = di["ids"]
        for j, dj in enumerate(domains):
            lo_j, hi_j = dj["ids"]
            dom_dist[i, j] = np.nanmean(dist[lo_i : hi_i + 1, lo_j : hi_j + 1])
    return dist, dom_dist


def bootstrap_domain_distance(feats, labels, domains, num_classes, B, seed):
    """Resample each class's images with replacement B times, recompute prototypes and the
    domain distance matrix each time, so "closest domain" can be checked against a confidence
    interval instead of a single point estimate in a narrow 0.7-1.0 band."""
    rng = np.random.default_rng(seed)
    by_class = {y: np.where(labels.numpy() == y)[0] for y in range(num_classes)}
    n_dom = len(domains)
    boot = np.zeros((B, n_dom, n_dom))
    for b in range(B):
        resampled = torch.zeros_like(feats[:num_classes])
        for y, idx in by_class.items():
            if len(idx) == 0:
                continue
            sampled = rng.choice(idx, size=len(idx), replace=True)
            resampled[y] = feats[sampled].mean(0)
        resampled = F.normalize(resampled, dim=1)
        _, dom_dist_b = domain_distance_from_prototypes(resampled, domains)
        boot[b] = dom_dist_b
    return boot


def domain_difficulty(train_feats, train_labels, test_feats, test_labels, domains):
    """Real train->test difficulty per domain: k-NN and linear-probe accuracy on frozen
    features, 10-way within the domain's own classes. Replaces in-domain prototype distance
    as the thing to actually trust for "how hard is this domain"."""
    results = {}
    for d in domains:
        lo, hi = d["ids"]
        tr_mask = (train_labels >= lo) & (train_labels <= hi)
        te_mask = (test_labels >= lo) & (test_labels <= hi)
        Xtr, ytr = train_feats[tr_mask].numpy(), train_labels[tr_mask].numpy()
        Xte, yte = test_feats[te_mask].numpy(), test_labels[te_mask].numpy()

        knn = KNeighborsClassifier(n_neighbors=KNN_K, metric="cosine").fit(Xtr, ytr)
        knn_acc = knn.score(Xte, yte)

        # C chosen by CV on train instead of the fixed default C=1: on unit-norm features a fixed
        # C can over- or under-regularize depending on how close a domain's classes sit. The grid
        # contains 1, so CV can always fall back to the old setting.
        probe = LogisticRegressionCV(Cs=PROBE_CS, cv=5, max_iter=5000).fit(Xtr, ytr)
        probe_acc = probe.score(Xte, yte)
        probe_c = float(np.ravel(probe.C_)[0])  # C_ is an array in older sklearn, a scalar in newer  # C_ is an array in older sklearn, a scalar in newer

        results[d["domain"]] = {"knn_acc": knn_acc, "probe_acc": probe_acc, "probe_c": probe_c}
    return results


def describe_backbone(model_name):
    """Best-effort label for the report header, derived from the model name instead of a
    hardcoded "ImageNet-pretrained" that was wrong for the iNat500 backbone (trained from
    scratch, not ImageNet). Override with --backbone-desc for anything this misreads."""
    name = model_name.lower()
    if "inat500" in name:
        return "pretrained from scratch on iNat-500, not domain-specific"
    if any(tag in name for tag in ("in21k_ft_in1k", "in1k", "in21k")):
        return "ImageNet-pretrained, not domain-specific"
    return "pretrained (unrecognized source -- pass --backbone-desc to label this correctly)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default="results/analysis/interclass_distance")
    ap.add_argument("--model", default="vit_small_patch16_224.augreg_in1k")
    ap.add_argument("--backbone-desc", default=None,
                     help="free-text description for the report header; auto-derived from --model if omitted")
    ap.add_argument("--split", choices=["train", "test"], default="train",
                     help="which split feeds the prototypes/bootstrap (default train); the "
                          "k-NN/linear-probe difficulty numbers always fit on train, eval on test")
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
    n_dom = len(domain_names)
    num_classes = len(class_names)

    model = timm.create_model(args.model, pretrained=True, num_classes=0).to(device).eval()
    data_cfg = timm.data.resolve_data_config({}, model=model)
    print(f"normalization for {args.model}: mean={data_cfg['mean']} std={data_cfg['std']}")

    print(f"extracting train features with {args.model} on {device} ...")
    train_feats, train_labels = extract_features(args.root, device, model, "train", args.batch_size, args.workers)
    print(f"extracting test features with {args.model} on {device} ...")
    test_feats, test_labels = extract_features(args.root, device, model, "test", args.batch_size, args.workers)

    proto_feats, proto_labels = (train_feats, train_labels) if args.split == "train" else (test_feats, test_labels)
    prototypes, counts = compute_prototypes(proto_feats, proto_labels, num_classes)
    print(f"{num_classes} class prototypes from {args.split}, counts e.g. {dict(list(counts.items())[:3])}")

    dist, dom_dist = domain_distance_from_prototypes(prototypes, domains)

    print(f"bootstrapping domain distance (B={BOOTSTRAP_B}) ...")
    boot = bootstrap_domain_distance(proto_feats, proto_labels, domains, num_classes, BOOTSTRAP_B, BOOTSTRAP_SEED)
    boot_lo = np.percentile(boot, 2.5, axis=0)
    boot_hi = np.percentile(boot, 97.5, axis=0)

    print("computing k-NN / linear-probe difficulty (train -> test) ...")
    difficulty = domain_difficulty(train_feats, train_labels, test_feats, test_labels, domains)

    np.save(os.path.join(args.out, "class_distance_matrix.npy"), dist)
    np.save(os.path.join(args.out, "domain_distance_matrix.npy"), dom_dist)
    np.save(os.path.join(args.out, "domain_distance_bootstrap.npy"), boot)
    with open(os.path.join(args.out, "domain_names.json"), "w") as f:
        json.dump(domain_names, f)

    # --- heatmaps ---
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(dom_dist, cmap="viridis")
    ax.set_xticks(range(n_dom))
    ax.set_yticks(range(n_dom))
    ax.set_xticklabels(domain_names, rotation=45, ha="right")
    ax.set_yticklabels(domain_names)
    for i in range(n_dom):
        for j in range(n_dom):
            ax.text(j, i, f"{dom_dist[i, j]:.2f}", ha="center", va="center",
                     color="white" if dom_dist[i, j] < dom_dist.max() * 0.6 else "black", fontsize=8)
    ax.set_title("Mean cosine distance between domains (diag = in-domain prototype spread)")
    fig.colorbar(im, ax=ax, label="cosine distance")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "domain_distance_heatmap.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 11))
    im = ax.imshow(np.nan_to_num(dist, nan=0.0), cmap="viridis")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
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

    backbone_desc = args.backbone_desc or describe_backbone(args.model)
    lines = ["# Inter-class distance report\n",
             f"Backbone: `{args.model}` (frozen, {backbone_desc}). Prototypes/bootstrap from "
             f"`{args.split}.txt`; difficulty numbers always fit on train, evaluate on test.\n",
             "## Within-domain difficulty: k-NN and linear probe (the actual difficulty measure)\n",
             f"10-way classification within each domain's own classes, frozen features, fit on "
             f"train / evaluated on test. k-NN: k={KNN_K}, cosine distance. Linear probe: "
             f"logistic regression, C from {PROBE_CS} by 5-fold CV on train. This replaces in-domain prototype distance as the number to "
             f"trust for \"how hard is this domain\" -- see the note below on why that one isn't "
             f"a difficulty measure.\n",
             "| Domain | k-NN acc | Linear-probe acc | Probe C | In-domain prototype distance (spread, not difficulty) |",
             "|---|---|---|---|---|"]
    for d in sorted(domain_names, key=lambda d: difficulty[d]["probe_acc"]):
        lines.append(
            f"| {d} | {difficulty[d]['knn_acc']:.3f} | {difficulty[d]['probe_acc']:.3f} | {difficulty[d]['probe_c']:g} | "
            f"{in_domain_spread[d]:.3f} |"
        )

    lines += ["\n## In-dataset: prototype spread within each domain (not a difficulty measure)\n",
              "Mean pairwise cosine distance between a domain's own 10 class prototypes. All "
              "classes of a domain share a large common direction (the \"domain mean\"), so this "
              "shrinks toward 0 regardless of real separability, and the scale is not comparable "
              "across domains -- use the k-NN / linear-probe table above for actual difficulty.\n",
              "| Domain | Mean in-domain distance |", "|---|---|"]
    for d, v in sorted(in_domain_spread.items(), key=lambda x: -x[1]):
        lines.append(f"| {d} | {v:.3f} |")

    lines += ["\n## Between tasks: how different each domain is from the others\n",
              "Mean distance from a domain's classes to every other domain's classes. Closer domains "
              "(lower distance) are more likely to interfere with each other during continual "
              f"learning. \"Closest\"/\"farthest\" are only reported when their {BOOTSTRAP_B}-"
              "resample bootstrap 95% confidence intervals don't overlap the next domain's -- "
              "otherwise the raw numbers sit too close together in a narrow 0.7-1.0 band to "
              "trust the ranking.\n",
              "| Domain | Mean distance to other domains | Closest domain | Farthest domain |",
              "|---|---|---|---|"]
    for i, d in enumerate(domain_names):
        row = between_domain[i]
        mean_other = np.nanmean(row)
        valid = np.where(~np.isnan(row))[0]  # exclude the self/NaN diagonal entry entirely
        order = valid[np.argsort(row[valid])]
        closest_idx, second_idx = order[0], order[1]
        farthest_idx, second_farthest_idx = order[-1], order[-2]

        def confident_or_not(a, b, direction):
            # direction: "closer" (a should be smaller) or "farther" (a should be larger)
            lo_a, hi_a = boot_lo[i, a], boot_hi[i, a]
            lo_b, hi_b = boot_lo[i, b], boot_hi[i, b]
            no_overlap = hi_a < lo_b if direction == "closer" else lo_a > hi_b
            label = domain_names[a]
            return label if no_overlap else f"{label} (not confident vs {domain_names[b]})"

        closest = confident_or_not(closest_idx, second_idx, "closer")
        farthest = confident_or_not(farthest_idx, second_farthest_idx, "farther")
        lines.append(f"| {d} | {mean_other:.3f} | {closest} | {farthest} |")

    lines += ["\n## Full domain x domain matrix\n",
              "Rows/cols in task order; diagonal = in-domain spread (same numbers as above). "
              f"Each cell: point estimate [{BOOTSTRAP_B}-resample 95% CI].\n",
              "| | " + " | ".join(domain_names) + " |",
              "|---|" + "---|" * n_dom]
    for i, d in enumerate(domain_names):
        row = " | ".join(
            f"{dom_dist[i, j]:.2f} [{boot_lo[i, j]:.2f},{boot_hi[i, j]:.2f}]" for j in range(n_dom)
        )
        lines.append(f"| {d} | " + row + " |")

    lines += ["\n## Files\n",
              "- `domain_distance_heatmap.png` -- the 10x10 domain matrix above, as a heatmap.",
              "- `class_distance_heatmap.png` -- all 100x100 class prototypes, full detail.",
              "- `class_distance_matrix.npy`, `domain_distance_matrix.npy`, "
              "`domain_distance_bootstrap.npy` (shape `[B, n_domains, n_domains]`), "
              "`domain_names.json` -- raw arrays."]

    report = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "REPORT.md"), "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
