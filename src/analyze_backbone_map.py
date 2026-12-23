"""2D maps of the backbones a CIL run passes through (e.g. finetuning vs joint), from the kept task checkpoints.

Points: the pretrained backbone and every <results>/<run>/10/models/task{t}.ckpt (t in --tasks). Three outputs:
  weights.png   PCA of the flattened backbone weights, one point per checkpoint (where training moved the backbone)
  features.png  PCA of the features of the same test images, one point per checkpoint (how its outputs changed)
  images.png    the test images themselves: pretrained vs the --compare runs after the last task, one shared PCA basis
A 2D map drops most dimensions, so maps.md has the full-dimensional numbers (distances, angle between the two
displacements from the pretrained backbone, linear CKA per domain) and the variance each map keeps.
Distances are meaningful because all runs start from the same pretrained weights.

Usage (repo root):
    python src/analyze_backbone_map.py --root data
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

RUNS = ["finetuning", "lwf_v2_l1", "lwf_v2_l3", "lwf_v2_l6", "lwf_oracle_l1", "lwf_oracle_l3", "lwf_oracle_l6", "joint_v3"]
FAMILY = [("finetuning", "#257de0"), ("lwf_v2", "#f47230"), ("lwf_oracle", "#00b894"), ("joint", "#f2a600")]
STYLES = {"l3": "--", "l6": ":"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # 'in1k' normalisation of the CIL configs


class TestImages(Dataset):
    """The first `per_class` images of every class in test.txt, as uint8 tensors."""

    def __init__(self, root, per_class):
        self.root, self.samples, seen = root, [], {}
        with open(os.path.join(root, "test.txt")) as f:
            for line in f:
                path, y = line.split()
                seen[y] = seen.get(y, 0) + 1
                if seen[y] <= per_class:
                    self.samples.append((path, int(y)))
        self.transform = transforms.Compose([transforms.CenterCrop(224), transforms.PILToTensor()])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        return self.transform(Image.open(os.path.join(self.root, path)).convert("RGB")), y


def pca2(rows):
    """2D PCA scores of the rows of a [n, D] matrix (D >> n) through the n x n Gram matrix, + variance ratios."""
    x = rows - rows.mean(0, keepdim=True)
    val, vec = torch.linalg.eigh((x @ x.T).double())
    val, vec = val.flip(0).clamp(min=0), vec.flip(1)
    return (vec[:, :2] * val[:2].sqrt()).numpy(), (val[:2] / val.sum()).numpy()


def cka(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return ((a.T @ b).norm() ** 2 / ((a.T @ a).norm() * (b.T @ b).norm())).item()


@torch.no_grad()
def features(model, images, device, batch_size):
    norm = transforms.Normalize(MEAN, STD)
    return torch.cat([model(norm(images[i:i + batch_size].to(device).float() / 255)).float().cpu()
                      for i in range(0, len(images), batch_size)])


def plot_map(xy, ratio, points, title, path):
    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
    for run in dict.fromkeys(r for r, _ in points if r):
        idx = [0] + [i for i, (r, _) in enumerate(points) if r == run]
        color = next((c for f, c in FAMILY if run.startswith(f)), "#666666")
        ax.plot(*xy[idx].T, STYLES.get(run.split("_")[-1], "-"), color=color, lw=1.8, marker="o", ms=5, label=run)
        for i in idx[1:]:
            ax.annotate(str(points[i][1] + 1), xy[i], xytext=(4, 4), textcoords="offset points", fontsize=8, color="#666666")
    ax.plot(*xy[0], "*", color="#1a1a1a", ms=14, label="pretrained", zorder=5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set(xlabel=f"PC1 ({ratio[0]:.0%} of variance)", ylabel=f"PC2 ({ratio[1]:.0%})",
           title=title + " (number = tasks learned)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_images(feats, labels, domains, path):
    names = list(feats)
    # each model's mean feature is removed: a shift common to all images only changes a linear head's bias
    feats = {n: f - f.mean(0) for n, f in feats.items()}
    allf = torch.cat([feats[n] for n in names])
    _, s, v = torch.pca_lowrank(allf, center=False, q=min(50, *allf.shape), niter=6)
    ratio = (s[:2] ** 2).sum() / (allf ** 2).sum()
    fig, axes = plt.subplots(1, len(names), figsize=(5.5 * len(names), 5.5), dpi=200, sharex=True, sharey=True)
    for ax, n in zip(axes, names):
        xy = (feats[n] @ v[:, :2]).numpy()
        for k, d in enumerate(domains):
            m = ((labels >= d["ids"][0]) & (labels <= d["ids"][1])).numpy()
            ax.scatter(*xy[m].T, s=5, alpha=0.45, color=plt.cm.tab10(k), linewidths=0)
            ax.annotate(d["domain"].replace("_subset", ""), xy[m].mean(0), ha="center", fontsize=9, weight="bold",
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=1))
        ax.set_title(n)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel(f"PC1 / PC2 of all panels together (each model centred), {ratio:.0%} of variance")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data")
    ap.add_argument("--results", default="results/vit_small_inat500/multidomain10")
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--compare", nargs=2, default=["finetuning", "joint_v3"])
    ap.add_argument("--tasks", nargs="+", type=int, default=[2, 4, 7, 9])
    ap.add_argument("--model", default="hf-hub:YiannisChionas/vit_small_patch16_224.inat500")
    ap.add_argument("--per-class", type=int, default=20, help="test images per class")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/analysis/backbone_map")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batches = list(DataLoader(TestImages(args.root, args.per_class), batch_size=args.batch_size, num_workers=args.workers))
    images, labels = torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches])
    with open(os.path.join(args.root, "domains.json")) as f:
        domains = json.load(f)

    model = timm.create_model(args.model, pretrained=True, num_classes=0).to(device).eval()
    keys = [k for k, v in model.state_dict().items() if v.is_floating_point()]
    points, weights, feats = [], [], []

    def add(run, task):
        sd = model.state_dict()
        points.append((run, task))
        weights.append(torch.cat([sd[k].float().cpu().flatten() for k in keys]))
        feats.append(features(model, images, device, args.batch_size))
        print(f"{run or 'pretrained'} task {task}: done", flush=True)

    add("", -1)
    for run in args.runs:
        for t in args.tasks:
            path = os.path.join(args.results, run, "10", "models", f"task{t}.ckpt")
            if not os.path.exists(path):
                print(f"MISSING, skipped: {path}")
                continue
            sd = torch.load(path, map_location="cpu")
            model.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}, strict=True)
            add(run, t)

    W = torch.stack(weights)
    base = W[0].norm()
    F = torch.stack(feats)
    centred = F - F.mean(1, keepdim=True)
    xy_w, r_w = pca2(W)
    xy_f, r_f = pca2(centred.flatten(1))
    plot_map(xy_w, r_w, points, "Backbone weights", os.path.join(args.out, "weights.png"))
    plot_map(xy_f, r_f, points, "Features of the same test images", os.path.join(args.out, "features.png"))

    at = {p: i for i, p in enumerate(points)}
    a, b = args.compare
    lines = ["# Backbone maps", "", f"{len(labels)} test images, model {args.model}.",
             f"Variance kept by the 2D maps: weights {r_w.sum():.1%}, features {r_f.sum():.1%}.", "",
             "## Distance from the pretrained backbone (all dimensions)", "",
             "| Run | Tasks learned | Weights: ‖θ − θ_pre‖ / ‖θ_pre‖ | Features: CKA with pretrained |", "|---|---|---|---|"]
    lines += [f"| {r} | {t + 1} | {(W[i] - W[0]).norm() / base:.4f} | {cka(F[i], F[0]):.3f} |"
              for i, (r, t) in enumerate(points) if r]
    lines += ["", f"## {a} vs {b}", "",
              "cos = angle between the two displacements from the pretrained weights (1 same direction, 0 unrelated).", "",
              "| Tasks learned | Weights: distance / ‖θ_pre‖ | cos | Features: CKA |", "|---|---|---|---|"]
    both = [t for t in args.tasks if (a, t) in at and (b, t) in at]
    for t in both:
        i, j = at[(a, t)], at[(b, t)]
        cos = torch.nn.functional.cosine_similarity(W[i] - W[0], W[j] - W[0], dim=0)
        lines.append(f"| {t + 1} | {(W[i] - W[j]).norm() / base:.4f} | {cos:.3f} | {cka(F[i], F[j]):.3f} |")
    lines += ["", f"## Every run vs {b} (same number of tasks learned)", "",
              "| Run | Tasks learned | Weights: distance / ‖θ_pre‖ | cos | Features: CKA |", "|---|---|---|---|---|"]
    for t in [t for t in args.tasks if (b, t) in at]:
        j = at[(b, t)]
        lines.append(f"| pretrained | {t + 1} | {(W[0] - W[j]).norm() / base:.4f} | - | {cka(F[0], F[j]):.3f} |")
        for i, (r, u) in enumerate(points):
            if u == t and r != b:
                cos = torch.nn.functional.cosine_similarity(W[i] - W[0], W[j] - W[0], dim=0)
                lines.append(f"| {r} | {t + 1} | {(W[i] - W[j]).norm() / base:.4f} | {cos:.3f} | {cka(F[i], F[j]):.3f} |")
    if both:
        t = both[-1]
        i, j = at[(a, t)], at[(b, t)]
        lines += ["", f"## Features per domain after {t + 1} tasks (linear CKA)", "",
                  f"| Domain | {a} vs {b} | {a} vs pretrained | {b} vs pretrained |", "|---|---|---|---|"]
        for d in domains:
            m = (labels >= d["ids"][0]) & (labels <= d["ids"][1])
            lines.append(f"| {d['domain']} | {cka(F[i][m], F[j][m]):.3f} | {cka(F[i][m], F[0][m]):.3f} | {cka(F[j][m], F[0][m]):.3f} |")
        plot_images({"pretrained": F[0], a: F[i], b: F[j]}, labels, domains, os.path.join(args.out, "images.png"))
    with open(os.path.join(args.out, "maps.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    np.savez(os.path.join(args.out, "maps.npz"), points=np.array([f"{r or 'pretrained'}:{t}" for r, t in points]),
             weights_xy=xy_w, features_xy=xy_f,
             weights_dist=np.array([[(u - v).norm().item() for v in W] for u in W]))


if __name__ == "__main__":
    main()
