"""NCM / SimpleCIL eval of vit-orth backbones (frozen, eval mode) on all classes of iNat-500.

Usage:
    python src/analyze_ncm.py --data <inat500 root> --out <file.json> --model NAME CONFIG [CKPT] [--model ...]
        [--num-classes 500] [--split 200] [--batch 256] [--workers 3] [--max-per-class N]

Each --model is either
    NAME CONFIG        the pretrained backbone (approach_args.backbone_weights of the CIL config), i.e. before CIL
    NAME CONFIG CKPT   the backbone of a CIL checkpoint (models/taskT.ckpt of LLL_Net_VitHydra), heads ignored
All models see the same images in one pass over the data (test transform: resize 256 bicubic, center crop 224).

Prototypes: mean of the L2-normalized features of ALL train images of each class; prediction: the prototype with
the highest cosine on the test image. Feature sets: cls, dist, concat = [norm(cls); norm(dist)].
Reported top-1 (%):
    all500        500-way, all test images
    all500_lo     500-way, test images of classes [0, split)        (pretraining classes)
    all500_hi     500-way, test images of classes [split, 500)      (CIL classes)
    hi300         (500 - split)-way among the CIL classes only, their test images (= pretraining SimpleCIL)
    lo200         split-way among the pretraining classes only, their test images
  with --seen-hi H (CIL classes [split, H) already learned, e.g. a task-9 checkpoint: H = 300):
    all500_seen / all500_unseen   500-way, test images of the seen [split, H) / unseen [H, 500) CIL classes
    seen_only     (H - split)-way among the seen classes only (the classes TAg is computed on)
    unseen_only   (500 - H)-way among the unseen classes only
--max-per-class limits the images per class (local smoke tests only).
"""
import argparse
import importlib
import json
import os
import sys
from collections import defaultdict

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from networks import set_model_head_var  # noqa: E402


class ListDataset(Dataset):
    """Images from a `<relative_path> <class_id>` list with class_id < num_classes."""

    def __init__(self, root, list_file, num_classes, transform, max_per_class=None):
        self.samples, count = [], defaultdict(int)
        with open(os.path.join(root, list_file)) as f:
            for line in f:
                path, label = line.split()
                y = int(label)
                if y < num_classes and (max_per_class is None or count[y] < max_per_class):
                    self.samples.append((os.path.join(root, path), y))
                    count[y] += 1
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        return self.transform(Image.open(path).convert('RGB')), y


def test_transform():
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


def load_backbone(config, ckpt):
    args = json.load(open(config))
    net = getattr(importlib.import_module('networks'), args['network'])(pretrained=False)
    set_model_head_var(net)
    if ckpt is None:
        path = args['approach_args']['backbone_weights']
        net.load_state_dict(torch.load(path, map_location='cpu'))
    else:
        path = ckpt
        sd = torch.load(ckpt, map_location='cpu')
        net.load_state_dict({k[len('model.'):]: v for k, v in sd.items() if k.startswith('model.')})
    print(f'loaded {path}', flush=True)
    return net.eval()


def feats(tokens):
    """{cls, dist, concat} L2-normalized features from [B, 2, D] tokens."""
    c, d = F.normalize(tokens[:, 0].float(), dim=1), F.normalize(tokens[:, 1].float(), dim=1)
    return {'cls': c, 'dist': d, 'concat': torch.cat([c, d], 1)}


@torch.no_grad()
def run(models, loader, device, fn):
    for images, y in loader:
        images = images.to(device, non_blocking=True)
        for name, net in models.items():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                tokens = net.forward_tokens(images)
            fn(name, feats(tokens), y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--model', nargs='+', action='append', required=True, metavar='NAME CONFIG [CKPT]')
    p.add_argument('--num-classes', type=int, default=500)
    p.add_argument('--split', type=int, default=200)
    p.add_argument('--seen-hi', type=int, default=None,
                   help='CIL classes [split, seen_hi) already learned (e.g. 300 after 10 tasks): adds seen / unseen')
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--max-per-class', type=int, default=None)
    a = p.parse_args()
    for m in a.model:
        assert len(m) in (2, 3), f'--model NAME CONFIG [CKPT], got {m}'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    C, S, H = a.num_classes, a.split, a.seen_hi
    assert H is None or S < H <= C

    models = {m[0]: load_backbone(m[1], m[2] if len(m) == 3 else None).to(device) for m in a.model}

    def loader(list_file):
        ds = ListDataset(a.data, list_file, C, test_transform(), a.max_per_class)
        print(f'{list_file}: {len(ds)} images', flush=True)
        return DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.workers, pin_memory=True)

    # prototypes: per-class sums of the normalized features (all train images)
    sums, counts = {}, torch.zeros(C, device=device)

    def add_train(name, f, y):
        y = y.to(device)
        if name == next(iter(models)):
            counts.index_add_(0, y, torch.ones_like(y, dtype=torch.float))
        for k, v in f.items():
            s = sums.setdefault((name, k), torch.zeros(C, v.shape[1], device=device))
            s.index_add_(0, y, v)

    run(models, loader('train.txt'), device, add_train)
    assert (counts > 0).all(), f'classes without train images: {(counts == 0).nonzero().flatten().tolist()}'
    protos = {key: F.normalize(s / counts[:, None], dim=1) for key, s in sums.items()}

    # test: hits per evaluation
    hits, num = defaultdict(float), defaultdict(float)

    def add_test(name, f, y):
        y = y.to(device)
        lo, hi = y < S, y >= S
        for k, v in f.items():
            sim = v @ protos[(name, k)].T                      # [B, C]
            pred = sim.argmax(1)
            pred_hi = sim[:, S:].argmax(1) + S
            pred_lo = sim[:, :S].argmax(1)
            evs = [('all500', torch.ones_like(lo), pred), ('all500_lo', lo, pred),
                   ('all500_hi', hi, pred), ('hi300', hi, pred_hi), ('lo200', lo, pred_lo)]
            if H is not None:
                seen, unseen = (y >= S) & (y < H), y >= H
                evs += [('all500_seen', seen, pred), ('all500_unseen', unseen, pred),
                        ('seen_only', seen, sim[:, S:H].argmax(1) + S),        # = the classes TAg is computed on
                        ('unseen_only', unseen, sim[:, H:].argmax(1) + H)]
            for ev, mask, pr in evs:
                hits[(name, k, ev)] += ((pr == y) & mask).sum().item()
                num[(name, k, ev)] += mask.sum().item()

    run(models, loader('test.txt'), device, add_test)

    evals = ['all500', 'all500_lo', 'all500_hi', 'hi300', 'lo200']
    if H is not None:
        evals += ['all500_seen', 'all500_unseen', 'seen_only', 'unseen_only']
    res = {name: {k: {ev: 100.0 * hits[(name, k, ev)] / max(num[(name, k, ev)], 1) for ev in evals}
                  for k in ['cls', 'dist', 'concat']} for name in models}
    print('\nNCM top-1 (%): ' + ' '.join(f'{ev:>6s}' for ev in evals))
    for name in models:
        for k in ['cls', 'dist', 'concat']:
            print(f'{name:28s} {k:7s} ' + ' '.join(f'{res[name][k][ev]:6.1f}' for ev in evals))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({'models': {m[0]: m[1:] for m in a.model}, 'split': S, 'seen_hi': H, 'results': res}, open(a.out, 'w'), indent=1)
    print(f'saved {a.out}')


if __name__ == '__main__':
    main()
