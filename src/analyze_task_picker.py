"""Frozen task picker: the pretrained backbone picks the task, the model trained in a CIL run picks the class.

Picker  = the backbone every run starts from, never trained: a class mean per class (train images, test transform),
          picked task = task of the nearest mean (cosine). The means of a frozen backbone stay valid for ever and no
          image has to be kept. Two pickers: the plain ViT-S and the full token of ViT_Hydra4f.
Class   = the finished run (--ckpt, last task): softmax over the classes of the picked task; ViT_Hydra4f runs average the
          softmaxes of their heads, as lwf_hydra_v17 does for TAw.

Reported for every run, over all test images: TAw (perfect picker), the run's own TAg (one softmax over all classes) and
the TAg with each picker. TAw and own TAg must equal the run's logged matrices, and the pickers' own accuracies the
logged simplecil runs (TAg 57.54 plain ViT-S, 59.13 full token): the script checks both and says MISMATCH otherwise.

Usage (repo root):
    python src/analyze_task_picker.py --root data
"""
import argparse
import glob
import json
import os

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from datasets.token_filters import FILTERS, token_view
from networks.vit_hydra_views import vit_hydra4_small_patch16_224_cil

VIT, HYDRA = 'vit_small_inat500/multidomain10', 'vit_hydra4f_inat500/multidomain10'
RUNS = [f'{VIT}/{r}' for r in ('finetuning', 'lwf_v2_l1', 'lwf_v2_l3', 'lwf_v2_l6', 'lwf_oracle_l6', 'joint_v3')] + \
       [f'{HYDRA}/{r}' for r in ('lwf_hydra_v17_full_l1', 'lwf_hydra_v17_l1', 'lwf_hydra_v17_l3', 'lwf_hydra_v17_l6')]
ONE_TOKEN = ('lwf_hydra_v17_full_l1', 'lwf_hydra_v17_full_l6', 'lwf_hydra_v18_full_l6')   # runs with tokens ["full"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)    # 'in1k' normalisation of the CIL configs
TOLERANCE = 0.15    # points of accuracy; 0.01 = one of the 10000 test images


class ListImages(Dataset):
    """All images of a list file, with the test transform of the CIL runs."""

    def __init__(self, root, split):
        self.root = root
        with open(os.path.join(root, split)) as f:
            self.samples = [(p, int(y)) for p, y in (line.split() for line in f if line.strip())]
        self.transform = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(),
                                             transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        return self.transform(Image.open(os.path.join(self.root, path)).convert('RGB')), y


@torch.no_grad()
def over(loader, fn, device):
    """fn(images) for every batch -> (outputs, labels), on the CPU."""
    out, labels = [], []
    for images, y in loader:
        out.append(fn(images.to(device, non_blocking=True)).cpu())
        labels.append(y)
    return torch.cat(out), torch.cat(labels)


def run_model(sd, tokens, device, vit):
    """images -> (softmax over all classes, softmax per task) stacked [B, 2, classes], averaged over the heads."""
    hydra = 'heads.0.0.weight' in sd
    model = vit_hydra4_small_patch16_224_cil() if hydra else timm.create_model(vit, num_classes=0)
    if hydra:
        model.heads = torch.nn.ModuleList()     # pretraining heads: dropped by the CIL network
    model.load_state_dict({k[len('model.'):]: v for k, v in sd.items() if k.startswith('model.')}, strict=True)
    model.to(device).eval()
    n = 1 + max(int(k.split('.')[1]) for k in sd if k.startswith('heads.'))
    key = (lambda t, k: f'heads.{t}.{k}') if hydra else (lambda t, k: f'heads.{t}')
    heads = {k: [(sd[key(t, k) + '.weight'].to(device), sd[key(t, k) + '.bias'].to(device)) for t in range(n)]
             for k in tokens}

    def forward(images):
        p_all, p_task = 0, 0
        for k in tokens:
            z = model.forward_token(token_view(images, k, training=False), k) if hydra else model(images)
            o = [F.linear(z, w, b) for w, b in heads[k]]
            p_all = p_all + F.softmax(torch.cat(o, 1), 1) / len(tokens)
            p_task = p_task + torch.cat([F.softmax(x, 1) for x in o], 1) / len(tokens)
        return torch.stack([p_all, p_task], 1)
    return forward


def logged(results, run, last):
    """Last row (mean TAw, mean TAg) of the matrices the run logged, or None."""
    row = []
    for m in ('taw', 'tag'):
        files = sorted(glob.glob(os.path.join(results, run, '10', 'results', f'acc_{m}*.txt')))
        if not files:
            return None
        row.append(100 * np.loadtxt(files[-1])[last, :last + 1].mean())
    return row


def compare(ours, log):
    if log is None:
        return 'no logged matrices'
    gap = max(abs(a - b) for a, b in zip(ours, log))
    return 'ok' if gap <= TOLERANCE else f'MISMATCH (logged {log[0]:.2f} / {log[1]:.2f})'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', default='data')
    ap.add_argument('--results', default='results')
    ap.add_argument('--runs', nargs='+', default=RUNS, help='folders under --results')
    ap.add_argument('--ckpt', default='task9.ckpt')
    ap.add_argument('--vit', default='hf-hub:YiannisChionas/vit_small_patch16_224.inat500')
    ap.add_argument('--hydra-weights', default='results/pretraining/ViT_Hydra4f_iNat500/vit_hydra4f_final.pth')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default='results/analysis/task_picker')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with open(os.path.join(args.root, 'domains.json')) as f:
        domains = json.load(f)
    train, test = [DataLoader(ListImages(args.root, s), batch_size=args.batch_size, num_workers=args.workers,
                              pin_memory=device.type == 'cuda') for s in ('train.txt', 'test.txt')]
    task_of = torch.cat([torch.full((d['ids'][1] - d['ids'][0] + 1,), t) for t, d in enumerate(domains)])
    T, last = len(domains), len(domains) - 1
    names = [d['domain'].replace('_subset', '') for d in domains]

    # --- pickers
    hydra = vit_hydra4_small_patch16_224_cil()
    hydra.heads = torch.nn.ModuleList()
    hydra.load_state_dict({k: v for k, v in torch.load(args.hydra_weights, map_location='cpu').items()
                           if not k.startswith('heads.')})
    vit = timm.create_model(args.vit, pretrained=args.vit.startswith('hf-hub:'), num_classes=0)
    k_full = FILTERS.index('full')
    pickers, own, checks = {}, {}, {}
    for name, net, fn, simplecil in (
            ('plain ViT-S', vit, lambda x: vit(x), f'{VIT}/simplecil'),
            ('ViT-Hydra full token', hydra, lambda x: hydra.forward_token(x, k_full), f'{HYDRA}/simplecil_full')):
        net.to(device).eval()
        z, y = over(train, fn, device)
        means = torch.stack([z[y == c].mean(0) for c in range(len(task_of))])
        z, labels = over(test, fn, device)
        truth = task_of[labels]
        by_task = lambda hit: np.array([100 * hit[truth == t].float().mean().item() for t in range(T)])
        sim = F.normalize(z, dim=1) @ F.normalize(means, dim=1).T
        nearest = sim.argmax(1)
        inside = sim.masked_fill(task_of[None] != truth[:, None], -2).argmax(1)     # nearest mean of the right task
        pickers[name], own[name] = task_of[nearest], nearest == labels
        checks[name] = compare((by_task(inside == labels).mean(), by_task(own[name]).mean()),
                               logged(args.results, simplecil, last))
        print(f'picker {name}: right task {by_task(pickers[name] == truth).mean():.2f} | check: {checks[name]}', flush=True)

    # --- runs
    rows = []
    first = torch.tensor([d['ids'][0] for d in domains])
    for run in args.runs:
        path = os.path.join(args.results, run, '10', 'models', args.ckpt)
        if not os.path.exists(path):
            print(f'MISSING, skipped: {path}', flush=True)
            continue
        sd = torch.load(path, map_location='cpu')
        name = os.path.basename(run)
        tokens = [k_full] if name in ONE_TOKEN or 'heads.0.0.weight' not in sd else list(range(len(FILTERS)))
        p, _ = over(test, run_model(sd, tokens, device, args.vit), device)
        # class picked inside every task: [N, T]
        inside = torch.stack([p[:, 1, d['ids'][0]:d['ids'][1] + 1].argmax(1) + first[t] for t, d in enumerate(domains)], 1)
        pick = lambda task: inside.gather(1, task[:, None])[:, 0] == labels
        res = {'TAw': by_task(pick(truth)), 'own TAg': by_task(p[:, 0].argmax(1) == labels),
               **{f'TAg, picker {n}': by_task(pick(t)) for n, t in pickers.items()}}
        check = compare((res['TAw'].mean(), res['own TAg'].mean()), logged(args.results, run, last))
        rows.append((name, res, check))
        print(f'{name}: ' + ' | '.join(f'{k} {v.mean():.2f}' for k, v in res.items()) + f' | check: {check}', flush=True)

    cols = ['TAw', 'own TAg'] + [f'TAg, picker {n}' for n in pickers]
    lines = ['# Frozen task picker + trained model', '',
             'Generated by `src/analyze_task_picker.py` (definitions at the top of the script). %, after the last task.', '',
             '## Pickers', '', '| Picker | Right task | Own TAg (= SimpleCIL) | Check against the log | ' + ' | '.join(names) + ' |',
             '|---|---|---|---|' + '---|' * T]
    for n, t in pickers.items():
        r = by_task(t == truth)
        lines.append(f'| {n} | {r.mean():.2f} | {by_task(own[n]).mean():.2f} | {checks[n]} | ' + ' | '.join(f'{v:.1f}' for v in r) + ' |')
    lines += ['', 'Domain columns: share of the test images of the domain given to the right task.', '', '## Runs', '',
              '| Run | ' + ' | '.join(cols) + ' | Check against the log |', '|---|' + '---|' * (len(cols) + 1)]
    lines += [f'| {n} | ' + ' | '.join(f'{r[c].mean():.2f}' for c in cols) + f' | {chk} |' for n, r, chk in rows]
    for c in cols:
        lines += ['', f'## Per domain: {c}', '', '| Run | ' + ' | '.join(names) + ' |', '|---|' + '---|' * T]
        lines += [f'| {n} | ' + ' | '.join(f'{v:.1f}' for v in r[c]) + ' |' for n, r, _ in rows]
    out = os.path.join(args.out, 'task_picker.md')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
