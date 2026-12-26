"""How different are the 4 tokens of ViT_Hydra4f after the pretraining? No training, one GPU, clean test images.

1. Distance per layer (iNat-500 test and multidomain10 test images). z_k = token k after a block (and after the final
   norm, which is what the heads read), every token centred over the images:
     distance      rms ||z_j(x) - z_k(x)|| on the same image / rms distance between two different images of one token
                   0 = copies, 1 = as far apart as two different images (sqrt(1 - normalised covariance))
     CKA           debiased linear CKA, 1 = same geometry (also under rotation), 0 = unrelated
     CKA in class  the same after removing the class means: what the tokens share beyond knowing the classes
   The tokens at the input carry no image information (they are parameters): only their cosine is given.
2. Do the heads fail on the same images? (iNat-500 test, softmax over the 500 classes). Notation of
   theory/lwf_hydra_theory.pdf: q_k, c, N, a, b, G, s, sigma, rho.
References:
   filters only  the single-token ViT-S given the 4 views: the distance made by the filters alone. That model never
                 saw filtered images, so this is a rough guide.
   two networks  the full token against the single-token ViT-S on the same image: two networks trained separately.
                 CKA only, their feature spaces are not aligned.

Usage (repo root):
    python src/analyze_hydra4f_tokens.py --inat <iNat-500_256> --multidomain data
Output: results/analysis/hydra4f_tokens/tokens.md and tokens.json
"""
import argparse
import json
import os
from itertools import combinations

import timm
import torch
import torch.nn.functional as F
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import DataLoader
from torchvision import transforms

from datasets.token_filters import FILTERS, token_view
from networks.vit_hydra_views import vit_hydra4_small_patch16_224
from pretrain_vit_orth import _hsic_u
from pretrain_vit_small import ListDataset, test_transform

K = len(FILTERS)
PAIRS = list(combinations(range(K), 2))


def token_layers(model, x, k):
    """The prefix token after every block and after the final norm -> [L + 1, B, D]. Works for both ViTs."""
    x = model.patch_embed(x)
    x = torch.cat([model.cls_token[k:k + 1].expand(x.shape[0], -1, -1), x], dim=1)
    x = model.norm_pre(model.pos_drop(x + model.pos_embed))
    out = []
    for block in model.blocks:
        x = block(x)
        out.append(x[:, 0])
    return torch.stack(out + [model.norm(x)[:, 0]])


@torch.no_grad()
def collect(hydra, single, dataset, per_class, args, device, heads):
    """Features of the first `per_class` images of every class [L + 1, K, N, D] for both models, their labels, and
    (heads=True) the softmaxes of the 4 heads on all images."""
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                        pin_memory=device.type == 'cuda')
    seen, zh, zs, ys, probs, labels = {}, [], [], [], [], []
    for images, y in loader:
        keep = []
        for c in y.tolist():
            seen[c] = seen.get(c, 0) + 1
            keep.append(seen[c] <= per_class)
        keep = torch.tensor(keep)
        images = images.to(device, non_blocking=True)
        # outside autocast, as in the pretraining: bf16 convolutions distort the colour and shape filters
        views = [token_view(images, k, training=False) for k in range(K)]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            layers = [token_layers(hydra, v, k) for k, v in enumerate(views)]
            if heads:
                probs.append(torch.stack([hydra.heads[k](z[-1]) for k, z in enumerate(layers)]).float().softmax(-1).cpu())
                labels.append(y)
            if keep.any():
                sel = keep.to(device)
                zh.append(torch.stack([z[:, sel] for z in layers], 1).float().cpu())
                zs.append(torch.stack([token_layers(single, v[sel], 0) for v in views], 1).float().cpu())
                ys.append(y[keep])
    return (torch.cat(zh, 2), torch.cat(zs, 2), torch.cat(ys),
            torch.cat(probs, 1) if heads else None, torch.cat(labels) if heads else None)


def centre(z, y=None):
    """Remove the mean over the images (y=None) or the mean of each class. float64."""
    z = z.double()
    if y is None:
        return z - z.mean(0)
    _, idx = y.unique(return_inverse=True)
    means = torch.zeros(int(idx.max()) + 1, z.shape[1], dtype=z.dtype, device=z.device).index_add_(0, idx, z)
    return z - (means / idx.bincount()[:, None])[idx]


def distance(a, b):
    """a, b centred. E||a(x) - b(x)||^2 over the mean of E||a(x) - a(x')||^2 and E||b(x) - b(x')||^2, square root."""
    return ((a - b).pow(2).sum() / (a.pow(2).sum() + b.pow(2).sum())).sqrt().item()


def cka(a, b):
    return (_hsic_u(a, b) / (_hsic_u(a, a) * _hsic_u(b, b)).sqrt()).item()


def compare(zh, zs, y, device):
    """Per layer: the three metrics for every pair of tokens, for both models, and full token vs single model."""
    # float64 on the CPU for MPS, which has none
    dev, rows = (device if device.type == 'cuda' else torch.device('cpu')), []
    y = y.to(dev)
    for l in range(zh.shape[0]):
        row = {}
        cent = {}
        for name, z in (('hydra', zh[l]), ('filters only', zs[l])):
            al = [centre(z[k].to(dev)) for k in range(K)]
            cl = [centre(z[k].to(dev), y) for k in range(K)]
            cent[name] = al, cl
            row[name] = {'distance': [distance(al[i], al[j]) for i, j in PAIRS],
                         'cka': [cka(al[i], al[j]) for i, j in PAIRS],
                         'cka in class': [cka(cl[i], cl[j]) for i, j in PAIRS]}
        row['two networks'] = {'cka': cka(cent['hydra'][0][0], cent['filters only'][0][0]),
                               'cka in class': cka(cent['hydra'][1][0], cent['filters only'][1][0])}
        rows.append(row)
    return rows


def margins(p, y):
    """m(f) = f[y] - max_{j != y} f[j], and the strongest wrong class. p [N, C]."""
    true = p.gather(1, y[:, None]).squeeze(1)
    top, j = p.scatter(1, y[:, None], -1).max(1)
    return true - top, j


def head_stats(probs, y):
    """probs [K, N, C]. The quantities of the theory, over the images."""
    probs = probs.double()
    F_ = probs.mean(0)
    m = torch.stack([margins(p, y)[0] for p in probs])          # [K, N]
    wrong = torch.stack([margins(p, y)[1] for p in probs])
    mF, jF = margins(F_, y)
    # top-1 as in the pretraining log; margin > 0 would count the ties of the bf16 logits as wrong
    ok, okF = probs.topk(5).indices[..., 0] == y, F_.topk(5).indices[..., 0] == y
    q = ok.double().mean(1)
    both = lambda a, b: (a & b).double().mean().item()
    N = ok.sum(0)
    G = mF - m.mean(0)
    r = probs.gather(2, y[None, :, None].expand(K, -1, 1)).squeeze(2) - probs.gather(2, jF[None, :, None].expand(K, -1, 1)).squeeze(2)
    cov = torch.cov(r, correction=0)
    off = cov.sum() - cov.trace()
    mixed = (N > 0) & (N < K)
    return {
        'q': q.tolist(), 'q average': okF.double().mean().item(), 'q mean': q.mean().item(),
        'c': (sum(2 * both(ok[i], ok[j]) for i, j in PAIRS) / ((K - 1) * q.sum())).item(),
        'at least one': (N > 0).double().mean().item(),
        'N': [(N == n).double().mean().item() for n in range(K + 1)],
        'average correct given N': [okF[N == n].double().mean().item() if (N == n).any() else None for n in range(K + 1)],
        'a': m[:, mixed][ok[:, mixed]].mean().item(), 'b': -m[:, mixed][~ok[:, mixed]].mean().item(),
        'G': G.mean().item(), 's': mF.mean().item(), 'mean margin of the heads': m.mean().item(),
        'sigma': (cov.trace() / K).sqrt().item(), 'rho': (off / ((K - 1) * cov.trace())).item(),
        'pairs': [{'both wrong': both(~ok[i], ~ok[j]), 'if independent': ((1 - q[i]) * (1 - q[j])).item(),
                   'same wrong class': (wrong[i] == wrong[j])[~ok[i] & ~ok[j]].double().mean().item()} for i, j in PAIRS],
    }


def table(header, rows):
    return ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)] + ['| ' + ' | '.join(r) + ' |' for r in rows]


def report(res):
    pair_names = [f'{FILTERS[i]}–{FILTERS[j]}' for i, j in PAIRS]
    out = ['# Tokens of ViT_Hydra4f: distance per layer and errors of the heads', '',
           'Generated by `src/analyze_hydra4f_tokens.py` (definitions at the top of the script). '
           'Reference columns: "filters only" = single-token ViT-S given the 4 views, mean of the pairs; '
           '"two networks" = full token vs the single-token ViT-S.', '',
           '## Input tokens (parameters, before any layer): cosine', '',
           *table(pair_names + ['mean'], [[f'{v:.3f}' for v in res['input cosine'] + [sum(res['input cosine']) / len(PAIRS)]]])]
    for name, data in res['images'].items():
        for metric, note in (('distance', '0 = copies, 1 = as far as two different images'),
                             ('cka', '1 = same geometry'), ('cka in class', '1 = same geometry, class means removed')):
            rows = []
            for l, row in enumerate(data['layers']):
                h, s = row['hydra'][metric], row['filters only'][metric]
                rows.append([str(l + 1) if l < len(data['layers']) - 1 else 'final norm'] + [f'{v:.3f}' for v in h]
                            + [f'**{sum(h) / len(h):.3f}**', f'{sum(s) / len(s):.3f}']
                            + ([f"{row['two networks'][metric]:.3f}"] if metric != 'distance' else []))
            head = ['After block'] + pair_names + ['mean', 'filters only'] + (['two networks'] if metric != 'distance' else [])
            out += ['', f'## {name}: {metric} ({note}; {data["n"]} images)', '', *table(head, rows)]
    e = res['heads']
    pc = lambda v: '–' if v is None else f'{100 * v:.2f}%'
    out += ['', f'## Heads on iNat-500 test ({res["n heads"]} images)', '',
            *table(list(FILTERS) + ['average of the softmaxes', 'mean of the heads (q̄)', 'at least one head correct'],
                   [[pc(v) for v in e['q'] + [e['q average'], e['q mean'], e['at least one']]]]), '',
            *table(['Correct heads N'] + [str(n) for n in range(K + 1)],
                   [['Share of the images'] + [pc(v) for v in e['N']],
                    ['Average is correct'] + [pc(v) for v in e['average correct given N']]]), '',
            *table(['Pair', 'Both wrong', 'If independent', 'Same strongest wrong class, when both wrong'],
                   [[n, pc(p['both wrong']), pc(p['if independent']), pc(p['same wrong class'])] for n, p in zip(pair_names, e['pairs'])]), '',
            *table(['c', 'a', 'b', 'G', 'mean margin of the heads', 's', 'sigma', 'rho'],
                   [[f'{e[k]:.3f}' for k in ('c', 'a', 'b', 'G', 'mean margin of the heads', 's', 'sigma', 'rho')]]), '',
            'c: chance that another head is also correct when one is (copies 1, independent about q̄). a / b: mean margin of '
            'the correct / wrong heads on images where some heads are correct and some are not.', '']
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', default='results/pretraining/ViT_Hydra4f_iNat500/vit_hydra4f_final.pth')
    ap.add_argument('--single', default='hf-hub:YiannisChionas/vit_small_patch16_224.inat500')
    ap.add_argument('--inat', required=True, help='iNat-500 folder used for the pretraining (test.txt)')
    ap.add_argument('--multidomain', default='data', help='multidomain10 folder (test.txt)')
    ap.add_argument('--per-class', type=int, default=20, help='iNat-500 images per class for the distances')
    ap.add_argument('--batch-size', type=int, default=256)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--out', default='results/analysis/hydra4f_tokens')
    args = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    weights = torch.load(args.weights, map_location='cpu')
    hydra = vit_hydra4_small_patch16_224(num_classes=weights['heads.0.weight'].shape[0])
    hydra.load_state_dict(weights)
    hydra = hydra.to(device).eval()
    single = timm.create_model(args.single, pretrained=True, num_classes=0).to(device).eval()

    cil_test = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(),   # as in the CIL configs
                                   transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)])
    tok = F.normalize(hydra.cls_token[:, 0].detach().cpu(), dim=1)
    res = {'input cosine': [(tok[i] @ tok[j]).item() for i, j in PAIRS], 'images': {}}
    for name, root, tf, per_class, heads in (('iNat-500 test', args.inat, test_transform(), args.per_class, True),
                                             ('multidomain10 test', args.multidomain, cil_test, 10 ** 9, False)):
        ds = ListDataset(root, 'test.txt', 10 ** 9, tf)
        zh, zs, y, probs, labels = collect(hydra, single, ds, per_class, args, device, heads)
        res['images'][name] = {'n': len(y), 'layers': compare(zh, zs, y, device)}
        if heads:
            res['heads'], res['n heads'] = head_stats(probs, labels), len(labels)
        print(f'{name}: {len(ds)} images done', flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'tokens.json'), 'w') as f:
        json.dump(res, f, indent=1)
    text = report(res)
    with open(os.path.join(args.out, 'tokens.md'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)


if __name__ == '__main__':
    main()
