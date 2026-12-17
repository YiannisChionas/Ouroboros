"""Exact and near-duplicate check for one domain subset (<subset>/{train,test}/<class>/*).

Exact duplicates: MD5 of the file bytes. The subsets are written by a deterministic resize + JPEG encode, so two
identical source images give identical output files.
Near duplicates: 64-bit perceptual hash (pHash: 32x32 grayscale, 2-D DCT, top-left 8x8 block vs its median). Each
image is also hashed horizontally flipped; two images are near duplicates when the smallest Hamming distance between
their hashes (as-is or one of them flipped) is <= --max-dist (default 6 of 64 bits).

Every duplicate pair is classified:
  cross-split  same class, one image in train and one in test  -> train/test leakage
  cross-class  different classes                             -> label noise / ambiguous image
  same-split   same class, same split                        -> wasted sample, harmless for evaluation

Usage:
    python data/multidomain_prep/check_duplicates.py data/Fish_subset [--max-dist 6] [--out dup_report.csv]

Prints the counts per kind and per class and writes every pair to the CSV (default <subset>/duplicates.csv).
Exit code 1 if any cross-split or cross-class pair is found. Needs only numpy and Pillow.
"""
import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {'.jpg', '.jpeg', '.png'}
N = 32  # pHash input size
D = np.cos(np.pi * (2 * np.arange(N)[None, :] + 1) * np.arange(N)[:, None] / (2 * N))  # DCT-II basis (unscaled)


def phash_bits(gray):
    coeffs = D @ gray @ D.T
    block = coeffs[:8, :8].ravel()
    return block > np.median(block[1:])  # median without the DC term, as in the usual pHash


def pack(bits):
    return int(np.packbits(bits.astype(np.uint8)).view('>u8')[0])


def hashes(path):
    img = Image.open(path).convert('L').resize((N, N), Image.LANCZOS)
    g = np.asarray(img, dtype=np.float64)
    return pack(phash_bits(g)), pack(phash_bits(g[:, ::-1]))


def popcount(x):
    x = x.copy()
    count = np.zeros(x.shape, dtype=np.uint8)
    while np.any(x):
        count += (x & np.uint64(1)).astype(np.uint8)
        x >>= np.uint64(1)
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('subset', type=Path)
    ap.add_argument('--max-dist', type=int, default=6)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()

    files = sorted(p for split in ('train', 'test') for p in (args.subset / split).glob('*/*')
                   if p.suffix.lower() in IMG_EXT)
    if not files:
        sys.exit(f'no images under {args.subset}/{{train,test}}/<class>/')
    meta = [(p.parent.parent.name, p.parent.name) for p in files]  # (split, class)
    print(f'{len(files)} images, {len(set(c for _, c in meta))} classes')

    md5 = [hashlib.md5(p.read_bytes()).hexdigest() for p in files]
    ph, ph_flip = map(np.array, zip(*(hashes(p) for p in files)))
    ph, ph_flip = ph.astype(np.uint64), ph_flip.astype(np.uint64)

    pairs = []  # (i, j, kind_of_match, distance)
    groups = {}
    for i, h in enumerate(md5):
        groups.setdefault(h, []).append(i)
    exact = set()
    for idx in groups.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                pairs.append((idx[a], idx[b], 'exact', 0))
                exact.add((idx[a], idx[b]))

    for i in range(len(files) - 1):
        rest = slice(i + 1, None)
        dist = np.minimum(popcount(ph[i] ^ ph[rest]), popcount(ph[i] ^ ph_flip[rest]))
        for k in np.nonzero(dist <= args.max_dist)[0]:
            j = i + 1 + int(k)
            if (i, j) not in exact:
                pairs.append((i, j, 'near', int(dist[k])))

    def kind(i, j):
        (si, ci), (sj, cj) = meta[i], meta[j]
        if ci != cj:
            return 'cross-class'
        return 'cross-split' if si != sj else 'same-split'

    rows = [(kind(i, j), m, d, str(files[i]), str(files[j])) for i, j, m, d in pairs]
    out = args.out or args.subset / 'duplicates.csv'
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['kind', 'match', 'hamming', 'image_a', 'image_b'])
        w.writerows(sorted(rows))

    print(f'\npairs (exact = identical bytes, near = pHash Hamming <= {args.max_dist}):')
    for k in ('cross-split', 'cross-class', 'same-split'):
        c = Counter(m for kk, m, *_ in rows if kk == k)
        print(f'  {k:12s} exact {c["exact"]:5d}   near {c["near"]:5d}')
    per_class = Counter()
    for (i, j, *_), (k, *_) in zip(pairs, rows):
        if k == 'cross-split':
            per_class[meta[i][1]] += 1
        elif k == 'cross-class':
            per_class[f'{meta[i][1]} <-> {meta[j][1]}'] += 1
    if per_class:
        print('\nleaking / mixed pairs by class:')
        for name, c in per_class.most_common():
            print(f'  {name:40s} {c}')
    print(f'\nall pairs written to {out}')
    sys.exit(1 if per_class else 0)


if __name__ == '__main__':
    main()
