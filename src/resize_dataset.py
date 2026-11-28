#!/usr/bin/env python3
"""Resized copy of a `train.txt` / `test.txt` image dataset (shorter side -> --size, JPEG).

Used to make a fast local copy of iNat-500 for vit-orth pretraining: the full-resolution JPEG
decode is the bottleneck of the dataloader (4 CPUs per job). The list files are copied as is,
image paths keep their relative layout. Images whose shorter side is already <= --size are
re-encoded without resizing. Writes <dst>/.complete at the end; already written images are skipped
(resumable).

Usage (SLURM CPU job on the node whose local disk holds the copy):
  python resize_dataset.py --src /var/local/storage/$USER/inat500 --dst /var/local/storage/$USER/inat500_256
"""
import argparse
import os
import shutil
from multiprocessing import Pool

from PIL import Image

ARGS = None


def _init_worker(args):
    global ARGS
    ARGS = args


def resize_one(rel):
    src, dst = os.path.join(ARGS.src, rel), os.path.join(ARGS.dst, rel)
    if os.path.exists(dst):
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    img = Image.open(src)
    img.draft('RGB', (ARGS.size, ARGS.size))  # fast JPEG decode at reduced scale (never below size)
    img = img.convert('RGB')
    w, h = img.size
    s = ARGS.size / min(w, h)
    if s < 1:
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    tmp = dst + '.tmp'
    img.save(tmp, 'JPEG', quality=ARGS.quality)
    os.replace(tmp, dst)
    return 1


def main():
    global ARGS
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--dst', required=True)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--quality', type=int, default=90)
    p.add_argument('--workers', type=int, default=4)
    ARGS = p.parse_args()

    os.makedirs(ARGS.dst, exist_ok=True)
    rels = []
    for name in ('train.txt', 'test.txt', 'classes.txt'):
        if os.path.exists(os.path.join(ARGS.src, name)):
            shutil.copy(os.path.join(ARGS.src, name), os.path.join(ARGS.dst, name))
    for name in ('train.txt', 'test.txt'):
        with open(os.path.join(ARGS.src, name)) as f:
            rels += [line.split()[0] for line in f if line.strip()]
    print(f'{len(rels)} images -> {ARGS.dst} (shorter side {ARGS.size})', flush=True)

    done = 0
    with Pool(ARGS.workers, initializer=_init_worker, initargs=(ARGS,)) as pool:
        for i, n in enumerate(pool.imap_unordered(resize_one, rels, chunksize=64), 1):
            done += n
            if i % 20000 == 0:
                print(f'  {i}/{len(rels)} ({done} written)', flush=True)
    missing = [r for r in rels if not os.path.exists(os.path.join(ARGS.dst, r))]
    assert not missing, f'{len(missing)} images missing, e.g. {missing[:3]}'
    open(os.path.join(ARGS.dst, '.complete'), 'w').close()
    print(f'done: {done} written, {len(rels) - done} already there', flush=True)


if __name__ == '__main__':
    main()
