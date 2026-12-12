#!/usr/bin/env python3
"""Build the framework's list files for the multi-domain CIL benchmark (one task per domain subset).

Input: a root folder holding the domain subsets in the shared schema
    <root>/<Domain>_subset/{train,test}/<class>/<image>
Output (written into <root>):
    train.txt, test.txt   '<relative/path> <global class id>' per line (forward slashes), read by
                          src/datasets/base_dataset.get_data (the generic branch of get_dataset)
    classes.txt           '<global id> <domain>/<class>' per line
    domains.json          domain order, class names and global id range of each domain

Global class ids: domains in --domains order, classes sorted by name inside each domain, so domain d holds the ids
[10 d, 10 d + 10) and, with "increment": 10 and "class_order": [0..(10*n_domains - 1)] in the config, task d = domain d.

Checks (the build fails on any of them unless --no-strict):
  - every domain folder exists and has the same classes in train/ and test/
  - images per class: --train-per-class / --test-per-class (default 400 / 100)
  - no whitespace in any relative path (the loader splits lines on whitespace)
  - with --check-images: every image opens and has size --size x --size (reads headers only)

Usage (from the repository root, Linux / WSL2 / Windows):
    python data/multidomain_prep/build_lists.py --root data
    python data/multidomain_prep/build_lists.py --root data --check-images
"""

import argparse
import json
import sys
from pathlib import Path

IMG_EXT = {'.jpg', '.jpeg', '.png'}
DEFAULT_DOMAINS = [
    'HEST_subset', 'GalaxyZoo2_subset', 'Food101_subset', 'ChestXray14_subset', 'RESISC45_subset',
    'Fashion_subset', 'Fish_subset', 'PlantDisease_subset', 'GTSRB_subset', 'Buildings_subset',
]


def list_images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='folder that contains the <Domain>_subset folders')
    ap.add_argument('--domains', nargs='+', default=DEFAULT_DOMAINS, help='domain folders in task order')
    ap.add_argument('--train-per-class', type=int, default=400)
    ap.add_argument('--test-per-class', type=int, default=100)
    ap.add_argument('--check-images', action='store_true', help='open every image and check its size')
    ap.add_argument('--size', type=int, default=224, help='expected image side for --check-images')
    ap.add_argument('--no-strict', action='store_true', help='report problems but still write the lists')
    args = ap.parse_args()

    root = Path(args.root).resolve()
    errors, lines = [], {'train': [], 'test': []}
    classes, domains_meta, gid = [], [], 0

    for domain in args.domains:
        dom = root / domain
        if not (dom / 'train').is_dir() or not (dom / 'test').is_dir():
            errors.append(f'{domain}: missing train/ or test/ under {dom}')
            continue
        names = {s: sorted(d.name for d in (dom / s).iterdir() if d.is_dir()) for s in ('train', 'test')}
        if names['train'] != names['test']:
            errors.append(f'{domain}: train/test class folders differ: {names["train"]} vs {names["test"]}')
        first = gid
        for cname in names['train']:
            for split, expected in (('train', args.train_per_class), ('test', args.test_per_class)):
                folder = dom / split / cname
                imgs = list_images(folder) if folder.is_dir() else []
                if len(imgs) != expected:
                    errors.append(f'{domain}/{split}/{cname}: {len(imgs)} images, expected {expected}')
                for p in imgs:
                    rel = p.relative_to(root).as_posix()
                    if any(c.isspace() for c in rel):
                        errors.append(f'whitespace in path: {rel}')
                    lines[split].append(f'{rel} {gid}')
            classes.append(f'{gid} {domain}/{cname}')
            gid += 1
        domains_meta.append({'domain': domain, 'classes': names['train'], 'ids': [first, gid - 1]})
        print(f'{domain:22s} ids {first:3d}-{gid - 1:3d}  {len(names["train"])} classes')

    if args.check_images:
        from PIL import Image
        n_bad = 0
        for split in ('train', 'test'):
            for line in lines[split]:
                rel = line.rsplit(' ', 1)[0]
                try:
                    with Image.open(root / rel) as im:
                        if im.size != (args.size, args.size):
                            errors.append(f'{rel}: size {im.size}, expected {args.size}x{args.size}')
                except Exception as e:  # unreadable / truncated file
                    errors.append(f'{rel}: cannot open ({e})')
                    n_bad += 1
        print(f'checked {len(lines["train"]) + len(lines["test"])} images, {n_bad} unreadable')

    if errors:
        print(f'\n{len(errors)} problem(s):', file=sys.stderr)
        for e in errors[:50]:
            print('  ' + e, file=sys.stderr)
        if len(errors) > 50:
            print(f'  ... and {len(errors) - 50} more', file=sys.stderr)
        if not args.no_strict:
            print('Nothing written (use --no-strict to write anyway).', file=sys.stderr)
            sys.exit(1)

    for split in ('train', 'test'):
        (root / f'{split}.txt').write_text('\n'.join(lines[split]) + '\n', encoding='utf-8')
    (root / 'classes.txt').write_text('\n'.join(classes) + '\n', encoding='utf-8')
    (root / 'domains.json').write_text(json.dumps(domains_meta, indent=1) + '\n', encoding='utf-8')
    print(f'\nwrote {root / "train.txt"} ({len(lines["train"])}), {root / "test.txt"} ({len(lines["test"])}), '
          f'classes.txt ({gid}), domains.json')
    print(f'config: "data_path": "{root.as_posix()}", "increment": 10, "class_order": {list(range(gid))}')


if __name__ == '__main__':
    main()
