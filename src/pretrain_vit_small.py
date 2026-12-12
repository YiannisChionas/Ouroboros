#!/usr/bin/env python3
"""ViT-S/16 pretraining from scratch on iNat-500 (or any train.txt / test.txt list dataset), single GPU.

Clean single-token setup for the multi-domain CIL benchmark: one cls token, one head, DeiT-S recipe
(the recipe of the vit-orth A_convstem backbone, without the second token):
    AdamW, lr 5e-4 * batch / 512, weight decay 0.05, 5 warm-up epochs + cosine to 1e-5, 300 epochs,
    RandAugment m9, color jitter 0.3, random erasing 0.25, Mixup 0.8 / CutMix 1.0 (every batch),
    label smoothing 0.1, drop path 0.1, repeated augmentation x3, bf16 autocast.

Data: <data>/train.txt and <data>/test.txt with '<relative path> <class id>' per line (the iNat-500 layout).
Use a pre-resized copy (shorter side 256, src/resize_dataset.py): decoding full-size JPEGs is the bottleneck.
--num-classes N keeps the classes with id < N (default: all classes in train.txt).

Resumable: <output-dir>/checkpoint.pth is written at the end of every epoch, every --ckpt-minutes and on Ctrl+C;
re-running the same command continues from it (same sample order). The final weights (full model, head included)
go to <output-dir>/vit_small_final.pth. A copy of everything printed is appended to <output-dir>/log.txt.

Runs on Linux, WSL2 and native Windows (num_workers > 0 needs the __main__ guard below, which is there).

Usage:
    python src/pretrain_vit_small.py --data <inat500_256> --output-dir results/pretraining/vit_small_inat500
    python src/pretrain_vit_small.py ... --benchmark            # dataloader + GPU throughput, then exit
    python src/pretrain_vit_small.py ... --micro-batch 128      # if batch 256 does not fit (grad accumulation)
"""

import argparse
import math
import os
import random
import sys
import time

import numpy as np
import timm
import torch
from PIL import Image
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, Mixup, create_transform
from timm.loss import SoftTargetCrossEntropy
from timm.optim import create_optimizer_v2
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import transforms


class ListDataset(Dataset):
    """Images of a '<relative path> <class id>' list with class id < num_classes."""

    def __init__(self, root, list_file, num_classes, transform, max_per_class=None):
        self.samples, count = [], {}
        with open(os.path.join(root, list_file), encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                path, label = line.rsplit(maxsplit=1)
                y = int(label)
                if y < num_classes and (max_per_class is None or count.get(y, 0) < max_per_class):
                    self.samples.append((os.path.join(root, path), y))
                    count[y] = count.get(y, 0) + 1
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        with Image.open(path) as img:
            return self.transform(img.convert('RGB')), y


class RepeatAugSampler(Sampler):
    """DeiT repeated augmentation, single process: each epoch a permutation(seed + epoch) with every index repeated
    num_repeats times, truncated to len(dataset) rounded down to the global batch; `start` skips samples already
    seen when resuming mid-epoch."""

    def __init__(self, num_items, num_repeats, global_batch, seed):
        self.num_items, self.num_repeats, self.seed = num_items, num_repeats, seed
        self.num_samples = num_items // global_batch * global_batch
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = epoch, start

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        idx = torch.randperm(self.num_items, generator=g).repeat_interleave(self.num_repeats)
        return iter(idx[:self.num_samples][self.start:].tolist())

    def __len__(self):
        return self.num_samples - self.start


def train_transform():
    return create_transform(224, is_training=True, color_jitter=0.3, auto_augment='rand-m9-mstd0.5-inc1',
                            interpolation='bicubic', re_prob=0.25, re_mode='pixel', re_count=1)


def test_transform():
    return transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])


class Log:
    """print() that also appends to <output-dir>/log.txt."""

    def __init__(self, path):
        self.f = open(path, 'a', encoding='utf-8')

    def __call__(self, *a):
        msg = ' '.join(str(x) for x in a)
        print(msg, flush=True)
        self.f.write(msg + '\n'); self.f.flush()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    hit1 = hit5 = n = 0
    for images, y in loader:
        images, y = images.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(images)
        top5 = logits.float().topk(5, dim=1).indices
        hit1 += (top5[:, 0] == y).sum().item()
        hit5 += (top5 == y[:, None]).any(1).sum().item()
        n += y.numel()
    model.train()
    return 100.0 * hit1 / n, 100.0 * hit5 / n


def save_ckpt(path, model, optimizer, epoch, step, global_step):
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'epoch': epoch, 'step': step, 'global_step': global_step,
             'rng_torch': torch.get_rng_state(),
             'rng_cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
             'rng_numpy': np.random.get_state(), 'rng_python': random.getstate()}
    torch.save(state, path + '.tmp')
    os.replace(path + '.tmp', path)  # atomic, also on Windows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, help='folder with train.txt / test.txt (pre-resized copy)')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--num-classes', type=int, default=None, help='keep class ids < N (default: all)')
    p.add_argument('--arch', default='vit_small_patch16_224', help='timm model name, random init')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--batch-size', type=int, default=256, help='global batch')
    p.add_argument('--micro-batch', type=int, default=256, help='per forward pass (gradient accumulation)')
    p.add_argument('--lr', type=float, default=None, help='default 5e-4 * batch / 512')
    p.add_argument('--min-lr', type=float, default=1e-5)
    p.add_argument('--warmup-epochs', type=int, default=5)
    p.add_argument('--warmup-lr', type=float, default=1e-6)
    p.add_argument('--weight-decay', type=float, default=0.05)
    p.add_argument('--drop-path', type=float, default=0.1)
    p.add_argument('--repeats', type=int, default=3, help='repeated augmentation')
    p.add_argument('--num-workers', type=int, default=8)
    p.add_argument('--eval-every', type=int, default=10, help='epochs (and always at the last one)')
    p.add_argument('--ckpt-minutes', type=float, default=30)
    p.add_argument('--log-every', type=int, default=50, help='optimizer steps')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--benchmark', action='store_true', help='measure dataloader and training throughput, exit')
    p.add_argument('--max-steps', type=int, default=None, help='stop after N optimizer steps (smoke test)')
    p.add_argument('--max-per-class', type=int, default=None, help='images per class (smoke test only)')
    args = p.parse_args()

    assert args.batch_size % args.micro_batch == 0, '--batch-size must be a multiple of --micro-batch'
    accum = args.batch_size // args.micro_batch
    lr = args.lr or 5e-4 * args.batch_size / 512
    os.makedirs(args.output_dir, exist_ok=True)
    log = Log(os.path.join(args.output_dir, 'log.txt'))
    ckpt_path = os.path.join(args.output_dir, 'checkpoint.pth')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.num_classes is None:
        with open(os.path.join(args.data, 'train.txt'), encoding='utf-8') as f:
            args.num_classes = 1 + max(int(l.rsplit(maxsplit=1)[1]) for l in f if l.strip())
    log(f'torch {torch.__version__} timm {timm.__version__} device {device}'
        f'{" (" + torch.cuda.get_device_name() + ")" if device.type == "cuda" else ""}')
    log(f'args: {vars(args)}')

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    train_ds = ListDataset(args.data, 'train.txt', args.num_classes, train_transform(), args.max_per_class)
    val_ds = ListDataset(args.data, 'test.txt', args.num_classes, test_transform(), args.max_per_class)
    n_cls = len({y for _, y in train_ds.samples})
    assert n_cls == args.num_classes, f'{n_cls} classes in train.txt below {args.num_classes}'
    workers = dict(num_workers=args.num_workers, pin_memory=device.type == 'cuda',
                   persistent_workers=args.num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=args.micro_batch, shuffle=False, **workers)

    sampler = RepeatAugSampler(len(train_ds), args.repeats, args.batch_size, args.seed)
    steps_per_epoch = sampler.num_samples // args.batch_size
    train_loader = DataLoader(train_ds, batch_size=args.micro_batch, sampler=sampler, drop_last=True,
                              **workers, **({'prefetch_factor': 4} if args.num_workers > 0 else {}))
    log(f'train {len(train_ds)} images, test {len(val_ds)}, {args.num_classes} classes, '
        f'{steps_per_epoch} steps/epoch, global batch {args.batch_size} = {accum} x {args.micro_batch}, lr {lr:.2e}')

    model = timm.create_model(args.arch, pretrained=False, num_classes=args.num_classes,
                              drop_path_rate=args.drop_path).to(device)
    optimizer = create_optimizer_v2(model, 'adamw', lr=lr, weight_decay=args.weight_decay)
    scheduler = CosineLRScheduler(optimizer, t_initial=args.epochs * steps_per_epoch, lr_min=args.min_lr,
                                  warmup_t=args.warmup_epochs * steps_per_epoch, warmup_lr_init=args.warmup_lr,
                                  t_in_epochs=False)
    mixup = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0, switch_prob=0.5, mode='batch',
                  label_smoothing=0.1, num_classes=args.num_classes)
    criterion = SoftTargetCrossEntropy()

    if args.benchmark:
        def batches():  # restart the loader if it has fewer than 30 batches
            while True:
                yield from train_loader
        it, t0, n = batches(), None, 0
        for i in range(30):
            images, _ = next(it)
            if i == 5:
                t0 = time.time()
            if i >= 5:
                n += images.shape[0]
        log(f'[benchmark] dataloader alone: {n / (time.time() - t0):.0f} img/s ({args.num_workers} workers)')
        x = torch.randn(args.micro_batch, 3, 224, 224, device=device)
        y = torch.randint(0, args.num_classes, (args.micro_batch,), device=device)
        for i in range(13):
            if i == 3:
                torch.cuda.synchronize() if device.type == 'cuda' else None
                t0 = time.time()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss = torch.nn.functional.cross_entropy(model(x).float(), y)
            loss.backward(); optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        log(f'[benchmark] GPU training step alone: {10 * args.micro_batch / (time.time() - t0):.0f} img/s'
            + (f', peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB' if device.type == 'cuda' else ''))
        return

    start_epoch, start_step, global_step = 0, 0, 0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch, start_step, global_step = ckpt['epoch'], ckpt['step'], ckpt['global_step']
        torch.set_rng_state(ckpt['rng_torch'])
        if ckpt['rng_cuda'] is not None and device.type == 'cuda':
            torch.cuda.set_rng_state(ckpt['rng_cuda'])
        np.random.set_state(ckpt['rng_numpy']); random.setstate(ckpt['rng_python'])
        log(f'Resumed from {ckpt_path}: epoch {start_epoch}, step {start_step}/{steps_per_epoch}')
    if start_epoch >= args.epochs:
        log('Nothing to do: all epochs done.')
        return

    model.train()
    last_ckpt = time.time()
    epoch, step = start_epoch, start_step
    try:
        for epoch in range(start_epoch, args.epochs):
            sampler.set_epoch(epoch, start=start_step * args.batch_size)
            it = iter(train_loader)
            step = start_step
            scheduler.step_update(global_step)
            loss_sum, n_loss, data_time, t_log = 0.0, 0, 0.0, time.time()
            while step < steps_per_epoch:
                for _ in range(accum):
                    t0 = time.time()
                    images, targets = next(it)
                    data_time += time.time() - t0
                    images = images.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)
                    images, soft = mixup(images, targets)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                        logits = model(images)
                    loss = criterion(logits.float(), soft)
                    assert math.isfinite(loss.item()), f'non-finite loss at epoch {epoch} step {step}'
                    (loss / accum).backward()
                    loss_sum += loss.item(); n_loss += 1
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1; global_step += 1
                scheduler.step_update(global_step)

                if step % args.log_every == 0 or step == steps_per_epoch:
                    dt = time.time() - t_log
                    log(f'[ep {epoch} step {step}/{steps_per_epoch}] loss={loss_sum / n_loss:.4f} '
                        f'lr={optimizer.param_groups[0]["lr"]:.2e} {n_loss * args.micro_batch / dt:.0f} img/s '
                        f'data_wait={100 * data_time / dt:.0f}%')
                    loss_sum, n_loss, data_time, t_log = 0.0, 0, 0.0, time.time()

                if args.max_steps is not None and global_step >= args.max_steps:
                    top1, top5 = evaluate(model, val_loader, device)
                    log(f'[max-steps] test top-1 {top1:.2f} top-5 {top5:.2f}')
                    save_ckpt(ckpt_path, model, optimizer, epoch, step, global_step)
                    log('max-steps reached, checkpoint saved')
                    return
                if time.time() - last_ckpt > 60 * args.ckpt_minutes:
                    save_ckpt(ckpt_path, model, optimizer, epoch, step, global_step)
                    last_ckpt = time.time()
                    log(f'checkpoint: epoch {epoch} step {step}')

            start_step = 0
            save_ckpt(ckpt_path, model, optimizer, epoch + 1, 0, global_step)
            last_ckpt = time.time()
            if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
                top1, top5 = evaluate(model, val_loader, device)
                log(f'[ep {epoch} test] top-1 {top1:.2f} top-5 {top5:.2f}')
    except KeyboardInterrupt:
        save_ckpt(ckpt_path, model, optimizer, epoch, step, global_step)
        log(f'Interrupted: checkpoint saved at epoch {epoch} step {step}; re-run the same command to resume')
        sys.exit(1)

    torch.save(model.state_dict(), os.path.join(args.output_dir, 'vit_small_final.pth'))
    log('Saved final weights.')


if __name__ == '__main__':
    main()
