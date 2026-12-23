#!/usr/bin/env python3
"""ViT_Hydra4f_iNat500: ViT-S/16 with 4 tokens, one fixed image filter each, from scratch on iNat-500, single GPU.

Filters: datasets/token_filters.py (full / colour / shape / texture), applied to the batch before the model.
Model: networks/vit_hydra_views.py (shared backbone, 4 tokens, one head each).
Every step trains all 4 tokens on the same augmented and mixed batch, each through its own filter; the loss is the
plain mean of the 4 cross-entropies with the ground truth (equal weights, no teachers). Everything else (data,
sampler, DeiT-S recipe, checkpoint / resume, log) is that of pretrain_vit_small.py, so the full token compares with
that run. The 4 views run one after the other (backward after each), so the memory is that of the single-token run
and the time about 4x.

Eval: top-1 / top-5 of every head on its own view, and of the average of the 4 softmaxes.
Final weights: <output-dir>/vit_hydra4f_final.pth.

Usage:
    python src/pretrain_vit_hydra4f.py --data <inat500_256> --output-dir results/pretraining/ViT_Hydra4f_iNat500
    python src/pretrain_vit_hydra4f.py ... --benchmark            # dataloader + GPU throughput, then exit
    python src/pretrain_vit_hydra4f.py ... --micro-batch 128      # if batch 256 does not fit (grad accumulation)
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
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.optim import create_optimizer_v2
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader

from datasets.token_filters import FILTERS, token_view
from networks.vit_hydra_views import vit_hydra4_small_patch16_224
from pretrain_vit_small import ListDataset, Log, RepeatAugSampler, save_ckpt, test_transform, train_transform


@torch.no_grad()
def evaluate(model, loader, device):
    """{head name: (top-1, top-5)} for the 4 heads and 'average' (mean of their softmaxes)."""
    model.eval()
    names = list(FILTERS) + ['average']
    hits, n = torch.zeros(len(names), 2, dtype=torch.long, device=device), 0
    for images, y in loader:
        images, y = images.to(device, non_blocking=True), y.to(device, non_blocking=True)
        views = [token_view(images, k, training=False) for k in range(len(FILTERS))]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(views)
        prob = logits.float().softmax(-1)
        prob = torch.cat([prob, prob.mean(1, keepdim=True)], dim=1)
        ok = prob.topk(min(5, prob.shape[-1]), dim=-1).indices == y[:, None, None]
        hits += torch.stack([ok[..., 0].sum(0), ok.any(-1).sum(0)], dim=1)
        n += y.numel()
    model.train()
    return {name: (100.0 * a / n, 100.0 * b / n) for name, (a, b) in zip(names, hits.tolist())}


def fmt(res):
    return ' | '.join(f'{name} {t1:.2f} / {t5:.2f}' for name, (t1, t5) in res.items())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, help='folder with train.txt / test.txt (pre-resized copy)')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--num-classes', type=int, default=None, help='keep class ids < N (default: all)')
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

    model = vit_hydra4_small_patch16_224(num_classes=args.num_classes, drop_path_rate=args.drop_path).to(device)
    K = len(FILTERS)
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
            for k in range(K):
                view = token_view(x, k, training=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    logits = model.forward_view(view, k)
                torch.nn.functional.cross_entropy(logits.float(), y).backward()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        log(f'[benchmark] GPU training step alone (all 4 views): {10 * args.micro_batch / (time.time() - t0):.0f} img/s'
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
            loss_sum, n_loss, data_time, t_log = [0.0] * K, 0, 0.0, time.time()
            while step < steps_per_epoch:
                for _ in range(accum):
                    t0 = time.time()
                    images, targets = next(it)
                    data_time += time.time() - t0
                    images = images.to(device, non_blocking=True)
                    targets = targets.to(device, non_blocking=True)
                    images, soft = mixup(images, targets)
                    for k in range(K):
                        view = token_view(images, k, training=True)
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                            logits = model.forward_view(view, k)
                        loss = criterion(logits.float(), soft)
                        assert math.isfinite(loss.item()), f'non-finite {FILTERS[k]} loss, epoch {epoch} step {step}'
                        (loss / (K * accum)).backward()
                        loss_sum[k] += loss.item()
                    n_loss += 1
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1; global_step += 1
                scheduler.step_update(global_step)

                if step % args.log_every == 0 or step == steps_per_epoch:
                    dt = time.time() - t_log
                    log(f'[ep {epoch} step {step}/{steps_per_epoch}] loss '
                        + ' '.join(f'{f}={l / n_loss:.4f}' for f, l in zip(FILTERS, loss_sum)) +
                        f' '
                        f'lr={optimizer.param_groups[0]["lr"]:.2e} {n_loss * args.micro_batch / dt:.0f} img/s '
                        f'data_wait={100 * data_time / dt:.0f}%')
                    loss_sum, n_loss, data_time, t_log = [0.0] * K, 0, 0.0, time.time()

                if args.max_steps is not None and global_step >= args.max_steps:
                    log(f'[max-steps] test top-1 / top-5: {fmt(evaluate(model, val_loader, device))}')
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
                log(f'[ep {epoch} test] top-1 / top-5: {fmt(evaluate(model, val_loader, device))}')
    except KeyboardInterrupt:
        save_ckpt(ckpt_path, model, optimizer, epoch, step, global_step)
        log(f'Interrupted: checkpoint saved at epoch {epoch} step {step}; re-run the same command to resume')
        sys.exit(1)

    torch.save(model.state_dict(), os.path.join(args.output_dir, 'vit_hydra4f_final.pth'))
    log('Saved final weights.')


if __name__ == '__main__':
    main()
