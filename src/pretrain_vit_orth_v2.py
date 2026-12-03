#!/usr/bin/env python3
"""vit-orth v2 pretraining: the two tokens must attend to different patches (attention overlap constraint).

Same model, data, recipe and resume logic as pretrain_vit_orth.py (ViT-S conv stem, 1 cls + 1 dist token, both
trained on ground truth, 200 mammal classes of iNat-500), but the constraint is on WHERE the tokens look instead
of on the correlation of their features (g, which held only under the training augmentations):

    min  CE(cls) + CE(dist)
    s.t. o = mean over the blocks in --attn-blocks of
             sum_p min(a_cls[p], a_dist[p])                       <= eps_attn
         a_k = attention of prefix token k over the 196 patch tokens in that block, averaged over the heads and
               renormalised over the patches (attention to the prefix tokens left out); o in [0, 1], 1 = same map

The attention rows of the two prefix tokens are recomputed from the block's attention input (forward pre-hook),
so the gradient flows through the same qkv weights as the actual forward. o is computed on every micro-batch
(clean and Mixup/CutMix: it needs no labels).

Modes (--mode):
    none        CE only, o measured (baseline of the same length)
    penalty     CE + w_attn * o
    lagrangian  CE + mu * o + rho/2 relu(o - eps_attn)^2, dual ascent once per epoch on the epoch mean of o:
                mu <- clip(mu + dual_lr * (lr_t / lr_max) * (mean o - eps_attn), 0, mu_max)
The constraint term is off for the first --constraint-warmup epochs.

Evaluation (every --eval-every epochs and at the end, clean test images, model in eval mode): everything of
pretrain_vit_orth.evaluate (top-1 per head and concat, g = within-class CKA, ...) + the overlap o per block (all
12 blocks) and on the constrained blocks; SimpleCIL on classes 200-499 at the end.
--eval-only loads <output-dir>/checkpoint.pth (also a pretrain_vit_orth.py checkpoint) and only evaluates.
"""

import argparse
import os
import random
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from timm.data import Mixup
from timm.data.mixup import mixup_target
from timm.loss import SoftTargetCrossEntropy
from timm.optim import create_optimizer_v2
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from pretrain_vit_orth import (ARCHS, ListDataset, train_transform, test_transform, evaluate, simplecil, fmt,
                               save_ckpt)
from pretrain_vit_hydra_full import RepeatAugSampler

STOP = {'flag': False}


def _on_sigusr1(signum, frame):
    STOP['flag'] = True


# ----------------------------------------------------------------------------
# Attention of the prefix tokens
# ----------------------------------------------------------------------------

class PrefixAttention:
    """Captures the attention input of the given blocks (forward pre-hook on blk.attn) and recomputes the
    attention rows of the prefix tokens: maps(i) -> [B, P, num_patches] (heads averaged, renormalised over the
    patches)."""

    def __init__(self, model, blocks):
        self.model, self.blocks, self.x = model, list(blocks), {}
        self.P = model.num_prefix_tokens
        self.handles = [model.blocks[i].attn.register_forward_pre_hook(self._hook(i)) for i in self.blocks]

    def _hook(self, i):
        def fn(module, args):
            self.x[i] = args[0]
        return fn

    def maps(self, i):
        attn, x, P = self.model.blocks[i].attn, self.x[i], self.P
        B, N, _ = x.shape
        qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
        q, k = attn.q_norm(qkv[0]), attn.k_norm(qkv[1])
        a = ((q[:, :, :P] * attn.scale) @ k.transpose(-2, -1)).float().softmax(-1)   # [B, H, P, N]
        a = a[..., P:]
        a = a / a.sum(-1, keepdim=True)
        return a.mean(1)                                                              # [B, P, N - P]

    def overlap(self, i):
        """[B] sum_p min(a_cls, a_dist) in block i."""
        a = self.maps(i)
        return torch.minimum(a[:, 0], a[:, 1]).sum(-1)

    def clear(self):
        self.x = {}

    def remove(self):
        for h in self.handles:
            h.remove()


@torch.no_grad()
def eval_overlap(model, loader, device, amp_dtype, constrained_blocks):
    """Mean overlap per block (all blocks) on clean images, model in eval mode."""
    was_training = model.training
    model.eval()
    probe = PrefixAttention(model, range(len(model.blocks)))
    L = len(model.blocks)
    sums, ent, n = torch.zeros(L), torch.zeros(L, 2), 0
    for images, _ in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == 'cuda'):
            model.forward_tokens(images.to(device, non_blocking=True))
            for i in probe.blocks:
                a = probe.maps(i)                                          # [B, P, num_patches]
                sums[i] += torch.minimum(a[:, 0], a[:, 1]).sum(-1).sum().item()
                h = -(a * a.clamp_min(1e-12).log()).sum(-1) / np.log(a.shape[-1])   # [B, P], 1 = uniform
                ent[i] += h[:, :2].sum(0).cpu()
        n += images.shape[0]
        probe.clear()
    probe.remove()
    model.train(was_training)
    per_block, ent = sums / n, ent / n
    out = {f'o_b{i}': v for i, v in enumerate(per_block.tolist())}
    out['o_constrained'] = per_block[list(constrained_blocks)].mean().item()
    # normalised entropy of each token's map (1 = uniform over the patches): a high overlap of two near-uniform
    # maps means "both look everywhere", not "both look at the same place"
    out.update({f'h_cls_b{i}': ent[i, 0].item() for i in range(L)})
    out.update({f'h_dist_b{i}': ent[i, 1].item() for i in range(L)})
    return out


def run_eval(tag, model, val_loader, args, device, amp_dtype, with_simplecil=False):
    acc, div = evaluate(model, val_loader, device, amp_dtype)
    print(f'[{tag} val] {fmt(acc)}', flush=True)
    print(f'[{tag} div] {fmt(div)}', flush=True)
    print(f'[{tag} attn] {fmt(eval_overlap(model, val_loader, device, amp_dtype, args.attn_blocks))}', flush=True)
    if with_simplecil:
        sc = simplecil(model, args.data, args.num_classes, args.simplecil_hi, args.micro_batch,
                       args.num_workers, device, amp_dtype)
        print(f'[{tag} simplecil {args.num_classes}-{args.simplecil_hi - 1}] {fmt(sc)}', flush=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',          default=f'/var/local/storage/{os.environ.get("USER", "")}/inat500_256')
    p.add_argument('--num-classes',   type=int,   default=200, help='class_id < num_classes are pretrained on')
    p.add_argument('--simplecil-hi',  type=int,   default=500, help='SimpleCIL on classes [num_classes, hi)')
    p.add_argument('--output-dir',    required=True)
    p.add_argument('--mode',          required=True, choices=['none', 'penalty', 'lagrangian'])
    p.add_argument('--arch',          default='vit_s_convstem', choices=list(ARCHS))
    # constraint
    p.add_argument('--attn-blocks',   type=int, nargs='+', default=[8, 9, 10, 11], help='constrained blocks')
    p.add_argument('--eps-attn',      type=float, default=None, help='bound on the overlap o (lagrangian)')
    p.add_argument('--w-attn',        type=float, default=1.0, help='penalty mode')
    p.add_argument('--dual-lr',       type=float, default=10.0)
    p.add_argument('--rho',           type=float, default=10.0)
    p.add_argument('--mu-max',        type=float, default=100.0, help='safety bound; reaching it = constraint failed')
    p.add_argument('--constraint-warmup', type=int, default=3, help='epochs with the constraint term off')
    p.add_argument('--mix-prob',      type=float, default=0.5, help='probability of Mixup/CutMix per batch')
    # recipe (as pretrain_vit_orth.py)
    p.add_argument('--w-ce',          type=float, default=0.5, help='weight of each head CE')
    p.add_argument('--epochs',        type=int,   default=300, help='total epochs (defines the LR schedule)')
    p.add_argument('--batch-size',    type=int,   default=256, help='global batch (grad accumulation)')
    p.add_argument('--micro-batch',   type=int,   default=256)
    p.add_argument('--lr',            type=float, default=None, help='default: 5e-4 * batch / 512 (DeiT)')
    p.add_argument('--min-lr',        type=float, default=1e-5)
    p.add_argument('--warmup-epochs', type=int,   default=5)
    p.add_argument('--warmup-lr',     type=float, default=1e-6)
    p.add_argument('--weight-decay',  type=float, default=0.05)
    p.add_argument('--drop-path',     type=float, default=0.1)
    p.add_argument('--repeats',       type=int,   default=3, help='repeated augmentation')
    p.add_argument('--num-workers',   type=int,   default=3)
    p.add_argument('--eval-every',    type=int,   default=10, help='epochs (always at the last epoch)')
    p.add_argument('--ckpt-minutes',  type=float, default=30)
    p.add_argument('--log-every',     type=int,   default=20, help='optimizer steps')
    p.add_argument('--max-steps',     type=int,   default=None, help='stop after this many optimizer steps (smoke test)')
    p.add_argument('--max-per-class', type=int,   default=None, help='images per class (local smoke tests only)')
    p.add_argument('--seed',          type=int,   default=0)
    p.add_argument('--resume',        action='store_true')
    p.add_argument('--eval-only',     action='store_true', help='load checkpoint, evaluate + SimpleCIL, exit')
    args = p.parse_args()

    assert args.batch_size % args.micro_batch == 0
    accum = args.batch_size // args.micro_batch
    lr = args.lr or 5e-4 * args.batch_size / 512
    assert args.mode != 'lagrangian' or args.eps_attn is not None, '--eps-attn is required for lagrangian'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = torch.bfloat16
    ckpt_path = os.path.join(args.output_dir, 'checkpoint.pth')
    signal.signal(signal.SIGUSR1, _on_sigusr1)

    print(f'torch {torch.__version__}  device {device}'
          f'{" (" + torch.cuda.get_device_name() + ")" if device.type == "cuda" else ""}', flush=True)
    print(f'args: {vars(args)}', flush=True)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    def subset(ds):
        if args.max_per_class:
            count, keep = {}, []
            for s in ds.samples:
                if count.get(s[1], 0) < args.max_per_class:
                    keep.append(s); count[s[1]] = count.get(s[1], 0) + 1
            ds.samples = keep
        return ds

    val_ds = subset(ListDataset(args.data, 'test.txt', 0, args.num_classes, test_transform()))
    val_loader = DataLoader(val_ds, batch_size=args.micro_batch, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)
    model = ARCHS[args.arch](num_classes=args.num_classes, drop_path_rate=args.drop_path).to(device)

    if args.eval_only:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        print(f'Loaded {ckpt_path} (epoch {ckpt["epoch"]})', flush=True)
        run_eval(f'ep {ckpt["epoch"] - 1}', model, val_loader, args, device, amp_dtype, with_simplecil=True)
        return

    os.makedirs(args.output_dir, exist_ok=True)
    train_ds = subset(ListDataset(args.data, 'train.txt', 0, args.num_classes, train_transform()))
    print(f'train {len(train_ds)} images, test {len(val_ds)} images, lr {lr:.2e}, '
          f'global batch {args.batch_size} = {accum} x {args.micro_batch}, eps_attn {args.eps_attn}, '
          f'blocks {args.attn_blocks}', flush=True)

    optimizer = create_optimizer_v2(model, 'adamw', lr=lr, weight_decay=args.weight_decay)
    sampler = RepeatAugSampler(len(train_ds), args.repeats, args.batch_size, args.seed)
    steps_per_epoch = sampler.num_samples // args.batch_size
    scheduler = CosineLRScheduler(
        optimizer, t_initial=args.epochs * steps_per_epoch, lr_min=args.min_lr,
        warmup_t=args.warmup_epochs * steps_per_epoch, warmup_lr_init=args.warmup_lr, t_in_epochs=False)
    mixup = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0, switch_prob=0.5, mode='batch',
                  label_smoothing=0.1, num_classes=args.num_classes)
    soft_ce = SoftTargetCrossEntropy()
    probe = PrefixAttention(model, args.attn_blocks)

    extra = {'mu_attn': 0.0, 'sum_attn': 0.0, 'n_attn': 0}
    start_epoch, start_step, global_step = 0, 0, 0
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch, start_step, global_step = ckpt['epoch'], ckpt['step'], ckpt['global_step']
        extra = ckpt['extra']
        torch.set_rng_state(ckpt['rng_torch'])
        if ckpt['rng_cuda'] is not None and device.type == 'cuda':
            torch.cuda.set_rng_state(ckpt['rng_cuda'])
        np.random.set_state(ckpt['rng_numpy'])
        random.setstate(ckpt['rng_python'])
        print(f'Resumed: epoch {start_epoch}, step {start_step}/{steps_per_epoch}, global step {global_step}, '
              f'mu_attn {extra["mu_attn"]:.4f}', flush=True)

    if start_epoch >= args.epochs:
        print('Nothing to do: target epochs already reached.', flush=True)
        return
    print(f'Training epochs {start_epoch}->{args.epochs - 1}, {steps_per_epoch} steps/epoch, mode {args.mode}',
          flush=True)

    def checkpoint(epoch, step):
        save_ckpt(ckpt_path, model, optimizer, epoch, step, global_step, extra)

    model.train()
    last_ckpt = time.time()

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch, start=start_step * args.batch_size)
        loader = DataLoader(train_ds, batch_size=args.micro_batch, sampler=sampler,
                            num_workers=args.num_workers, pin_memory=True, drop_last=True)
        it = iter(loader)
        step = start_step
        scheduler.step_update(global_step)
        constrained = args.mode != 'none' and epoch >= args.constraint_warmup
        meter = torch.zeros(3)  # ce_cls, ce_dist, o
        n_meter, data_time, t_log = 0, 0.0, time.time()

        while step < steps_per_epoch:
            for _ in range(accum):
                t0 = time.time()
                images, targets = next(it)
                data_time += time.time() - t0
                images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
                targets = targets.to(device, non_blocking=True)
                if np.random.rand() >= args.mix_prob:
                    soft_targets = mixup_target(targets, args.num_classes, lam=1.0, smoothing=0.1)
                else:
                    images, soft_targets = mixup(images, targets)

                with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == 'cuda'):
                    tokens = model.forward_tokens(images)
                    cls_logits, dist_logits = model.forward_head(tokens)
                    o = torch.stack([probe.overlap(i).mean() for i in args.attn_blocks]).mean().float()
                probe.clear()

                ce_c = soft_ce(cls_logits.float(), soft_targets)
                ce_d = soft_ce(dist_logits[0].float(), soft_targets)
                loss = args.w_ce * (ce_c + ce_d)
                if constrained and args.mode == 'penalty':
                    loss = loss + args.w_attn * o
                elif constrained and args.mode == 'lagrangian':
                    loss = loss + extra['mu_attn'] * o + args.rho / 2 * F.relu(o - args.eps_attn) ** 2
                extra['sum_attn'] += o.item(); extra['n_attn'] += 1

                (loss / accum).backward()
                meter += torch.tensor([ce_c.item(), ce_d.item(), o.item()])
                n_meter += 1

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            global_step += 1
            scheduler.step_update(global_step)

            if step % args.log_every == 0 or step == steps_per_epoch:
                dt = time.time() - t_log
                m = (meter / n_meter).tolist()
                print(f'[ep {epoch} step {step}/{steps_per_epoch}] ce_cls={m[0]:.4f} ce_dist={m[1]:.4f} '
                      f'o={m[2]:.4f} mu_attn={extra["mu_attn"]:.3f} lr={optimizer.param_groups[0]["lr"]:.2e} '
                      f'{n_meter * args.micro_batch / dt:.1f} img/s data_wait={100 * data_time / dt:.0f}%',
                      flush=True)
                meter.zero_(); n_meter, data_time, t_log = 0, 0.0, time.time()

            if args.max_steps is not None and global_step >= args.max_steps:
                probe.remove()
                run_eval('max-steps', model, val_loader, args, device, amp_dtype, with_simplecil=True)
                checkpoint(epoch, step)
                print('max-steps reached — checkpoint saved, exiting.', flush=True)
                return

            if STOP['flag'] or time.time() - last_ckpt > 60 * args.ckpt_minutes:
                checkpoint(epoch, step)
                last_ckpt = time.time()
                print(f'Checkpoint saved: epoch {epoch} step {step}', flush=True)
                if STOP['flag']:
                    print('SIGUSR1 received (time limit) — exiting, resume in next job.', flush=True)
                    return

        del it, loader
        start_step = 0

        # dual ascent on the epoch mean of o
        mean_o = extra['sum_attn'] / max(extra['n_attn'], 1)
        if args.mode == 'lagrangian' and constrained:
            scale = args.dual_lr * optimizer.param_groups[0]['lr'] / lr
            extra['mu_attn'] = float(np.clip(extra['mu_attn'] + scale * (mean_o - args.eps_attn), 0, args.mu_max))
        print(f'[ep {epoch} dual] mean o={mean_o:.4f} (eps {args.eps_attn}) -> mu_attn={extra["mu_attn"]:.4f}'
              f'{"  [mu_max reached]" if extra["mu_attn"] >= args.mu_max else ""}', flush=True)
        extra.update(sum_attn=0.0, n_attn=0)

        checkpoint(epoch + 1, 0)
        last_ckpt = time.time()
        print(f'Epoch {epoch} done — checkpoint saved', flush=True)

        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            probe.remove()
            run_eval(f'ep {epoch}', model, val_loader, args, device, amp_dtype,
                     with_simplecil=epoch + 1 == args.epochs)
            probe = PrefixAttention(model, args.attn_blocks)

        if STOP['flag']:
            print('SIGUSR1 received (time limit) — exiting, resume in next job.', flush=True)
            return

    torch.save(model.state_dict(), os.path.join(args.output_dir, 'vit_orth_final.pth'))
    print('Saved final weights.', flush=True)


if __name__ == '__main__':
    main()
