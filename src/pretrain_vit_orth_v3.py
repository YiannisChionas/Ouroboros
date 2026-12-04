#!/usr/bin/env python3
"""vit-orth v3 pretraining: the two heads must depend on different input pixels (input-gradient constraint).

Same model, data, recipe and resume logic as pretrain_vit_orth_v2.py (ViT-S conv stem, 1 cls + 1 dist token, both
trained on ground truth, 200 mammal classes of iNat-500). The constraint is on what each head's decision depends on
(Teney et al., CVPR 2022, "Evading the simplicity bias"), not on the token features (g, v1) or the attention maps (v2):

    s_k   = u . z_k, the SAME readout u for both tokens: u = W_cls[y] + W_dist[y] (detached),
            y = argmax of the summed logits (detached)
    G_k   = d s_k / d x                       input gradient, [3, 224, 224] per image
    a     = mean over images of cos^2(G_cls, G_dist)   (squared: opposite gradients also mean the same pixels)
    min CE(cls) + CE(dist)   s.t.  a <= eps_grad

With a shared readout the two gradients can differ only through the token features. The per-head readout of
Teney (s_k = logit_k[argmax_k], separate networks there) differs already when the two token features are identical,
through the two heads (A30: per-head cos^2 0.86 with feature cos 0.9997), so the model could satisfy it by reading
different directions of the same feature; it is only measured (grad_cos2_heads) in the eval.

a is computed on the first --grad-images images of each CLEAN micro-batch (no Mixup/CutMix) in a second forward
with x.requires_grad and create_graph=True (double backprop), so the constraint gradient reaches the weights.

Modes (--mode): none (a measured) | penalty (CE + w_grad * a) |
    lagrangian (CE + mu * a + rho/2 relu(a - eps_grad)^2, dual ascent once per epoch on the epoch mean of a)
The constraint term is off for the first --constraint-warmup epochs.

Evaluation (clean test images, model in eval mode): everything of pretrain_vit_orth_v2 (top-1, g, cos, probe R^2,
attention overlap / entropy per block) + on --eval-grad-images test images: a = mean cos^2 of the input gradients and
the saliency overlap, with the shared readout and with the per-head readout (_heads), sum_p min(S_cls, S_dist) (S_k = |G_k| summed over the channels, normalised over the pixels;
1 = same saliency map); SimpleCIL on classes 200-499 at the end.
--eval-only evaluates --weights (a vit_orth_final.pth) or, if not given, <output-dir>/checkpoint.pth.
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
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(__file__))
from pretrain_vit_orth import ARCHS, ListDataset, train_transform, test_transform, fmt, save_ckpt
import pretrain_vit_orth_v2 as v2
from pretrain_vit_hydra_full import RepeatAugSampler

STOP = {'flag': False}


def _on_sigusr1(signum, frame):
    STOP['flag'] = True


# ----------------------------------------------------------------------------
# Input gradients of the two heads
# ----------------------------------------------------------------------------

def input_gradients(model, images, device, amp_dtype, create_graph, readouts=('shared',)):
    """Input gradients of the two tokens, [n, 3, H, W] each (float32), per readout:

      'shared': s_k = u . z_k with the SAME u for both tokens, u = W_cls[y] + W_dist[y] (detached),
                y = argmax of the summed logits (detached). The two gradients can differ only through the token
                features, not through the heads (two heads reading different directions of the same feature).
      'heads':  s_k = logit_k[argmax_k] (Teney et al.: each head's own top score). Differs already when the token
                features are identical (A30: cos^2 0.86 with feature cos 0.9997) -> measured only.
    Returns {readout: (G_cls, G_dist)}."""
    x = images.detach().clone().requires_grad_(True)
    # math SDPA backend: the fused / flash attention kernels have no double backward
    with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == 'cuda'), sdpa_kernel(SDPBackend.MATH):
        tokens = model.forward_tokens(x)
        cls_logits, dist_logits = model.forward_head(tokens)
    z_c, z_d = tokens[:, 0].float(), tokens[:, 1].float()
    cls_logits, dist_logits = cls_logits.float(), dist_logits[0].float()
    out = {}
    for r in readouts:
        if r == 'shared':
            y = (cls_logits + dist_logits).argmax(1).detach()
            u = (model.head.weight[y] + model.heads_dist[0].weight[y]).detach().float()
            scores = ((u * z_c).sum(), (u * z_d).sum())
        elif r == 'heads':
            scores = tuple(lg.gather(1, lg.argmax(1, keepdim=True).detach()).sum() for lg in (cls_logits, dist_logits))
        else:
            raise ValueError(r)
        out[r] = tuple(torch.autograd.grad(s, x, create_graph=create_graph, retain_graph=True)[0] for s in scores)
    return out


def grad_alignment(g_c, g_d, eps=1e-12):
    """[n] cos^2 between the flattened input gradients of the two heads."""
    g_c, g_d = g_c.flatten(1).float(), g_d.flatten(1).float()
    cos = (g_c * g_d).sum(1) / (g_c.norm(dim=1) * g_d.norm(dim=1) + eps)
    return cos ** 2


def saliency_overlap(g_c, g_d, eps=1e-12):
    """[n] sum_p min(S_cls, S_dist), S_k = |G_k| summed over the channels, normalised over the pixels."""
    s_c, s_d = g_c.abs().sum(1).flatten(1), g_d.abs().sum(1).flatten(1)
    s_c, s_d = s_c / (s_c.sum(1, keepdim=True) + eps), s_d / (s_d.sum(1, keepdim=True) + eps)
    return torch.minimum(s_c, s_d).sum(1)


def eval_grad(model, loader, device, amp_dtype):
    """Mean cos^2 and saliency overlap (shared readout = the constrained quantity; per-head readout for reference)
    on the images of the loader (clean, eval mode)."""
    was_training = model.training
    model.eval()
    sums, n = {}, 0
    for images, _ in loader:
        grads = input_gradients(model, images.to(device, non_blocking=True), device, amp_dtype, False,
                                readouts=('shared', 'heads'))
        for r, (g_c, g_d) in grads.items():
            sfx = '' if r == 'shared' else '_heads'
            sums['grad_cos2' + sfx] = sums.get('grad_cos2' + sfx, 0.0) + grad_alignment(g_c, g_d).sum().item()
            sums['saliency_overlap' + sfx] = (sums.get('saliency_overlap' + sfx, 0.0)
                                              + saliency_overlap(g_c, g_d).sum().item())
        n += images.shape[0]
    model.train(was_training)
    return {k: v / n for k, v in sums.items()}


def run_eval(tag, model, val_loader, grad_loader, args, device, amp_dtype, with_simplecil=False):
    v2.run_eval(tag, model, val_loader, args, device, amp_dtype, with_simplecil=False)
    print(f'[{tag} grad] {fmt(eval_grad(model, grad_loader, device, amp_dtype))}', flush=True)
    if with_simplecil:
        sc = v2.simplecil(model, args.data, args.num_classes, args.simplecil_hi, args.micro_batch,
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
    p.add_argument('--grad-images',   type=int,   default=64, help='images per clean micro-batch for the constraint')
    p.add_argument('--eps-grad',      type=float, default=None, help='bound on the mean cos^2 (lagrangian)')
    p.add_argument('--w-grad',        type=float, default=1.0, help='penalty mode')
    p.add_argument('--dual-lr',       type=float, default=10.0)
    p.add_argument('--rho',           type=float, default=10.0)
    p.add_argument('--mu-max',        type=float, default=100.0, help='safety bound; reaching it = constraint failed')
    p.add_argument('--constraint-warmup', type=int, default=3, help='epochs with the constraint term off')
    p.add_argument('--mix-prob',      type=float, default=0.5, help='probability of Mixup/CutMix per batch')
    # evaluation
    p.add_argument('--attn-blocks',   type=int, nargs='+', default=[8, 9, 10, 11], help='o_constrained in the eval')
    p.add_argument('--eval-grad-images', type=int, default=2000, help='test images for the input-gradient metrics')
    p.add_argument('--weights',       default=None, help='--eval-only: a vit_orth_final.pth instead of checkpoint.pth')
    # recipe (as pretrain_vit_orth_v2.py)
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
    p.add_argument('--eval-only',     action='store_true', help='load weights, evaluate + SimpleCIL, exit')
    args = p.parse_args()

    assert args.batch_size % args.micro_batch == 0
    accum = args.batch_size // args.micro_batch
    lr = args.lr or 5e-4 * args.batch_size / 512
    assert args.mode != 'lagrangian' or args.eps_grad is not None, '--eps-grad is required for lagrangian'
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
    # fixed spread-out subset of the test set for the (costly) input-gradient metrics
    idx = np.linspace(0, len(val_ds) - 1, min(args.eval_grad_images, len(val_ds))).astype(int).tolist()
    grad_loader = DataLoader(Subset(val_ds, idx), batch_size=min(args.micro_batch, 64), shuffle=False,
                             num_workers=args.num_workers, pin_memory=True)
    model = ARCHS[args.arch](num_classes=args.num_classes, drop_path_rate=args.drop_path).to(device)

    if args.eval_only:
        if args.weights:
            model.load_state_dict(torch.load(args.weights, map_location='cpu'))
            tag = 'final'
        else:
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            model.load_state_dict(ckpt['model'])
            tag = f'ep {ckpt["epoch"] - 1}'
        print(f'Loaded {args.weights or ckpt_path}', flush=True)
        run_eval(tag, model, val_loader, grad_loader, args, device, amp_dtype, with_simplecil=True)
        return

    os.makedirs(args.output_dir, exist_ok=True)
    train_ds = subset(ListDataset(args.data, 'train.txt', 0, args.num_classes, train_transform()))
    print(f'train {len(train_ds)} images, test {len(val_ds)} images, lr {lr:.2e}, '
          f'global batch {args.batch_size} = {accum} x {args.micro_batch}, eps_grad {args.eps_grad}, '
          f'grad images {args.grad_images}', flush=True)

    optimizer = create_optimizer_v2(model, 'adamw', lr=lr, weight_decay=args.weight_decay)
    sampler = RepeatAugSampler(len(train_ds), args.repeats, args.batch_size, args.seed)
    steps_per_epoch = sampler.num_samples // args.batch_size
    scheduler = CosineLRScheduler(
        optimizer, t_initial=args.epochs * steps_per_epoch, lr_min=args.min_lr,
        warmup_t=args.warmup_epochs * steps_per_epoch, warmup_lr_init=args.warmup_lr, t_in_epochs=False)
    mixup = Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, prob=1.0, switch_prob=0.5, mode='batch',
                  label_smoothing=0.1, num_classes=args.num_classes)
    soft_ce = SoftTargetCrossEntropy()

    extra = {'mu_grad': 0.0, 'sum_grad': 0.0, 'n_grad': 0}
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
              f'mu_grad {extra["mu_grad"]:.4f}', flush=True)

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
        meter = torch.zeros(3)  # ce_cls, ce_dist, a (a on clean micro-batches only)
        n_meter, n_clean_log, data_time, t_log = 0, 0, 0.0, time.time()

        while step < steps_per_epoch:
            for _ in range(accum):
                t0 = time.time()
                images, targets = next(it)
                data_time += time.time() - t0
                images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
                targets = targets.to(device, non_blocking=True)
                clean = np.random.rand() >= args.mix_prob
                if clean:
                    soft_targets = mixup_target(targets, args.num_classes, lam=1.0, smoothing=0.1)
                else:
                    images, soft_targets = mixup(images, targets)

                with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == 'cuda'):
                    cls_logits, dist_logits = model.forward_head(model.forward_tokens(images))
                ce_c = soft_ce(cls_logits.float(), soft_targets)
                ce_d = soft_ce(dist_logits[0].float(), soft_targets)
                loss = args.w_ce * (ce_c + ce_d)
                a = torch.zeros((), device=device)

                if clean:
                    # graph only when the constraint acts (measurement alone needs no double backprop)
                    g_c, g_d = input_gradients(model, images[:args.grad_images], device, amp_dtype,
                                               create_graph=constrained)['shared']
                    a = grad_alignment(g_c, g_d).mean()
                    if constrained and args.mode == 'penalty':
                        loss = loss + args.w_grad * a
                    elif constrained and args.mode == 'lagrangian':
                        loss = loss + extra['mu_grad'] * a + args.rho / 2 * F.relu(a - args.eps_grad) ** 2
                    extra['sum_grad'] += a.item(); extra['n_grad'] += 1
                    n_clean_log += 1

                (loss / accum).backward()
                meter += torch.tensor([ce_c.item(), ce_d.item(), a.item()])
                n_meter += 1

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            global_step += 1
            scheduler.step_update(global_step)

            if step % args.log_every == 0 or step == steps_per_epoch:
                dt = time.time() - t_log
                m = meter.tolist()
                print(f'[ep {epoch} step {step}/{steps_per_epoch}] ce_cls={m[0] / n_meter:.4f} '
                      f'ce_dist={m[1] / n_meter:.4f} grad_cos2={m[2] / max(n_clean_log, 1):.4f} '
                      f'mu_grad={extra["mu_grad"]:.3f} lr={optimizer.param_groups[0]["lr"]:.2e} '
                      f'{n_meter * args.micro_batch / dt:.1f} img/s data_wait={100 * data_time / dt:.0f}%',
                      flush=True)
                meter.zero_(); n_meter, n_clean_log, data_time, t_log = 0, 0, 0.0, time.time()

            if args.max_steps is not None and global_step >= args.max_steps:
                run_eval('max-steps', model, val_loader, grad_loader, args, device, amp_dtype, with_simplecil=True)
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

        # dual ascent on the epoch mean of a (clean micro-batches)
        mean_a = extra['sum_grad'] / max(extra['n_grad'], 1)
        if args.mode == 'lagrangian' and constrained:
            scale = args.dual_lr * optimizer.param_groups[0]['lr'] / lr
            extra['mu_grad'] = float(np.clip(extra['mu_grad'] + scale * (mean_a - args.eps_grad), 0, args.mu_max))
        print(f'[ep {epoch} dual] mean grad_cos2={mean_a:.4f} (eps {args.eps_grad}) -> mu_grad={extra["mu_grad"]:.4f}'
              f'{"  [mu_max reached]" if extra["mu_grad"] >= args.mu_max else ""}', flush=True)
        extra.update(sum_grad=0.0, n_grad=0)

        checkpoint(epoch + 1, 0)
        last_ckpt = time.time()
        print(f'Epoch {epoch} done — checkpoint saved', flush=True)

        if (epoch + 1) % args.eval_every == 0 or epoch + 1 == args.epochs:
            run_eval(f'ep {epoch}', model, val_loader, grad_loader, args, device, amp_dtype,
                     with_simplecil=epoch + 1 == args.epochs)

        if STOP['flag']:
            print('SIGUSR1 received (time limit) — exiting, resume in next job.', flush=True)
            return

    torch.save(model.state_dict(), os.path.join(args.output_dir, 'vit_orth_final.pth'))
    print('Saved final weights.', flush=True)


if __name__ == '__main__':
    main()
