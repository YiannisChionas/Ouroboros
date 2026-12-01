import os

import numpy as np
import torch
import torch.nn.functional as F

from .lwf_orth import Appr as LwfOrth


def _hsic_u(x, y):
    """Unbiased HSIC (Song et al. 2012) of linear kernels, from the features (as in pretrain_vit_orth.py)."""
    n = x.shape[0]
    kd = (x * x).sum(1)
    ld = (y * y).sum(1)
    tr_kl = (x.T @ y).pow(2).sum() - (kd * ld).sum()
    k1 = x @ x.sum(0) - kd
    l1 = y @ y.sum(0) - ld
    return (tr_kl + k1.sum() * l1.sum() / ((n - 1) * (n - 2)) - 2.0 / (n - 2) * (k1 * l1).sum()) / (n * (n - 3))


def cka_u(x, y, rel_eps=1e-4):
    """Debiased linear CKA between [n, D] feature sets.

    The self-HSIC terms are floored at rel_eps * (mean squared row norm)^2 (scale-relative), so a batch with
    (nearly) degenerate residuals gives a bounded value instead of dividing by ~0."""
    x, y = x.float(), y.float()
    fx = rel_eps * (x.pow(2).sum(1).mean().detach() ** 2 + 1e-12)
    fy = rel_eps * (y.pow(2).sum(1).mean().detach() ** 2 + 1e-12)
    return _hsic_u(x, y) / (_hsic_u(x, x).clamp_min(fx) * _hsic_u(y, y).clamp_min(fy)).sqrt()


def std_hinge(r, var_min, eps=1e-4):
    """mean_d relu(var_min - std_d(r)) for a [B, D] residual."""
    return F.relu(var_min - (r.float().var(0) + eps).sqrt()).mean()


class Appr(LwfOrth):
    """LwF Orth v2 — lwf_orth (dual-head LwF, each head distilled from itself) + the orthogonality constraint of
    the vit-orth pretraining (pretrain_vit_orth.py) on the current task's batches:

      g     = debiased linear CKA between the within-class residuals of the cls and dist features,
              r_k = z_k - M_k[y], M_k = running (EMA) class means of the current model's features
      g_var = sum over the two tokens of mean_d relu(var_min - std_d(r_k))

      mode "penalty":    loss += w_cka * g + w_var * g_var
      mode "lagrangian": loss += mu_cka * g + rho/2 * relu(g - eps_cka)^2 + mu_var * g_var + rho/2 * g_var^2
                         dual ascent once per epoch on the epoch means:
                         mu <- clip(mu + dual_lr * (lr_t / lr) * (mean g - eps), 0, mu_max)
                         (mu_var: mean g_var instead of mean g - eps); mu carried across tasks and jobs

    The constraint acts on every training batch of the main phase (no Mixup in CIL); not on the head warm-up.
    The augmentation is the one of the config (train_augment), as during pretraining.

    Approach-specific args (args['approach_args']), besides lamb / T / backbone_weights of lwf_orth:
        mode      (str, required)   "penalty" | "lagrangian"
        eps_cka   (float)           bound on g (lagrangian), default 0.012
        var_min   (float)           within-class std floor, default 0.1 (0 = off)
        w_cka, w_var (float)        penalty weights, default 1.0
        dual_lr, rho, mu_max        default 10, 10, 100
        ema       (float)           class-mean momentum, default 0.99
        min_batch (int)             batches smaller than this get no constraint term, default 16
    """

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        super().__init__(args, model, logger, exemplars_dataset)
        aargs = args.get('approach_args', {})
        self.mode    = aargs['mode']
        assert self.mode in ('penalty', 'lagrangian'), self.mode
        self.eps_cka = aargs.get('eps_cka', 0.012)
        self.var_min = aargs.get('var_min', 0.1)
        self.w_cka   = aargs.get('w_cka', 1.0)
        self.w_var   = aargs.get('w_var', 1.0)
        self.dual_lr = aargs.get('dual_lr', 10.0)
        self.rho     = aargs.get('rho', 10.0)
        self.mu_max  = aargs.get('mu_max', 100.0)
        self.ema     = aargs.get('ema', 0.99)
        self.min_batch = aargs.get('min_batch', 16)
        self.mu_cka, self.mu_var = 0.0, 0.0
        self.means, self.seen = None, None     # [2, C, D] EMA class means, [C] bool (global labels)
        self.epoch = 0

    # ------------------------------------------------------------------
    # Class means
    # ------------------------------------------------------------------

    def _residuals(self, z, y):
        """z: [2, B, D], y: [B] global labels -> residuals [2, B, D] w.r.t. the EMA class means (updated after)."""
        num = int(y.max()) + 1
        if self.means is None or self.means.shape[1] < num:
            means = torch.zeros(2, num, z.shape[2], device=z.device)
            seen = torch.zeros(num, dtype=torch.bool, device=z.device)
            if self.means is not None:
                means[:, :self.means.shape[1]] = self.means
                seen[:self.seen.numel()] = self.seen
            self.means, self.seen = means, seen
        with torch.no_grad():
            zd = z.detach().float()
            counts = torch.bincount(y, minlength=self.seen.numel())
            present = counts > 0
            batch_mean = torch.zeros_like(self.means).index_add_(1, y, zd)[:, present] / counts[present].unsqueeze(1)
            first = ~self.seen[y]
        # unseen classes: residual w.r.t. this batch's mean; seen classes: w.r.t. the running mean
        m = self.means[:, y].clone()
        if first.any():
            bm = torch.zeros_like(self.means); bm[:, present] = batch_mean
            m[:, first] = bm[:, y[first]]
        r = z.float() - m
        with torch.no_grad():
            old = self.means[:, present]
            s = self.seen[present].view(1, -1, 1)
            self.means[:, present] = torch.where(s, self.ema * old + (1 - self.ema) * batch_mean, batch_mean)
            self.seen |= present
        return r

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_epoch(self, t, trn_loader):
        """lwf_orth epoch + constraint terms; dual ascent at the end of the epoch."""
        self.model.train()
        sum_cka, sum_var, n = 0.0, 0.0, 0
        for images, targets in trn_loader:
            images, targets = images.to(self.device), targets.to(self.device)
            targets_old = None
            if t > 0:
                with torch.no_grad():
                    targets_old = self.model_old(images)
            outputs = self.model(images, return_features=True)
            loss = self.criterion(t, outputs, targets, targets_old)

            constrained = len(targets) >= self.min_batch   # debiased CKA needs n >= 4; tiny last batches skipped
            if constrained:
                z = torch.stack([outputs["cls_features"], outputs["dist_features"][0]])
                r = self._residuals(z, targets)
                g_cka = cka_u(r[0], r[1])
                if not torch.isfinite(g_cka):
                    g_cka = torch.zeros((), device=self.device)
                g_var = (std_hinge(r[0], self.var_min) + std_hinge(r[1], self.var_min)) if self.var_min > 0 \
                    else torch.zeros((), device=self.device)
                if self.mode == 'penalty':
                    loss = loss + self.w_cka * g_cka + self.w_var * g_var
                else:
                    loss = (loss + self.mu_cka * g_cka + self.rho / 2 * F.relu(g_cka - self.eps_cka) ** 2
                            + self.mu_var * g_var + self.rho / 2 * g_var ** 2)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipping)
            self.optimizer.step()
            if constrained:
                sum_cka += g_cka.item(); sum_var += g_var.item(); n += 1

        mean_cka, mean_var = sum_cka / max(n, 1), sum_var / max(n, 1)
        if self.mode == 'lagrangian':
            scale = self.dual_lr * self.optimizer.param_groups[0]['lr'] / self.lr
            self.mu_cka = float(np.clip(self.mu_cka + scale * (mean_cka - self.eps_cka), 0, self.mu_max))
            if self.var_min > 0:
                self.mu_var = float(np.clip(self.mu_var + scale * mean_var, 0, self.mu_max))
        self.epoch += 1
        print(f' [orth g_cka={mean_cka:.4f} g_var={mean_var:.4f} mu_cka={self.mu_cka:.4f} mu_var={self.mu_var:.4f}'
              f'{" mu_max!" if max(self.mu_cka, self.mu_var) >= self.mu_max else ""}]', end='')
        self.logger.log_scalar(task=t, iter=self.epoch, name="g_cka", value=mean_cka, group="train")
        self.logger.log_scalar(task=t, iter=self.epoch, name="g_var", value=mean_var, group="train")
        self.logger.log_scalar(task=t, iter=self.epoch, name="mu_cka", value=self.mu_cka, group="train")

    # ------------------------------------------------------------------
    # Resume: multipliers and class means persist across jobs
    # ------------------------------------------------------------------

    def _state_path(self, results_path):
        return os.path.join(results_path, 'models', 'orth_state.pt')

    def save_progress(self, results_path, task):
        super().save_progress(results_path, task)
        torch.save({'task': task, 'mu_cka': self.mu_cka, 'mu_var': self.mu_var,
                    'means': None if self.means is None else self.means.cpu(),
                    'seen': None if self.seen is None else self.seen.cpu()}, self._state_path(results_path))

    def load_progress(self, results_path, task):
        super().load_progress(results_path, task)
        path = self._state_path(results_path)
        assert os.path.isfile(path), f'missing {path}'
        s = torch.load(path, map_location='cpu')
        assert s['task'] == task, f'orth state of task {s["task"]}, resuming after task {task}'
        self.mu_cka, self.mu_var = s['mu_cka'], s['mu_var']
        if s['means'] is not None:
            self.means, self.seen = s['means'].to(self.device), s['seen'].to(self.device)
        print(f'Resumed orth state after task {task}: mu_cka={self.mu_cka:.4f} mu_var={self.mu_var:.4f}')
