import time
import timm.optim
import torch
import torch.nn.functional as F
from copy import deepcopy

from .incremental_learning import Incremental_Learning_Approach


class Appr(Incremental_Learning_Approach):
    """LwF Orth — lwf_dual_v10 logic on the vit-orth backbones (ViT-S, 1 cls + 1 dist token, LLL_Net_VitHydra).
    No orthogonality term during CIL: the arms differ only in the pretrained backbone
    (vit_orth_300_{A,B,C}_convstem: none / penalty / Lagrangian on the within-class CKA of the two tokens).

      - current task: CE with ground truth on cls AND dist
      - old tasks: cls <- old cls, dist <- old dist (each head from ITSELF), lamb each
      - head warm-up (task > 0): CE on the new cls AND dist heads, lr x warmup_lr_factor, backbone not updated
      - eval: TAw / TAg on the concatenation of both heads (argmax over [cls, dist] = argmax of the element-wise max)

    Approach-specific args are read from args['approach_args']:
        lamb    (float, default 6.0) — distillation loss weight (per head)
        T       (int,   default 2)   — softmax temperature
        backbone_weights (str)       — vit_orth_final.pth (read by LLL_Net_VitHydra)
    """

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        super().__init__(args, model, logger, exemplars_dataset)
        assert model.num_dist == 1, 'lwf_orth expects one distillation token'
        self.model_old = None
        aargs = args.get('approach_args', {})
        self.lamb   = aargs.get('lamb', 6.0)
        self.T      = aargs.get('T', 2)

    @staticmethod
    def _heads(outputs):
        """(cls logits per task, dist logits per task) from an LLL_Net_VitHydra output with one dist token."""
        return outputs["cls_logits"], outputs["dist_logits"][0]

    def _get_optimizer(self):
        """Same as the base optimizer, but passes nesterov only to SGD (Adam rejects it)."""
        params = [p for p in self.model.parameters() if p.requires_grad]
        extra = {'nesterov': False} if self.optimizer_name == 'sgd' else {}
        return timm.optim.create_optimizer_v2(params, opt=self.optimizer_name, lr=self.lr,
                                              weight_decay=self.weight_decay, momentum=self.momentum, **extra)

    def pre_train_process(self, task, train_loader):
        """Head warm-up (task > 0): only the new cls and dist heads are trained with CE, backbone untouched."""
        if not (self.warmup_epochs and task > 0):
            return
        new_heads = [self.model.heads[-1], self.model.heads_dist[0][-1]]
        params = [p for h in new_heads for p in h.parameters()]
        self.optimizer = timm.optim.create_optimizer_v2(params, opt=self.optimizer_name, lr=self.warmup_lr_factor,
                                                        weight_decay=self.weight_decay, momentum=self.momentum)
        offset = self.model.task_offset[task]
        for epoch in range(self.warmup_epochs):
            clock0 = time.time()
            for h in new_heads:
                h.train()
            total_loss, total_hits, total_num = 0.0, 0, 0
            for images, targets in train_loader:
                targets = targets.to(self.device) - offset
                cls_logits, dist_logits = self._heads(self.model(images.to(self.device)))
                loss = F.cross_entropy(cls_logits[task], targets) + F.cross_entropy(dist_logits[task], targets)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, self.clipping)
                self.optimizer.step()
                total_loss += loss.item() * len(targets)
                total_hits += (cls_logits[task].argmax(1) == targets).sum().item()
                total_num += len(targets)
            print('| Warm-up Epoch {:3d}, time={:5.1f}s | Train: loss={:.3f}, cls TAw acc={:5.1f}% |'.format(
                epoch + 1, time.time() - clock0, total_loss / total_num, 100 * total_hits / total_num))
            self.logger.log_scalar(task=task, iter=epoch + 1, name="loss", value=total_loss / total_num, group="warmup")
            self.logger.log_scalar(task=task, iter=epoch + 1, name="acc", value=100 * total_hits / total_num, group="warmup")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def post_train_process(self, t, trn_loader):
        """Save a frozen copy of the model after each task — used as teacher for next task."""
        self.model_old = deepcopy(self.model)
        self.model_old.eval()
        self.model_old.freeze_all()

    def train_epoch(self, t, trn_loader):
        """Runs a single epoch"""
        self.model.train()
        for images, targets in trn_loader:
            targets_old = None
            if t > 0:
                with torch.no_grad():
                    targets_old = self.model_old(images.to(self.device))
            outputs = self.model(images.to(self.device))
            loss = self.criterion(t, outputs, targets.to(self.device), targets_old)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipping)
            self.optimizer.step()

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def eval(self, t, val_loader):
        """Contains the evaluation code"""
        with torch.no_grad():
            total_loss, total_acc_taw, total_acc_tag, total_num = 0, 0, 0, 0
            self.model.eval()
            for images, targets in val_loader:
                targets_old = None
                if t > 0:
                    targets_old = self.model_old(images.to(self.device))
                outputs = self.model(images.to(self.device))
                loss = self.criterion(t, outputs, targets.to(self.device), targets_old)

                # Inference: concatenation of both heads
                cls_logits, dist_logits = self._heads(outputs)
                hits_taw, hits_tag = self.calculate_metrics(
                    [torch.maximum(c, d) for c, d in zip(cls_logits, dist_logits)], targets)

                total_loss    += loss.item() * len(targets)
                total_acc_taw += hits_taw.sum().item()
                total_acc_tag += hits_tag.sum().item()
                total_num     += len(targets)

        return total_loss / total_num, total_acc_taw / total_num, total_acc_tag / total_num

    # ------------------------------------------------------------------
    # Resume
    # ------------------------------------------------------------------

    def load_progress(self, results_path, task):
        """Restore model_old from the current (already-loaded) model state."""
        self.model_old = deepcopy(self.model)
        self.model_old.eval()
        self.model_old.freeze_all()

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def cross_entropy(self, outputs, targets, exp=1.0, size_average=True, eps=1e-5):
        """Cross-entropy with temperature scaling — used for knowledge distillation."""
        out = F.softmax(outputs, dim=1)
        tar = F.softmax(targets, dim=1)
        if exp != 1:
            out = out.pow(exp)
            out = out / out.sum(1).view(-1, 1).expand_as(out)
            tar = tar.pow(exp)
            tar = tar / tar.sum(1).view(-1, 1).expand_as(tar)
        out = out + eps / out.size(1)
        out = out / out.sum(1).view(-1, 1).expand_as(out)
        ce = -(tar * out.log()).sum(1)
        if size_average:
            ce = ce.mean()
        return ce

    def criterion(self, t, outputs, targets, targets_old):
        """Returns the loss value"""
        loss = 0
        cls_logits, dist_logits = self._heads(outputs)

        if t > 0:
            old_cls, old_dist = self._heads(targets_old)
            # KD: cls <- old cls
            loss += self.lamb * self.cross_entropy(
                torch.cat(cls_logits[:t], dim=1), torch.cat(old_cls[:t], dim=1), exp=1.0 / self.T)
            # KD: dist <- old dist
            loss += self.lamb * self.cross_entropy(
                torch.cat(dist_logits[:t], dim=1), torch.cat(old_dist[:t], dim=1), exp=1.0 / self.T)

        # CE with GT on current task — cls AND dist
        loss += F.cross_entropy(cls_logits[t],  targets - self.model.task_offset[t])
        loss += F.cross_entropy(dist_logits[t], targets - self.model.task_offset[t])

        return loss
