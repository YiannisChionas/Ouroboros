import torch
import torch.nn.functional as F

from .lwf_orth import Appr as LwfOrth


class Appr(LwfOrth):
    """LwF Orth v3 — feature distillation instead of softmax KD, on the vit-orth backbones.

      - current task: CE with ground truth on cls AND dist (as lwf_orth)
      - old knowledge: cosine feature distillation of each token from ITSELF in the old model,
            lamb_f * mean_batch(1 - cos(z_k, z_k_old)),  k in kd_tokens
        on the training images of the current task (old model in eval mode); no softmax / logit KD
      - head warm-up (task > 0) and eval (TAw / TAg on the element-wise max of the two heads) as lwf_orth;
        the validation loss (best-model selection) includes the feature-KD term

    Approach-specific args (args['approach_args']):
        lamb_f    (float, required)  feature-KD weight (per token)
        kd_tokens (list)             tokens distilled, subset of ["cls", "dist"], default both
        backbone_weights (str)       vit_orth_final.pth (read by LLL_Net_VitHydra)
    """

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        super().__init__(args, model, logger, exemplars_dataset)
        aargs = args.get('approach_args', {})
        self.lamb_f = aargs['lamb_f']
        self.kd_tokens = list(aargs.get('kd_tokens', ['cls', 'dist']))
        assert self.kd_tokens and set(self.kd_tokens) <= {'cls', 'dist'}, self.kd_tokens

    @staticmethod
    def _features(outputs):
        return {'cls': outputs["cls_features"], 'dist': outputs["dist_features"][0]}

    def train_epoch(self, t, trn_loader):
        """Runs a single epoch"""
        self.model.train()
        for images, targets in trn_loader:
            images = images.to(self.device)
            targets_old = None
            if t > 0:
                with torch.no_grad():
                    targets_old = self.model_old(images, return_features=True)
            outputs = self.model(images, return_features=True)
            loss = self.criterion(t, outputs, targets.to(self.device), targets_old)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipping)
            self.optimizer.step()

    def eval(self, t, val_loader):
        """lwf_orth eval with features in the outputs (the loss includes the feature-KD term)."""
        with torch.no_grad():
            total_loss, total_acc_taw, total_acc_tag, total_num = 0, 0, 0, 0
            self.model.eval()
            for images, targets in val_loader:
                images = images.to(self.device)
                targets_old = None
                if t > 0:
                    targets_old = self.model_old(images, return_features=True)
                outputs = self.model(images, return_features=True)
                loss = self.criterion(t, outputs, targets.to(self.device), targets_old)

                cls_logits, dist_logits = self._heads(outputs)
                hits_taw, hits_tag = self.calculate_metrics(
                    [torch.maximum(c, d) for c, d in zip(cls_logits, dist_logits)], targets)

                total_loss    += loss.item() * len(targets)
                total_acc_taw += hits_taw.sum().item()
                total_acc_tag += hits_tag.sum().item()
                total_num     += len(targets)

        return total_loss / total_num, total_acc_taw / total_num, total_acc_tag / total_num

    def criterion(self, t, outputs, targets, targets_old):
        """CE on both heads (current task) + cosine feature KD of each distilled token from its old self."""
        cls_logits, dist_logits = self._heads(outputs)
        loss = F.cross_entropy(cls_logits[t], targets - self.model.task_offset[t])
        loss = loss + F.cross_entropy(dist_logits[t], targets - self.model.task_offset[t])
        if t > 0:
            new, old = self._features(outputs), self._features(targets_old)
            for k in self.kd_tokens:
                loss = loss + self.lamb_f * (1 - F.cosine_similarity(new[k], old[k].detach(), dim=1)).mean()
        return loss
