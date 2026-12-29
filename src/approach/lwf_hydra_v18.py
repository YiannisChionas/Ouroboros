import torch
import torch.nn.functional as F

from datasets.token_filters import token_view
from .lwf_hydra_v17 import Appr as LwF_Hydra_v17
from .lwf_oracle import Appr as LwF_oracle


class Appr(LwF_Hydra_v17, LwF_oracle):
    """LwF Hydra v18 — oracle version of lwf_hydra_v17, as lwf_oracle is the oracle version of lwf_v2.

    Same as lwf_hydra_v17 with one change: the KD term of every head is computed on images of the previous tasks (their
    train splits, a random batch every step, no old labels) instead of the current task's images. Every token sees the
    old images through its own filter; all tokens get the same old batch in a step, and the old model the same views.

    Loss: mean over the heads of the lwf_oracle loss, CE(current batch) + lamb * KD(old batch, own old head).
    Warm-up, eval and the per-head test lines are those of lwf_hydra_v17; old images, resume files are of lwf_oracle.

    Approach-specific args: those of lwf_hydra_v17 (lamb, T, tokens, backbone_weights). tokens ["full"] = lwf_oracle.
    """

    def train_epoch(self, t, trn_loader):
        """One token after the other, backward after each, as in lwf_hydra_v17."""
        self.model.train()
        for images, targets in trn_loader:
            images, targets = images.to(self.device), targets.to(self.device)
            n = images.shape[0]
            if t > 0:
                images = torch.cat([images, next(self.old_iter)[0].to(self.device)])
            self.optimizer.zero_grad()
            for k in self.tokens:
                view = token_view(images, k, training=True)     # the same view for the old and the new model
                outputs = self.model.forward_view(view, k)
                loss = F.cross_entropy(outputs[t][:n], targets - self.model.task_offset[t])
                if t > 0:
                    old = self._old_outputs(t, view[n:], k)
                    loss = loss + self.lamb * self.cross_entropy(torch.cat([o[n:] for o in outputs[:t]], dim=1),
                                                                 torch.cat(old[:t], dim=1), exp=1.0 / self.T)
                (loss / len(self.tokens)).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipping)
            self.optimizer.step()
