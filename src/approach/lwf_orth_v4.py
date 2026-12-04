import torch
import torch.nn.functional as F

from .lwf_orth import Appr as LwfOrth


class Appr(LwfOrth):
    """LwF Orth v4 — controls on the KD TARGET of lwf_orth: does the information in the old model's logits help, or
    only the fact that the old heads are anchored?

    Everything as lwf_orth (CE on cls and dist for the current task, each head distilled from its old self with
    lamb / T over the concatenated old-task logits, head warm-up, TAg on the element-wise max of the two heads);
    only the target distribution of the KD term changes (kd_target):

      shuffle_any      image i gets the old model's output of another image j of the batch with y_j != y_i
                       (same statistics as the real target, no link to the image or its class)
      shuffle_inclass  image i gets the old model's output of another image j of the SAME class (j != i):
                       keeps what is common to the class, drops what is specific to the image
      uniform          uniform distribution over the old classes (pure regularisation, no old-model content)

    The same j is used for the cls and the dist target. If no valid j exists in the batch (e.g. a single class for
    shuffle_any, a single image of its class for shuffle_inclass) the image takes its partner from the fallback set
    (shuffle_any: another image of the same class, then itself; shuffle_inclass: itself).
    The validation loss (best-model selection) uses the same target rule.

    Approach-specific args (args['approach_args']), besides lamb / T / backbone_weights of lwf_orth:
        kd_target (str, required)  shuffle_any | shuffle_inclass | uniform
    """

    TARGETS = ('shuffle_any', 'shuffle_inclass', 'uniform')

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        super().__init__(args, model, logger, exemplars_dataset)
        self.kd_target = args.get('approach_args', {})['kd_target']
        assert self.kd_target in self.TARGETS, self.kd_target

    @staticmethod
    def partners(targets, same_class):
        """j(i) for every image, uniformly random within the first non-empty set of
             shuffle_any:     other images of a different class  > other images (same class)  > i
             shuffle_inclass: other images of the same class     > i
        """
        B = targets.numel()
        same = targets.view(-1, 1) == targets.view(1, -1)
        eye = torch.eye(B, dtype=torch.bool, device=targets.device)
        scores = torch.rand(B, B, device=targets.device)          # in [0, 1): random choice within a rank
        if same_class:
            rank = torch.where(same & ~eye, 2.0, torch.where(eye, 1.0, -10.0))
        else:
            rank = torch.where(~same, 2.0, torch.where(eye, 0.0, 1.0))
        return (rank + scores).argmax(1)

    def criterion(self, t, outputs, targets, targets_old):
        loss = 0
        cls_logits, dist_logits = self._heads(outputs)
        if t > 0:
            old_cls, old_dist = self._heads(targets_old)
            old_cls, old_dist = torch.cat(old_cls[:t], dim=1), torch.cat(old_dist[:t], dim=1)
            if self.kd_target == 'uniform':
                tgt_cls, tgt_dist = torch.zeros_like(old_cls), torch.zeros_like(old_dist)
            else:
                j = self.partners(targets, same_class=self.kd_target == 'shuffle_inclass')
                tgt_cls, tgt_dist = old_cls[j], old_dist[j]
            loss += self.lamb * self.cross_entropy(torch.cat(cls_logits[:t], dim=1), tgt_cls, exp=1.0 / self.T)
            loss += self.lamb * self.cross_entropy(torch.cat(dist_logits[:t], dim=1), tgt_dist, exp=1.0 / self.T)
        loss += F.cross_entropy(cls_logits[t], targets - self.model.task_offset[t])
        loss += F.cross_entropy(dist_logits[t], targets - self.model.task_offset[t])
        return loss
