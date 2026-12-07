import torch
import torch.nn.functional as F

from .lwf_orth import Appr as LwfOrth
from .lwf_orth_v3 import Appr as LwfOrthV3


class Appr(LwfOrthV3):
    """LwF Orth v5 — feature distillation restricted to the subspace the OLD HEADS read, on the vit-orth backbones.

    Old logits of token k are W_old,k z_k + b: only the component of z_k in the row space of the old model's stacked
    head weights W_old,k ([10 t, D], all old tasks) reaches them. v3 (cosine on the whole feature) also pinned the
    directions no old head uses (no plasticity left for the new classes) and weighted the components by energy, not
    by their effect on the old heads. Here, per token k and image:

        L_k = || V_k^T (z_k - z_k_old) ||^2 / ( || V_k^T z_k_old ||^2 + eps )

    V_k [D, r] = orthonormal basis from the SVD of W_old,k (frozen old model, recomputed at every task):
        subspace = span   all singular directions with s > 1e-6 s_max (the exact row space, r = rank <= 10 t)
        subspace = svd    the top singular directions holding `energy` of sum s^2 (the directions that move the old
                          logits most); the rest is left free

      - current task: CE with ground truth on cls AND dist (as lwf_orth)
      - old knowledge: lamb_p * sum_k mean_batch L_k, on the current task's images; no softmax KD, no cosine KD
      - head warm-up, TAg on the element-wise max of the two heads, features from the old model as v3;
        the validation loss (best-model selection) includes the projected term

    Approach-specific args (args['approach_args']):
        lamb_p    (float, required)   weight of the projected feature KD (per token)
        subspace  (str, required)     span | svd
        energy    (float)             svd: fraction of sum s^2 kept, default 0.95
        kd_tokens (list)              tokens distilled, subset of ["cls", "dist"], default both
        backbone_weights (str)        vit_orth_final.pth (read by LLL_Net_VitHydra)
    """

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        LwfOrth.__init__(self, args, model, logger, exemplars_dataset)
        aargs = args.get('approach_args', {})
        self.lamb_p = aargs['lamb_p']
        self.subspace = aargs['subspace']
        assert self.subspace in ('span', 'svd'), self.subspace
        self.energy = aargs.get('energy', 0.95)
        self.kd_tokens = list(aargs.get('kd_tokens', ['cls', 'dist']))
        assert self.kd_tokens and set(self.kd_tokens) <= {'cls', 'dist'}, self.kd_tokens
        self._basis_task, self._basis = None, {}

    def _old_head_weights(self, t):
        return {'cls': torch.cat([h.weight for h in self.model_old.heads[:t]], 0),
                'dist': torch.cat([h.weight for h in self.model_old.heads_dist[0][:t]], 0)}

    def bases(self, t):
        """{token: V [D, r]} from the frozen old model's heads of tasks 0..t-1 (cached per task)."""
        if self._basis_task != t:
            self._basis = {}
            for k, W in self._old_head_weights(t).items():
                _, s, vh = torch.linalg.svd(W.detach().float(), full_matrices=False)
                if self.subspace == 'span':
                    r = int((s > 1e-6 * s[0]).sum())
                else:
                    r = int((torch.cumsum(s ** 2, 0) / (s ** 2).sum() < self.energy).sum()) + 1
                self._basis[k] = vh[:r].T.contiguous()
            self._basis_task = t
            dims = {k: v.shape[1] for k, v in self._basis.items()}
            print(f' [v5 task {t}: {self.subspace} subspace dims {dims} of {W.shape[1]}]')
            for k, r in dims.items():
                self.logger.log_scalar(task=t, iter=0, name=f"subspace_dim_{k}", value=r, group="train")
        return self._basis

    def criterion(self, t, outputs, targets, targets_old):
        """CE on both heads (current task) + feature KD of each token in its old heads' subspace."""
        cls_logits, dist_logits = self._heads(outputs)
        loss = F.cross_entropy(cls_logits[t], targets - self.model.task_offset[t])
        loss = loss + F.cross_entropy(dist_logits[t], targets - self.model.task_offset[t])
        if t > 0:
            new, old = self._features(outputs), self._features(targets_old)
            V = self.bases(t)
            for k in self.kd_tokens:
                z, z_old = new[k].float(), old[k].detach().float()
                d = (z - z_old) @ V[k]
                n = z_old @ V[k]
                loss = loss + self.lamb_p * (d.pow(2).sum(1) / (n.pow(2).sum(1) + 1e-8)).mean()
        return loss
