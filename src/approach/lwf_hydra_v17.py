import time

import timm.optim
import torch
import torch.nn.functional as F

from datasets.token_filters import FILTERS, token_view
from .lwf_v2 import Appr as LwF_v2


class Appr(LwF_v2):
    """LwF Hydra v17 — LwF on every token of ViT_Hydra4f, final answer = average of the heads.

    Token k always sees the image through its own filter (datasets/token_filters.py), in its own pass.
      - current task: CE with the ground truth on every head
      - old tasks:    KD, every head from its OWN head of the old model, on the same view
      - loss:         mean over the heads of the lwf_v2 loss (CE + lamb * KD), so CE:KD is that of lwf_v2 at the same lamb
      - eval:         average of the heads' softmaxes; no average is used in the loss
    Head warm-up as in lwf_v2 (new heads only, frozen backbone), on all heads.

    Reported TAg: multi_softmax false -> softmax over all classes seen, then average over the heads
                  multi_softmax true  -> softmax per task, then average over the heads
    After each task the test lines also show every head alone and the TAg of both averages.
    TAw is the same in both cases (softmax over the classes of the task, then average).

    Approach-specific args (approach_args in config):
        lamb              (float, default 1.0) — distillation loss weight
        T                 (int,   default 2)   — softmax temperature
        tokens            (list, default all)  — names of the tokens that are trained and averaged, e.g. ["full"].
                                                 One token = lwf_v2 on that token and its filter; the others are ignored
        backbone_weights  (str)                — vit_hydra4f_final.pth (read by the trainer)
    """

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        super().__init__(args, model, logger, exemplars_dataset)
        assert model.num_tokens == len(FILTERS)
        assert args.get('normalize', 'in1k') == 'in1k', 'token_view expects ImageNet-normalized images'
        names = args.get('approach_args', {}).get('tokens', FILTERS)
        self.tokens = [FILTERS.index(n) for n in names]
        self.testing = False    # True between two tasks: eval() then prints the heads one by one

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def pre_train_process(self, t, trn_loader):
        """Warm-up of the heads of the new task on the frozen backbone (schedule and optimizer of the base class)."""
        self.testing = False
        if not self.warmup_epochs or t == 0:
            return
        params = [p for k in self.tokens for p in self.model.heads[t][k].parameters()]
        self.optimizer = timm.optim.create_optimizer_v2(params, opt=self.optimizer_name, lr=self.warmup_lr_factor,
                                                        weight_decay=self.weight_decay, momentum=self.momentum)
        for epoch in range(self.warmup_epochs):
            clock0 = time.time()
            total_loss, total_num = 0, 0
            for images, targets in trn_loader:
                images = images.to(self.device)
                labels = targets.to(self.device) - self.model.task_offset[t]
                loss = 0
                for k in self.tokens:
                    with torch.no_grad():
                        z = self.model.model.forward_token(token_view(images, k, training=True), k)
                    loss = loss + self.warmup_loss(self.model.heads[t][k](z), labels) / len(self.tokens)
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, self.clipping)
                self.optimizer.step()
                total_loss += loss.item() * len(targets)
                total_num += len(targets)
            print('| Warm-up Epoch {:3d}, time={:5.1f}s | Train: loss={:.3f} |'.format(
                epoch + 1, time.time() - clock0, total_loss / total_num))
            self.logger.log_scalar(task=t, iter=epoch + 1, name="loss", value=total_loss / total_num, group="warmup")

    def train_epoch(self, t, trn_loader):
        """One view after the other, backward after each: the memory of a single-token run."""
        self.model.train()
        for images, targets in trn_loader:
            images, targets = images.to(self.device), targets.to(self.device)
            self.optimizer.zero_grad()
            for k in self.tokens:
                view = token_view(images, k, training=True)     # the same view for the old and the new model
                loss = self.criterion(t, self.model.forward_view(view, k), targets, self._old_outputs(t, view, k))
                (loss / len(self.tokens)).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipping)
            self.optimizer.step()

    def _old_outputs(self, t, view, k):
        if t == 0:
            return None
        with torch.no_grad():
            return self.model_old.forward_view(view, k)

    def post_train_process(self, t, trn_loader):
        super().post_train_process(t, trn_loader)
        self.testing = True

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def eval(self, t, val_loader):
        K, names = len(self.tokens), [FILTERS[k] for k in self.tokens] + ['average']
        start = int(self.model.task_offset[t])
        stop = start + int(self.model.task_cls[t])
        total_loss, total_num = 0, 0
        taw, tag_all, tag_task = [torch.zeros(K + 1, device=self.device) for _ in range(3)]
        with torch.no_grad():
            self.model.eval()
            for images, targets in val_loader:
                images, targets = images.to(self.device), targets.to(self.device)
                p_all, p_task = [], []
                for k in self.tokens:
                    view = token_view(images, k, training=False)
                    outputs = self.model.forward_view(view, k)
                    loss = self.criterion(t, outputs, targets, self._old_outputs(t, view, k))
                    total_loss += loss.item() / K * len(targets)
                    p_all.append(F.softmax(torch.cat(outputs, dim=1), dim=1))
                    p_task.append(torch.cat([F.softmax(o, dim=1) for o in outputs], dim=1))
                p_all.append(torch.stack(p_all).mean(0))        # last row: average over the heads
                p_task.append(torch.stack(p_task).mean(0))
                p_all, p_task = torch.stack(p_all), torch.stack(p_task)     # [K + 1, B, classes]
                taw += (p_task[:, :, start:stop].argmax(2) + start == targets).sum(1)
                tag_all += (p_all.argmax(2) == targets).sum(1)
                tag_task += (p_task.argmax(2) == targets).sum(1)
                total_num += len(targets)
        taw, tag_all, tag_task = [(x / total_num).tolist() for x in (taw, tag_all, tag_task)]
        if self.testing:
            print(f'    task {t:2d} TAw / TAg softmax over all classes / TAg softmax per task: '
                  + ' | '.join(f'{n} {100 * a:.1f} / {100 * b:.1f} / {100 * c:.1f}'
                               for n, a, b, c in zip(names, taw, tag_all, tag_task)))
        return total_loss / total_num, taw[-1], (tag_task if self.multi_softmax else tag_all)[-1]
