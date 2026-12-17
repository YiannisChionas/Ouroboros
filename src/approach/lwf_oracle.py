import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from .joint import MemoryDataset, _extract_xy
from .lwf_v2 import Appr as LwfV2


class Appr(LwfV2):
    """LwF oracle: an upper bound for LwF's distillation.

    Same as lwf_v2 (same optimizer, warm-up, teacher, KD loss over the concatenated old heads with temperature T,
    weight lamb), with one change: the KD term is computed on images of the **previous tasks** (their train splits,
    drawn at random every step, train augmentation) instead of on the current task's images. No labels of old
    tasks are used, only the old model's outputs on those images. So the gap lwf_oracle - lwf_v2 measures how much
    LwF loses by distilling on the wrong images.

    Each step: one forward pass of current batch + an old batch of the same size (concatenated), loss =
    CE(current batch, current head) + lamb * KD(old batch, old heads; teacher = model after the previous task).
    Validation loss (best-model selection) is inherited from lwf_v2 unchanged, so the two runs differ only in the
    KD images.

    Approach-specific args (args['approach_args']): lamb (default 1.0), T (default 2).
    State for resume: the old tasks' image paths/labels are saved with save_progress, like joint.
    """

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        super().__init__(args, model, logger, exemplars_dataset)
        self.old_datasets = []  # train datasets of tasks 0..t-1
        self.old_iter = None

    def train_loop(self, t, trn_loader, val_loader):
        self.old_iter = None
        if t > 0:
            for ds in self.old_datasets:  # restored datasets (resume) have no transform
                if ds.transform is None:
                    ds.transform = trn_loader.dataset.transform
            old_loader = DataLoader(ConcatDataset(self.old_datasets), batch_size=trn_loader.batch_size,
                                    shuffle=True, drop_last=True, num_workers=trn_loader.num_workers,
                                    pin_memory=trn_loader.pin_memory,
                                    persistent_workers=trn_loader.num_workers > 0)
            self.old_iter = self._cycle(old_loader)
        super().train_loop(t, trn_loader, val_loader)
        self.old_iter = None

    @staticmethod
    def _cycle(loader):
        while True:
            for batch in loader:
                yield batch

    def post_train_process(self, t, trn_loader):
        super().post_train_process(t, trn_loader)  # teacher = copy of the model after task t
        self.old_datasets.append(trn_loader.dataset)

    def train_epoch(self, t, trn_loader):
        self.model.train()
        for images, targets in trn_loader:
            images, targets = images.to(self.device), targets.to(self.device)
            n = images.shape[0]
            if t > 0:
                old_images = next(self.old_iter)[0].to(self.device)
                outputs = self.model(torch.cat([images, old_images]))
                with torch.no_grad():
                    outputs_teacher = self.model_old(old_images)
                loss = F.cross_entropy(outputs[t][:n], targets - self.model.task_offset[t])
                loss = loss + self.lamb * self.cross_entropy(torch.cat([o[n:] for o in outputs[:t]], dim=1),
                                                             torch.cat(outputs_teacher[:t], dim=1),
                                                             exp=1.0 / self.T)
            else:
                outputs = self.model(images)
                loss = F.cross_entropy(outputs[t], targets - self.model.task_offset[t])
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clipping)
            self.optimizer.step()

    # ------------------------------------------------------------------
    # Resume: old tasks' image paths / labels (as joint)
    # ------------------------------------------------------------------

    def save_progress(self, results_path, task):
        import os
        save_dir = os.path.join(results_path, "oracle_progress")
        os.makedirs(save_dir, exist_ok=True)
        xs, ys = zip(*(_extract_xy(ds) for ds in self.old_datasets))
        np.save(os.path.join(save_dir, f"x_task{task}.npy"), np.concatenate(xs))
        np.save(os.path.join(save_dir, f"y_task{task}.npy"), np.concatenate(ys))

    def load_progress(self, results_path, task):
        import os
        super().load_progress(results_path, task)  # teacher = the loaded model
        save_dir = os.path.join(results_path, "oracle_progress")
        x = np.load(os.path.join(save_dir, f"x_task{task}.npy"))
        y = np.load(os.path.join(save_dir, f"y_task{task}.npy"))
        self.old_datasets = [MemoryDataset(x, y, transform=None)]
        print(f"[lwf_oracle] restored {len(y)} old-task images (tasks 0..{task})")
