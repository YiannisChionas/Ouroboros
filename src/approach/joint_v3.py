import timm.optim

from .joint import Appr as Joint


class Appr(Joint):
    """Joint v3 = joint (v2) with the optimizer of the config (timm create_optimizer_v2, as lwf_v2 / finetuning)
    instead of the hard-coded SGD, so the upper bound uses the same recipe as the CIL runs (e.g. Adam lr 1e-4).

    Also: the per-task epoch state (optimizer, scheduler, best model, best loss under joint_epoch_ckpt/) is only
    written when the task is split over several jobs (stop_epoch < nepochs). A task trained in one go never needs it,
    and with Adam it is ~3x the model size per task.
    """

    def _get_optimizer(self):
        params = [p for p in self.model.parameters() if p.requires_grad]
        extra = {'nesterov': False} if self.optimizer_name == 'sgd' else {}
        return timm.optim.create_optimizer_v2(params, opt=self.optimizer_name, lr=self.lr,
                                              weight_decay=self.weight_decay, momentum=self.momentum, **extra)

    def train_loop(self, task, trn_loader, val_loader, start_epoch=0, stop_epoch=0):
        self._partial_job = stop_epoch not in (0, self.nepochs)
        super().train_loop(task, trn_loader, val_loader, start_epoch=start_epoch, stop_epoch=stop_epoch)

    def _save_optimizer_state(self, task):
        if self._partial_job:
            super()._save_optimizer_state(task)

    def _save_scheduler_state(self, task, scheduler):
        if self._partial_job:
            super()._save_scheduler_state(task, scheduler)

    def _save_best_loss(self, task, best_loss):
        if self._partial_job:
            super()._save_best_loss(task, best_loss)

    def _save_best_model(self, task, best_model):
        if self._partial_job:
            super()._save_best_model(task, best_model)
