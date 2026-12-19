import torch

from .simplecil import Appr as SimpleCIL


class Appr(SimpleCIL):
    """SimpleCIL on the backbone of a finished CIL run.

    Same as simplecil (frozen backbone, cosine nearest-prototype), but the backbone weights are first loaded from
    a CIL checkpoint saved by the trainer (LLL_Net state_dict, e.g. results/.../models/task9.ckpt). Only the
    backbone ("model.*") is loaded; the run's heads are ignored.

    Approach-specific args (args['approach_args']):
        backbone_ckpt: path to the checkpoint (relative to the working directory)
    """

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        super().__init__(args, model, logger, exemplars_dataset)
        ckpt_path = args['approach_args']['backbone_ckpt']
        state = torch.load(ckpt_path, map_location='cpu')
        backbone = {k[len('model.'):]: v for k, v in state.items() if k.startswith('model.')}
        self.model.model.load_state_dict(backbone, strict=True)
        print(f"Loaded backbone ({len(backbone)} tensors) from {ckpt_path}", flush=True)
