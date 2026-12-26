import torch
from .simplecil_v3 import Appr as SimpleCIL_v3


class Appr(SimpleCIL_v3):
    """simplecil_v3 (SimpleCIL on one token of ViT_Hydra4f, with its own filter) on the backbone of a CIL checkpoint.

    The backbone weights (`model.*`) are loaded from a checkpoint saved by the trainer (LLL_Net_VitHydraViews
    state_dict, e.g. results/.../models/task9.ckpt); its CIL heads are ignored.

    Approach-specific args (args['approach_args']):
        token:         'full', 'colour', 'shape' or 'texture'
        backbone_ckpt: path to the checkpoint (relative to the working directory)
    """

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        ckpt_path = args['approach_args']['backbone_ckpt']
        state = torch.load(ckpt_path, map_location='cpu')
        backbone = {k[len('model.'):]: v for k, v in state.items() if k.startswith('model.')}
        model.model.load_state_dict(backbone)
        print(f"Loaded backbone ({len(backbone)} tensors) from {ckpt_path}", flush=True)
        super().__init__(args, model, logger, exemplars_dataset)
