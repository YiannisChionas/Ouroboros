import torch
from torch import nn
from copy import deepcopy


class LLL_Net_VitHydraViews(nn.Module):
    """vit_hydra_views backbone (K tokens, one pass and one input view per token) + K linear heads per task for CIL.

    heads[t][k]: head of token k for task t. The views are prepared by the approach: this class does not know them.
    The pretraining heads of the backbone are dropped. The backbone stays trainable.
    """

    def __init__(self, model, backbone_weights_path=None):
        super().__init__()
        self.model = model
        self.out_size = model.num_features
        self.num_tokens = model.cls_token.shape[0]
        self.model.heads = nn.ModuleList()

        if backbone_weights_path is not None:
            weights = torch.load(backbone_weights_path, map_location='cpu')
            self.model.load_state_dict({k: v for k, v in weights.items() if not k.startswith('heads.')})
            print(f'Loaded vit-hydra-views backbone weights from {backbone_weights_path}')
        else:
            print('vit-hydra-views backbone randomly initialized')

        self.heads = nn.ModuleList()
        self.task_cls = []
        self.task_offset = []

    def add_head(self, num_outputs):
        self.heads.append(nn.ModuleList([nn.Linear(self.out_size, num_outputs) for _ in range(self.num_tokens)]))
        self.task_cls = torch.tensor([h[0].out_features for h in self.heads])
        self.task_offset = torch.cat([torch.LongTensor(1).zero_(), self.task_cls.cumsum(0)[:-1]])

    def forward_view(self, view, k):
        """Token k on its view [B, 3, H, W] -> list of logits, one [B, classes] per task."""
        assert len(self.heads) > 0, "No heads added yet"
        z = self.model.forward_token(view, k)
        return [h[k](z) for h in self.heads]

    def get_copy(self):
        return deepcopy(self.state_dict())

    def set_state_dict(self, state_dict):
        self.load_state_dict(deepcopy(state_dict))

    def freeze_all(self):
        for param in self.parameters():
            param.requires_grad = False

    def freeze_bn(self):
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
