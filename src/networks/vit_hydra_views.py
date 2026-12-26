"""ViT-Hydra with one input view per token: one shared ViT backbone, K tokens, K heads (ViT_Hydra4f).

Token k is always given view k of an image (e.g. datasets/token_filters.py). The views have different patches, so
each token has its own pass through the backbone and the tokens never attend to each other. The model does not know
what the views are: the caller prepares them.
"""
import torch
from timm.layers import trunc_normal_
from timm.models.vision_transformer import VisionTransformer
from torch import nn


class VisionTransformerHydraViews(VisionTransformer):
    """cls_token [K, 1, D] and heads[k], one per view; blocks and pos_embed (its cls entry included) are shared."""

    def __init__(self, num_tokens=4, num_classes=1000, **kwargs):
        super().__init__(num_classes=0, **kwargs)
        assert self.global_pool == 'token' and self.num_prefix_tokens == 1
        self.cls_token = nn.Parameter(torch.empty(num_tokens, 1, self.embed_dim))
        trunc_normal_(self.cls_token, std=0.02)
        self.heads = nn.ModuleList([nn.Linear(self.embed_dim, num_classes) for _ in range(num_tokens)])
        for h in self.heads:
            trunc_normal_(h.weight, std=0.02)
            nn.init.zeros_(h.bias)

    def forward_token(self, view, k):
        """z_k: final-norm feature of token k on its view [B, 3, H, W] -> [B, D]."""
        x = self.patch_embed(view)
        x = torch.cat([self.cls_token[k:k + 1].expand(x.shape[0], -1, -1), x], dim=1)
        x = self.norm_pre(self.pos_drop(x + self.pos_embed))
        return self.norm(self.blocks(x))[:, 0]

    def forward_view(self, view, k):
        """Logits of head k on its view [B, 3, H, W] -> [B, num_classes]."""
        return self.heads[k](self.forward_token(view, k))

    def forward(self, views):
        """views: one [B, 3, H, W] per token, in token order -> logits of all heads [B, K, num_classes]."""
        assert len(views) == len(self.heads)
        return torch.stack([self.forward_view(v, k) for k, v in enumerate(views)], dim=1)


def vit_hydra4_small_patch16_224(num_classes=1000, drop_path_rate=0.0, **kwargs):
    return VisionTransformerHydraViews(num_tokens=4, img_size=224, patch_size=16, embed_dim=384, depth=12,
                                       num_heads=6, num_classes=num_classes, drop_path_rate=drop_path_rate, **kwargs)


def vit_hydra4_small_patch16_224_cil(pretrained=False, **kwargs):
    """CIL backbone, no drop path. LLL_Net_VitHydraViews loads the weights (approach_args.backbone_weights)."""
    assert not pretrained, 'ViT_Hydra4f weights are loaded via approach_args.backbone_weights'
    return vit_hydra4_small_patch16_224(drop_path_rate=0.0, **kwargs)
