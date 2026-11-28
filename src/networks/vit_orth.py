"""ViT-Orth — ViT-S/16 with two prefix tokens (cls + dist), both trained on ground truth.

Same architecture as vit-hydra (`VisionTransformerHydra`) with N = 1 distillation token:

    token 0 (cls)  -> head          <- ground truth (CE)
    token 1 (dist) -> heads_dist[0] <- ground truth (CE)

Pretrained from scratch on the 200 mammal classes of iNat-500 (= iNatM-200) by
pretrain_vit_orth.py, with a cross-correlation penalty between the two tokens' features
(w_orth = 0 for the ablation). There is no teacher.

Convolutional-stem variant (Xiao et al. 2021, "Early Convolutions Help Transformers See Better"):
the 16x16 patchify conv is replaced by 4 x [3x3 conv stride 2, BN, ReLU] (48, 96, 192, 384 channels)
+ a 1x1 conv to embed_dim. Same token grid (14x14), same transformer (depth 12 kept).
"""
from torch import nn
from timm.layers import PatchEmbed

from .vit_hydra_tokens import VisionTransformerHydra

__all__ = ['vit_orth_small_patch16_224', 'vit_orth_small_patch16_224_cil',
           'vit_orth_small_convstem_224', 'vit_orth_small_convstem_224_cil']


class ConvStemPatchEmbed(PatchEmbed):
    """PatchEmbed with a convolutional stem (total stride 16) instead of the 16x16 patchify conv."""

    def __init__(self, *args, channels=(48, 96, 192, 384), **kwargs):
        super().__init__(*args, **kwargs)
        assert self.patch_size == (16, 16) and len(channels) == 4
        in_chans = self.proj.in_channels
        embed_dim = self.proj.out_channels
        layers = []
        for c in channels:
            layers += [nn.Conv2d(in_chans, c, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
            in_chans = c
        layers.append(nn.Conv2d(in_chans, embed_dim, 1))
        self.proj = nn.Sequential(*layers)


def vit_orth_small_patch16_224(num_classes=200, drop_path_rate=0.1, **kwargs):
    """ViT-S/16 @224 (DeiT-S config) with 1 cls + 1 dist token, random init."""
    return VisionTransformerHydra(
        img_size=224, patch_size=16, embed_dim=384, depth=12, num_heads=6,
        num_classes=num_classes, drop_path_rate=drop_path_rate,
        num_dist_tokens=1, **kwargs)


def vit_orth_small_patch16_224_cil(pretrained=False, **kwargs):
    """CIL backbone: ViT-Orth S/16 without drop path.

    The pretrained weights are loaded by LLL_Net_VitHydra (approach_args.backbone_weights).
    """
    assert not pretrained, 'vit-orth weights are loaded via approach_args.backbone_weights'
    return vit_orth_small_patch16_224(drop_path_rate=0.0, **kwargs)


def vit_orth_small_convstem_224(num_classes=200, drop_path_rate=0.1, **kwargs):
    """ViT-S @224 with a convolutional stem (14x14 tokens), 1 cls + 1 dist token, random init."""
    return VisionTransformerHydra(
        img_size=224, patch_size=16, embed_dim=384, depth=12, num_heads=6,
        num_classes=num_classes, drop_path_rate=drop_path_rate,
        num_dist_tokens=1, embed_layer=ConvStemPatchEmbed, **kwargs)


def vit_orth_small_convstem_224_cil(pretrained=False, **kwargs):
    """CIL backbone: ViT-Orth S conv-stem without drop path (weights via approach_args.backbone_weights)."""
    assert not pretrained, 'vit-orth weights are loaded via approach_args.backbone_weights'
    return vit_orth_small_convstem_224(drop_path_rate=0.0, **kwargs)
