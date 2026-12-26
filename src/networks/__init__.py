from torchvision import models as tv_models
from timm import models as timm_models

from .deit_original import VisionTransformerDistilled, deit_small_distilled_patch16_224_cil, deit_base_distilled_patch16_224_cil
from .vit_dist import VisionTransformerDistilledCIL, vit_small_patch16_224_dist, vit_base_patch16_224_dist, vit_base_patch16_224_dist_in1k
from .vit_prompt import ViT_Prompt, vit_small_patch16_224_prompt, vit_base_patch16_224_prompt
from .vit_hydra_tokens import VisionTransformerHydra, vit_hydra_base_patch16_224_cil
from .vit_hydra_views import VisionTransformerHydraViews, vit_hydra4_small_patch16_224_cil
from .vit_orth import vit_orth_small_patch16_224_cil, vit_orth_small_convstem_224_cil

# available torchvision models
tvmodels = [
            'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'resnext50_32x4d', 'resnext101_32x8d',
            'wide_resnet50_2', 'wide_resnet101_2'
           ]

# available timm models
timmmodels = ['vit_base_patch16_224.orig_in21k', 'vit_base_patch16_224.augreg_in21k', 'vit_base_patch16_224.augreg_in1k', 'vit_small_patch16_224.augreg_in1k', 'resnet50.a1_in1k','resnetv2_101x1_bit.goog_in21k', 'hf-hub:YiannisChionas/vit_small_patch16_224.inat500']

# DeiT / ViT-dist / ViT-prompt feature extractor overrides
allmodels = tvmodels + timmmodels + ['deit_small_distilled_patch16_224_cil', 'deit_base_distilled_patch16_224_cil', 'vit_small_patch16_224_dist', 'vit_base_patch16_224_dist', 'vit_base_patch16_224_dist_in1k', 'vit_small_patch16_224_prompt', 'vit_base_patch16_224_prompt', 'vit_hydra_base_patch16_224_cil', 'vit_hydra4_small_patch16_224_cil', 'vit_orth_small_patch16_224_cil', 'vit_orth_small_convstem_224_cil']

def set_model_head_var(model):
    # ResNet
    if type(model) == tv_models.ResNet:
        model.head_var = 'fc'
    elif type(model) == timm_models.resnet.ResNet:
        model.head_var = 'fc'
    elif type(model) == timm_models.resnetv2.ResNetV2:
        model.head_var = "head.fc"
    # ViT (plain timm)
    elif type(model) == timm_models.vision_transformer.VisionTransformer:
        model.head_var = 'head'
    # DeiT pretrained (VisionTransformerDistilled) or ViT+noise dist_token (VisionTransformerDistilledCIL)
    elif type(model) in (VisionTransformerDistilled, VisionTransformerDistilledCIL):
        model.head_var = 'head'
    # ViT with prompt pool
    elif type(model) == ViT_Prompt:
        model.head_var = 'head'
    # vit-hydra (1 cls + N dist tokens)
    elif type(model) == VisionTransformerHydra:
        model.head_var = 'head'
    # vit-hydra with one pass and one input view per token (ViT_Hydra4f)
    elif type(model) == VisionTransformerHydraViews:
        model.head_var = 'heads'
    else:
        raise ModuleNotFoundError