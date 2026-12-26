from datasets.token_filters import FILTERS, token_view
from .simplecil import Appr as SimpleCIL


class Appr(SimpleCIL):
    """SimpleCIL on one token of ViT_Hydra4f (network LLL_Net_VitHydraViews, "vit_hydra_views": true).

    Same as simplecil (frozen backbone, cosine nearest-prototype); the feature is z_k, the final-norm output of token k,
    which sees every image (prototypes and test) through its own filter in its test form. No linear head is used.

    Approach-specific args (args['approach_args']):
        token:             'full', 'colour', 'shape' or 'texture'
        backbone_weights:  vit_hydra4f_final.pth (read by the trainer)
    """

    def __init__(self, args, model, logger=None, exemplars_dataset=None):
        super().__init__(args, model, logger, exemplars_dataset)
        assert args.get('normalize', 'in1k') == 'in1k', 'token_view expects ImageNet-normalized images'
        k = FILTERS.index(args['approach_args']['token'])
        backbone = self.model.model
        # simplecil reads its features with backbone(images)
        backbone.forward = lambda images: backbone.forward_token(token_view(images, k, training=False), k)
        print(f'SimpleCIL on token {k} ({FILTERS[k]})', flush=True)
