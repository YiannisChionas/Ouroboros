"""Fixed image filters, one per token of a ViT-Hydra (ViT_Hydra4f), applied to a batch of images on its device.

    full     the image itself
    colour   strong blur: colours and coarse layout, no detail
    shape    greyscale edges of a blurred image: main outlines, no colour, little fine texture
    texture  greyscale, 32-pixel tiles shuffled: local patterns, no colour, no global layout

Token k must get filter k everywhere: pretraining, CIL and test.
"""
import torch
import torch.nn.functional as F
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

FILTERS = ('full', 'colour', 'shape', 'texture')   # order = token order

COLOUR_SIGMA = 12.0   # pixels at 224
SHAPE_SIGMA = 2.5
TEXTURE_TILE = 32


def blur(x, sigma):
    """Separable Gaussian blur (reflect padding)."""
    r = int(3 * sigma + 0.5)
    k = torch.exp(-torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    k = (k / k.sum()).expand(x.shape[1], 1, -1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k[:, :, None, :], groups=x.shape[1])
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='reflect'), k[:, :, :, None], groups=x.shape[1])


def grey(x):
    return (x * x.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)


def shape(x):
    """Sobel magnitude of the blurred grey image, scaled by its maximum (floor: a flat image stays dark)."""
    g = F.pad(blur(grey(x), SHAPE_SIGMA), (1, 1, 1, 1), mode='replicate')
    k = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3)
    m = (F.conv2d(g, k) ** 2 + F.conv2d(g, k.transpose(2, 3)) ** 2).sqrt()
    return (m / m.amax((2, 3), keepdim=True).clamp_min(0.05)).expand(-1, 3, -1, -1)


def texture(x, random_order):
    """random_order: a new tile order per image (training; a fixed one could be undone through the position
    embeddings). Otherwise one fixed order for all images (test)."""
    tiles = F.unfold(grey(x), TEXTURE_TILE, stride=TEXTURE_TILE)
    n = tiles.shape[2]
    if random_order:
        order = torch.rand(len(x), n, device=x.device).argsort(1)
    else:
        order = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(x.device).expand(len(x), n)
    tiles = tiles.gather(2, order[:, None].expand_as(tiles))
    return F.fold(tiles, x.shape[-2:], TEXTURE_TILE, stride=TEXTURE_TILE).expand(-1, 3, -1, -1)


@torch.no_grad()
def token_view(images, k, training):
    """View of token k: images normalized with the ImageNet mean / std [B, 3, H, W] -> same shape and normalization."""
    name = FILTERS[k]
    if name == 'full':
        return images
    mean = images.new_tensor(IMAGENET_DEFAULT_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_DEFAULT_STD).view(1, 3, 1, 1)
    x = images * std + mean
    x = {'colour': lambda: blur(x, COLOUR_SIGMA), 'shape': lambda: shape(x),
         'texture': lambda: texture(x, training)}[name]()
    return (x - mean) / std
