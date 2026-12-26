# Issue: head accuracies in `tokens.md` don't match the pretraining log

`CIL_LOCAL.md` section 9A requires the head accuracies reported by `analyze_hydra4f_tokens.py` to match the
pretraining log at epoch 300 "to a few hundredths". They don't -- the gap is much larger, especially for
`shape`. Steps B and C were **not started** pending this.

## The numbers

| Head | Pretraining log (`ep 299 test`, `results/pretraining/ViT_Hydra4f_iNat500/log.txt`) | `tokens.md` ("Heads on iNat-500 test") | Diff |
|---|---|---|---|
| full | 75.12 | 75.01 | -0.11 |
| colour | 48.75 | 47.39 | **-1.36** |
| shape | 45.96 | 43.22 | **-2.74** |
| texture | 57.71 | 57.50 | -0.21 |
| average | 72.97 | 72.84 | -0.13 |

## Ruled out

- **Wrong/stale checkpoint**: `analyze_hydra4f_tokens.py --weights` defaults to
  `results/pretraining/ViT_Hydra4f_iNat500/vit_hydra4f_final.pth`, the file this run actually used (not
  overridden); `load_state_dict` succeeded with no missing/unexpected key errors.
- **Transform mismatch**: both scripts use the exact same `test_transform()` (imported from
  `pretrain_vit_small.py`: `Resize(256, BICUBIC)` + `CenterCrop(224)` + ImageNet normalize).
- **Precision mismatch**: both use `torch.autocast(..., dtype=torch.bfloat16)` around the forward pass.
- **Architecture/cross-token attention**: `VisionTransformerHydraViews.forward()` (used by the pretraining
  script's `evaluate()`, as `model(views)`) is `torch.stack([self.forward_view(v, k) for k, v in
  enumerate(views)], dim=1)` -- mathematically the same per-token computation as
  `analyze_hydra4f_tokens.py`'s `token_layers(hydra, v, k)` + `hydra.heads[k](z[-1])`. Tokens never attend to
  each other (confirmed in `vit_hydra_views.py`'s own docstring), so there's no missing interaction either.
- **`token_view(..., training=False)`**: used identically in both scripts for eval-time filtering.

## Only difference found (not confirmed as the cause)

`analyze_hydra4f_tokens.py --batch-size` defaults to **128**, vs the pretraining eval's **256**. There's no
batchnorm in this model (pure LayerNorm + self-attention, each sample independent), so batch size shouldn't
change results mathematically -- but different batch sizes can select different low-level attention kernels
under bf16 autocast, which could introduce small rounding differences. This would plausibly explain a few
tenths of a point, not `shape`'s -2.74.

## Status

Not resolved. `tokens.json` / `tokens.md` are committed as-is (the distance/CKA tables don't depend on the
head-accuracy check and may still be useful), but the "Heads on iNat-500 test" numbers in `tokens.md` should
not be trusted/reported until this is understood -- they may indicate a real bug in either script's forward
pass, or might just be batch-size-dependent bf16 noise. Next step: re-run `analyze_hydra4f_tokens.py` with
`--batch-size 256` to isolate whether that alone closes the gap.
