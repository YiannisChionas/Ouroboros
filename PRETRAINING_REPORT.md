# iNat-500 ViT-S/16 pretraining — run report

Follow-up to [PRETRAINING.md](PRETRAINING.md): the actual run, on a desktop with an
RTX 5070 Ti + RTX 5060 Ti (dual-GPU, added after PRETRAINING.md was written), 2026-12-16/17.

## Environment

Dedicated `ouroboros` conda env (python 3.10), `requirements.txt` installed with the
`cu128` extra index. Verified: `torch 2.7.1+cu128`, `torch.cuda.is_available() == True`,
`torch.cuda.get_device_name() == 'NVIDIA GeForce RTX 5070 Ti'`.

Two existing envs on this machine had mismatched or broken torch installs and were left
alone: `SDG` (torch 2.11.0+cu128, works, but not the pinned version) and `clvenv` (torch
2.12.0.dev+cu128, a nightly build that crashes the Python process on `import torch` with
no traceback — broken, not debugged further since `ouroboros` was the point anyway).

`torch.cuda.device_count()` is 2 (both GPUs visible), but `src/pretrain_vit_small.py` is
single-GPU by design (its own docstring says so) — it just takes the default device, no
`DataParallel`/`DistributedDataParallel`. Training only ever used the 5070 Ti.

## Data

Downloaded the full `YiannisChionas/iNat-500` dataset (250,000 images, ~33GB) from the
Hugging Face Hub into `C:\Users\yiann\Code\CL\data\iNat-500` (that folder already had the
dataset's metadata -- list files, README, `attributions.csv` -- left over from staging the
original upload; only the `images/` tree needed fetching).

`huggingface_hub`'s own downloader errors on this machine with
`TypeError: Decompressor.decompress() got an unexpected keyword argument 'output_buffer_limit'`
on gzip-compressed small text files (an `httpx2` library bug, unrelated to this repo) --
worked around by restricting `snapshot_download` to `allow_patterns=['images/*']` only,
since the metadata files were already present locally and images aren't gzip-compressed in
transit. The download needed three resume passes (network hiccups / deliberate pauses);
`snapshot_download` resumes cleanly each time.

Made the pre-resized 256px copy per PRETRAINING.md step 2:
```
python src/resize_dataset.py --src <iNat-500> --dst <iNat-500_256> --size 256 --workers 10
```

## Benchmark

```
python src/pretrain_vit_small.py --data <iNat-500_256> --output-dir results/pretraining/vit_small_inat500 --benchmark --num-workers 10
```
- Dataloader alone: **2061 img/s** (10 workers; only 1297 img/s at the default 8, so bumping
  workers was worth it on this 12-thread CPU, matching PRETRAINING.md's suggestion).
- GPU training step alone: **1410 img/s**, peak memory **8.5 GiB** (plenty of headroom on
  the 16GB card -- no `--micro-batch` needed under normal conditions, see below).

With the dataloader ahead of the GPU, training is GPU-bound as intended.

## Training

```
python src/pretrain_vit_small.py --data <iNat-500_256> --output-dir results/pretraining/vit_small_inat500 --num-workers 10
```

Two interruptions, both resumed cleanly from `checkpoint.pth` with the same command:

1. **CUDA out of memory at epoch 37.** Cause: an unrelated local Ollama (`llama-server.exe`)
   process was running a model split across *both* GPUs, holding ~8-9GB on the 5070 Ti on
   top of training's own ~8.5GB peak -- pushing total usage over the 16GB limit. Fixed by
   limiting Ollama to the 5060 Ti only; resumed from the epoch-37 checkpoint with the 5070
   Ti entirely free. No further OOMs for the remaining ~260 epochs.
2. **Manual pause at epoch 278** (overnight stop). `kill -2` (SIGINT) was used rather than a
   plain `kill` (SIGTERM), since the script only catches `KeyboardInterrupt` for its graceful
   checkpoint save -- SIGTERM doesn't trigger that path (though periodic `--ckpt-minutes`
   saves would have caught most of it regardless). Resumed the next day at epoch 279.

Throughout the actual run (not the isolated benchmark), steady-state speed was ~1280-1320
img/s with 0% dataloader wait -- consistent with the benchmark's GPU-bound prediction.

## Results

Final epoch (300): **top-1 71.36%, top-5 88.15%** on the iNat-500 test set.
(Peak was marginally higher a few epochs earlier -- epoch 279: top-1 71.54%, top-5 88.34% --
within normal fluctuation near the end of cosine decay; the saved weights are from the final
epoch, as the script always does.)

Outputs in `results/pretraining/vit_small_inat500/` (gitignored, not committed -- see
`vit_small_final.pth`'s size alone, 87MB, let alone the 250MB `checkpoint.pth`):
`checkpoint.pth`, `vit_small_final.pth`, `log.txt`.

## Released model

Pushed to the Hugging Face Hub, following `timm`'s `<arch>.<dataset_tag>` naming
convention (checked against `timm.list_models('vit_small_patch16_224*', pretrained=True)`,
which lists `vit_small_patch16_224.augreg_in1k` etc. for the IN-1k-pretrained variants):

**[`YiannisChionas/vit_small_patch16_224.inat500`](https://huggingface.co/YiannisChionas/vit_small_patch16_224.inat500)**
(private repo), both `safetensors` and `pytorch_model.bin`, via `timm.models.push_to_hf_hub`.

```python
import timm
model = timm.create_model("hf-hub:YiannisChionas/vit_small_patch16_224.inat500", pretrained=True)
```

One snag worth noting for next time: `push_to_hf_hub`'s `model_card['details']` dict treats
a key literally named `"Dataset"` specially -- it tries to turn its value into the README's
YAML `datasets:` frontmatter field. A free-text description under that exact key (especially
one containing a colon) breaks YAML parsing (`"datasets.0" must be a string`). Fixed by
naming the key `"Pretraining data"` instead, which goes through the plain Markdown-bullet
path.

## Open check (review 2026-12-17) -- confirmed and fixed

The pushed `config.json` did have the problem the check predicted: it carried the default
`augreg_in21k_ft_in1k` `pretrained_cfg` (mean=std=(0.5, 0.5, 0.5), and a misleading
`"tag": "augreg_in21k_ft_in1k"`, both leftover from the plain `timm.create_model('vit_small_patch16_224', pretrained=False, ...)`
call used before loading the trained weights), while this run actually trained with
`IMAGENET_DEFAULT_MEAN/STD`. Fixed by uploading a corrected `config.json` (ImageNet mean/std,
`tag` removed, nested `num_classes` corrected from 1000 to 500) to the same Hub repo. Verified:
`timm.data.resolve_data_config(model=timm.create_model("hf-hub:YiannisChionas/vit_small_patch16_224.inat500", pretrained=True))`
now returns the correct ImageNet mean/std.
