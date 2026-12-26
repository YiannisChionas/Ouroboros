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

## ViT_Hydra4f_iNat500

Follow-up run, same `ouroboros` env, same iNat-500 data, 2026-12-23/26. ViT-S/16 with 4 tokens/heads on one
shared backbone (`src/networks/vit_hydra_views.py`); each token sees the image through its own fixed filter
(`src/datasets/token_filters.py`): full, colour (strong blur), shape (greyscale edges), texture (greyscale,
shuffled 32px tiles). All 4 trained on every image with the ground truth, loss = mean of the 4 cross-entropies.

### Benchmark

```
python src/pretrain_vit_hydra4f.py --data <iNat-500_256> --output-dir results/pretraining/ViT_Hydra4f_iNat500 --num-workers 10 --benchmark
```
- GPU training step alone (all 4 views): **324 img/s**, peak memory **8.7 GiB**. The plain ViT-S run measured
  1410 img/s and 8.5 GiB: 4.35x slower, as expected for 4 passes per image; the memory is the same because the views
  run one after the other. (Corrected 2026-12-26: 325 img/s was the estimate for this run in PRETRAINING.md, not the
  speed of the plain ViT-S.)
- Dataloader alone: **132 img/s at 10 workers** -- far below the GPU number, unlike the plain ViT-S run where
  the dataloader was comfortably ahead. See below; this number was misleading in two different ways before the
  real bottleneck was found.

### Interruptions / debugging before training started

The dataloader benchmark result (132 img/s at 10 workers) implied the run would be dataloader-bound at roughly
60,000,000 / 132 / 3600 ≈ 126h instead of the ViT-S-derived ~51h estimate, so training was not started
immediately (per PRETRAINING.md's "report before starting" rule for a much-slower-than-estimated benchmark).

1. **First hypothesis: too many workers.** Re-benchmarking at 6 workers gave 1689 img/s -- seemingly confirming
   10 workers oversubscribed the 12-core CPU. Training was started at `--num-workers 6`, but real sustained
   throughput was only ~90-107 img/s with 65-71% `data_wait`, and live CPU usage during the run was only
   ~16-19% (checked via `Get-Counter`) -- not CPU-bound at all, contradicting the oversubscription theory.
2. **Real cause: the data lived on a spinning HDD.** `<iNat-500_256>` had been moved to `E:\Datasets` in an
   earlier session (after the plain ViT-S run, when it looked "done for now"). `Get-PhysicalDisk` confirmed
   `E:` is disk 1, a `TOSHIBA DT01ACA100` (`MediaType: HDD`), not the `CT1000BX500SSD1` SSD backing `C:`. Random
   reads across 200,000 shuffled small files on a mechanical disk are IOPS-bound regardless of worker count or
   CPU headroom; the earlier 6-worker 1689 img/s benchmark reading was very likely an OS page-cache artifact
   from files touched moments before by the 10-worker benchmark, not real sustained throughput.
3. **Fix: copied the dataset to the SSD** (`robocopy E:\Datasets\iNat-500_256 C:\Users\yiann\data\iNat-500_256
   /E /MT:16`, 250,004 files / 8.7GB, 0 failures -- note: Git Bash mis-translates robocopy's `/E` flag into a
   bogus `E:/` path argument unless run with `MSYS_NO_PATHCONV=1`). Re-benchmarking from the SSD copy still
   gave inconsistent short-burst numbers across worker counts (196 img/s at 6 workers, 986 at 4, 1921 at 8,
   2571 at 10) -- these short 25-batch bursts are not reliable once the bottleneck is subtle, so the real test
   was sustained throughput in an actual training run rather than the benchmark's burst measurement.
4. **Actual fix: 4 workers, from the SSD.** Real training with `--num-workers 4` sustained **~315-324 img/s at
   0% `data_wait`** over hundreds of logged steps -- fully GPU-bound, matching the 324 img/s GPU-alone number.
   No further changes needed; this is the configuration the full run used throughout.

### Training

```
python src/pretrain_vit_hydra4f.py --data C:\Users\yiann\data\iNat-500_256 --output-dir results/pretraining/ViT_Hydra4f_iNat500 --num-workers 4
```

Ran all 300 epochs in one uninterrupted session (~2.2 days), no OOMs, no crashes. Steady-state ~315-324 img/s
at 0% `data_wait` throughout, GPU utilization ~98-99%, peak memory ~10.6-11.3 GiB (higher than the 8.7 GiB
benchmark figure -- the benchmark doesn't include the optimizer states / eval pass that the full run also
holds in memory).

### Results

Test-set top-1 / top-5 at selected epochs, `full` head vs the plain ViT-S/16 run (same backbone architecture,
single view) at the same epoch:

| Epoch | Hydra4f `full` | Hydra4f `colour` | Hydra4f `shape` | Hydra4f `texture` | Hydra4f `average`-of-4 | Plain ViT-S |
|---|---|---|---|---|---|---|
| 50 | 41.62 / 67.11 | 22.55 / 45.93 | 9.74 / 25.95 | 18.82 / 40.62 | 39.38 / 63.78 | 42.41 / 68.09 |
| 100 | 59.42 / 82.03 | 33.48 / 58.85 | 21.46 / 44.47 | 34.70 / 60.86 | 56.76 / 78.97 | 59.46 / 81.81 |
| 150 | 67.98 / 87.05 | 39.60 / 65.52 | 31.40 / 57.00 | 45.59 / 70.92 | 65.00 / 84.40 | 66.48 / 85.93 |
| 200 | 72.10 / 89.40 | 44.30 / 69.77 | 40.07 / 66.05 | 52.41 / 76.89 | 69.59 / 87.15 | 69.36 / 87.19 |
| 250 | 74.38 / 90.41 | 47.39 / 72.16 | 44.23 / 69.50 | 56.23 / 79.43 | 71.93 / 88.38 | 70.98 / 88.21 |
| 300 | **75.12 / 90.73** | 48.75 / 73.30 | 45.96 / 71.10 | 57.71 / 80.45 | 72.97 / 88.76 | 71.36 / 88.15 |

`full` was slightly behind plain ViT-S through epoch ~150, then pulled ahead from epoch 200 on and finished
+3.76 / +2.58 points better (75.12/90.73 vs 71.36/88.15) -- training alongside the three degraded-view heads
on a shared backbone did not hurt (and plausibly helped, acting as auxiliary regularization/augmentation) the
main head's final accuracy. The `average`-of-4-softmaxes output also beats plain ViT-S on top-1 (72.97 vs
71.36) and is roughly tied on top-5 (88.76 vs 88.15), despite each individual degraded-view head (colour/
shape/texture) scoring far lower on its own, as expected since they only ever see a degraded view of the image.

Outputs in `results/pretraining/ViT_Hydra4f_iNat500/` (gitignored, not committed): `checkpoint.pth` (257MB),
`vit_hydra4f_final.pth` (86MB), `log.txt`.
