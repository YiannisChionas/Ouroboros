# Pretraining ViT-S on a local GPU

Single-token ViT-S/16 from scratch on iNat-500 (+ any added classes) with `src/pretrain_vit_small.py`
(DeiT-S recipe, 300 epochs). Written for a desktop with an RTX 5070 Ti (16 GB) on Windows; works the same on
Linux. No SLURM: the script checkpoints by itself and resumes when re-run.

## 1. Environment

**WSL2 (Ubuntu) is recommended** on Windows: dataloader workers start much faster than on native Windows and the
commands below are identical to Linux. Native Windows works too (use `python` from an Anaconda Prompt / PowerShell).

The RTX 50 series (Blackwell) needs PyTorch built for **CUDA 12.8**. Same package versions as the HPC, other wheels:

```bash
conda create -n ouroboros python=3.10 -y
conda activate ouroboros
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
```

The last line must print `2.7.1+cu128 True NVIDIA GeForce RTX 5070 Ti`. On WSL2 only the Windows NVIDIA driver is
needed (no CUDA toolkit inside Ubuntu).

## 2. Data

Download iNat-500 (~33 GB, list-file layout: `images/`, `train.txt`, `test.txt`, `classes.txt`). On WSL2 keep it
inside the Linux filesystem (e.g. `~/data`), not under `/mnt/c`: reading many small files across the boundary is
very slow.

```bash
hf download YiannisChionas/iNat-500 --repo-type dataset --local-dir ~/data/inat500
```

Added classes: put their images under `images/<Species_name>/`, append their lines to `train.txt` / `test.txt`
(`images/<Species_name>/<file>.jpg <class id>`, ids continuing after 499, no spaces in paths) and their names to
`classes.txt` (one name per line, line number = class id).

Then make the pre-resized copy (shorter side 256). Full-size JPEG decoding is the bottleneck of a 6-core CPU; the
copy is resumable and copies the list files:

```bash
python src/resize_dataset.py --src ~/data/inat500 --dst ~/data/inat500_256 --size 256 --workers 10
```

## 3. Check throughput and memory (1–2 minutes)

```bash
python src/pretrain_vit_small.py --data ~/data/inat500_256 --output-dir results/pretraining/vit_small_inat500 --benchmark
```

Prints the dataloader speed (images/s with `--num-workers`, default 8) and the GPU training-step speed plus peak
memory, then exits.
- If the dataloader is far below the GPU speed, try `--num-workers 10` (the 5600X has 12 threads); the CPU is the
  expected bottleneck.
- If the GPU step runs out of memory: `--micro-batch 128` (gradient accumulation, the effective batch stays 256).

## 4. Train

```bash
python src/pretrain_vit_small.py --data ~/data/inat500_256 --output-dir results/pretraining/vit_small_inat500 --num-workers 10
```

- All classes in `train.txt` are used; `--num-classes N` keeps only ids < N.
- Progress every 50 steps (loss, lr, img/s, % of time waiting for data), test top-1/top-5 every 10 epochs; everything
  is also appended to `results/pretraining/vit_small_inat500/log.txt`.
- **Stop any time with Ctrl+C** (checkpoint saved); a crash or reboot loses at most 30 minutes (`--ckpt-minutes`).
  Re-run the same command to continue.
- At the end: `vit_small_final.pth` (full model state dict, head included; loads into timm `vit_small_patch16_224`
  with `num_classes` = the number of pretraining classes).

Rough time: 300 epochs × (number of train images) / (img/s from the benchmark). With iNat-500 (200k train images)
at ~800 img/s that is ~21 h.

## 5. Quick smoke test (optional, minutes)

```bash
python src/pretrain_vit_small.py --data ~/data/inat500_256 --output-dir results/pretraining/smoke --max-per-class 5 --epochs 2 --batch-size 32 --micro-batch 32 --eval-every 1 --log-every 1
```
