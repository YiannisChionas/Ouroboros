# local_hydra4f_cil_challenge

Raw logs and metrics for the 6 local runs on the multidomain10 benchmark using the `ViT_Hydra4f_iNat500`
backbone (4 tokens, one fixed filter each: full, colour, shape, texture; see `PRETRAINING_REPORT.md`), run on
local RTX 5070 Ti / 5060 Ti GPUs. See
[configs/vit_hydra4f_inat500/multidomain10/](../../configs/vit_hydra4f_inat500/multidomain10/) for the configs
and [CIL_LOCAL.md](../../CIL_LOCAL.md) section 9 for how they were run.

Each subfolder is one run's `results/vit_hydra4f_inat500/multidomain10/<run>/10/` directory, minus
`models/*.ckpt` (checkpoints, ~830MB total across the two CIL runs -- not tracked here):

- `lwf_hydra_v17_l1` -- LwF-Hydra: every token on its own filter, each head CE + 1x KD from its own old head,
  answer = average of the 4 heads
- `lwf_hydra_v17_full_l1` -- same code/backbone, `full` token only (plain images, no other heads) -- control
  for the architecture alone
- `simplecil_full` / `simplecil_colour` / `simplecil_shape` / `simplecil_texture` -- `simplecil_v3`, frozen
  class-mean prototypes of one token at a time on the pretrained backbone (no training)

Contents of each subfolder:

- `stdout-*.txt` / `stderr-*.txt` -- full console log
- `raw_log-*.txt` -- per-step JSON lines (loss/acc per epoch and test eval); the two `lwf_hydra_v17_*` runs
  also log a `task d TAw / TAg softmax over all classes / TAg softmax per task` line per head after each task
- `results/*.txt` -- the `acc_taw` / `acc_tag` / `forg_taw` / `forg_tag` 10x10 matrices and their per-task
  averages (the `simplecil_v3` runs don't train a head, so `forg_*` is always 0)
- `figures/` -- last-layer weight/bias plots (the two `lwf_hydra_v17_*` runs only; `simplecil_v3` has no head)

Summarized findings and comparison tables: [results/analysis/cil_multidomain10/REPORT.md](../../results/analysis/cil_multidomain10/REPORT.md),
section "ViT_Hydra4f (lambda=1)".
