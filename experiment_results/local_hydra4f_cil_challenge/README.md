# local_hydra4f_cil_challenge

Raw logs and metrics for the local runs on the multidomain10 benchmark using the `ViT_Hydra4f_iNat500`
backbone (4 tokens, one fixed filter each: full, colour, shape, texture; see `PRETRAINING_REPORT.md`), run on
local RTX 5070 Ti / 5060 Ti GPUs. See
[configs/vit_hydra4f_inat500/multidomain10/](../../configs/vit_hydra4f_inat500/multidomain10/) for the configs
and [CIL_LOCAL.md](../../CIL_LOCAL.md) section 9/10 for how they were run.

Each subfolder is one run's `results/vit_hydra4f_inat500/multidomain10/<run>/10/` directory, minus
`models/*.ckpt` (checkpoints, ~2.5GB total across the four `lwf_hydra_v17_*` runs -- not tracked here):

- `lwf_hydra_v17_l1` / `lwf_hydra_v17_l3` / `lwf_hydra_v17_l6` -- LwF-Hydra at lambda 1, 3, 6: every token on
  its own filter, each head CE + lambda x KD from its own old head, answer = average of the 4 heads
- `lwf_hydra_v17_full_l1` -- same code/backbone, `full` token only (plain images, no other heads), lambda 1 --
  control for the architecture alone
- `simplecil_full` / `simplecil_colour` / `simplecil_shape` / `simplecil_texture` -- `simplecil_v3`, frozen
  class-mean prototypes of one token at a time on the *pretrained* backbone (no CIL training)
- `simplecil_lwf_hydra_v17_l1` / `_l3` / `_l6` / `_full_l1` -- `simplecil_v4`, frozen class-mean prototypes of
  the `full` token on each of the above CIL runs' *final trained* backbone (`task9.ckpt`)

Contents of each subfolder:

- `stdout-*.txt` / `stderr-*.txt` -- full console log
- `raw_log-*.txt` -- per-step JSON lines (loss/acc per epoch and test eval); the four `lwf_hydra_v17_*` runs
  also log a `task d TAw / TAg softmax over all classes / TAg softmax per task` line per head after each task
- `results/*.txt` -- the `acc_taw` / `acc_tag` / `forg_taw` / `forg_tag` 10x10 matrices and their per-task
  averages (the `simplecil_v3`/`simplecil_v4` runs don't train a head, so `forg_*` is always 0)
- `figures/` -- last-layer weight/bias plots (the four `lwf_hydra_v17_*` runs only; SimpleCIL has no head)

Summarized findings and comparison tables: [results/analysis/cil_multidomain10/REPORT.md](../../results/analysis/cil_multidomain10/REPORT.md),
sections "ViT_Hydra4f (lambda=1)" onward (lambda sweep and SimpleCIL-on-trained-backbone subsections).
