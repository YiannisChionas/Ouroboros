# local_inat500_cil_challenge

Raw logs and metrics for the 17 local runs (8 CIL runs + 9 `simplecil_v2` runs) on the multidomain10
benchmark, backbone `hf-hub:YiannisChionas/vit_small_patch16_224.inat500`, run on local RTX 5070 Ti / 5060 Ti
GPUs. See [configs/vit_small_inat500/multidomain10/](../../configs/vit_small_inat500/multidomain10/) for the
configs and [CIL_LOCAL.md](../../CIL_LOCAL.md) for how they were run.

Each subfolder is one run's `results/vit_small_inat500/multidomain10/<run>/10/` directory, minus
`models/*.ckpt` (checkpoints, ~3.6GB total across all runs -- not tracked here):

- `stdout-*.txt` / `stderr-*.txt` -- full console log
- `raw_log-*.txt` -- per-step JSON lines (loss/acc per epoch and test eval)
- `results/*.txt` -- the `acc_taw` / `acc_tag` / `forg_taw` / `forg_tag` 10x10 matrices and their per-task
  averages
- `figures/` -- last-layer weight/bias plots (CIL runs only; `simplecil_v2` runs don't train a head)

`joint_v3` has two timestamped sets of files: it was cut off mid-run after task 7 (no crash, the process was
torn down) and resumed from its `task7.ckpt` checkpoint, so its directory holds both the first partial run and
the resumed completion.

Summarized findings and comparison tables: [results/analysis/cil_multidomain10/REPORT.md](../../results/analysis/cil_multidomain10/REPORT.md).
