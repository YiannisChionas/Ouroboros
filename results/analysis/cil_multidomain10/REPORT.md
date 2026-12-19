# CIL runs on multidomain10 (iNat-500 ViT-S/16 backbone)

Three of the four local runs described in [CIL_LOCAL.md](../../../CIL_LOCAL.md) finished (`joint_v3` is still
running as of this report -- see `results/vit_small_inat500/multidomain10/joint_v3/10/` once it completes).
All start from the same backbone (`hf-hub:YiannisChionas/vit_small_patch16_224.inat500`), Adam 1e-4 cosine to
1e-6, 50 epochs/task, batch 64, 5-epoch head warm-up.

| Run | Approach | What it is | Wall time |
|---|---|---|---|
| `finetuning` | `finetuning` | Lower bound: current task only, no protection of old tasks | 21.6 h |
| `lwf_v2_l1` | `lwf_v2` | LwF, KD on the current task's images, lambda 1, T 2 | 20.3 h |
| `lwf_oracle_l1` | `lwf_oracle` | LwF with KD on the **old tasks'** images (no old labels), lambda 1, T 2 | 15.0 h |

(finetuning and lwf_v2_l1 ran concurrently on separate GPUs with `num_workers: 8` each, oversubscribing a
12-core CPU -- see the fix below. lwf_oracle_l1 ran after lowering `num_workers` to 4, which is consistent with
its shorter wall time despite doing more work per step than lwf_v2.)

## Final average accuracy (after all 10 tasks)

| Run | Avg TAw | Avg TAg |
|---|---|---|
| finetuning | 59.79% | 39.39% |
| lwf_v2_l1 | 60.64% | 39.59% |
| lwf_oracle_l1 | **72.97%** | **58.91%** |

## Final per-domain accuracy (TAw / TAg, after all 10 tasks seen)

| Task | Domain | finetuning | lwf_v2_l1 | lwf_oracle_l1 |
|---|---|---|---|---|
| 0 | HEST_subset | 23.4% / 1.0% | 19.8% / 0.6% | 78.0% / 74.8% |
| 1 | GalaxyZoo2_subset | 25.2% / 0.0% | 16.9% / 0.0% | 39.0% / 7.5% |
| 2 | Food101_subset | 48.0% / 8.8% | 51.0% / 4.6% | 74.0% / 33.8% |
| 3 | ChestXray14_subset | 14.6% / 0.0% | 14.6% / 0.0% | 20.5% / 0.0% |
| 4 | RESISC45_subset | 88.3% / 72.8% | 93.1% / 81.9% | 96.3% / 95.1% |
| 5 | Fashion_subset | 90.6% / 63.7% | 92.6% / 68.6% | 94.9% / 91.4% |
| 6 | Fish_subset | 66.9% / 36.2% | 68.9% / 29.4% | 77.8% / 68.4% |
| 7 | PlantDisease_subset | 93.5% / 92.8% | 98.7% / 96.6% | 99.3% / 99.2% |
| 8 | GTSRB_subset | 96.0% / 94.9% | 94.0% / 89.9% | 94.4% / 90.8% |
| 9 | Buildings_subset | 51.4% / 23.7% | 56.8% / 24.3% | 55.5% / 28.1% |

## Finding

`lwf_oracle` clearly beats both the `finetuning` lower bound and plain `lwf_v2` on both average TAw and TAg
(+13 and +19 points TAw respectively), and the gap is largest exactly where it should be: on the earliest
tasks (HEST, GalaxyZoo2, Food101), which plain finetuning and `lwf_v2` have mostly forgotten by task 9 but
`lwf_oracle` retains far better (e.g. HEST: 23-78% TAw, 1-75% TAg). This is the expected result for KD
computed on the old tasks' own images rather than the current task's images -- the distillation signal is on
the right data distribution for each old head.

Plain `lwf_v2` is barely better than the no-protection `finetuning` baseline (60.6% vs 59.8% avg TAw, and
*worse* on average TAg: 39.6% vs 39.4%, within noise) -- on this benchmark, current-task-image KD provides
almost no regularization benefit over doing nothing. `joint_v3` (all domains seen so far trained jointly) is
still running and will give the practical upper bound once finished.

Three domains stay hard for every approach: GalaxyZoo2 (under 40% TAw even for lwf_oracle), ChestXray14
(under 21% TAw for all three), and Buildings (51-56% TAw). These are consistent with the per-domain
difficulty seen in the interclass-distance reports (`results/analysis/interclass_distance*/REPORT.md`) and the
SimpleCIL baselines (`results/analysis/simplecil_multidomain10/REPORT.md`) -- GalaxyZoo2 and ChestXray14 have
the tightest in-domain class clusters (hardest to tell classes apart at all), so no amount of forgetting
protection fixes a domain where the backbone's features barely separate the classes in the first place.

## Bugs found and fixed while running these

- **CPU dataloader oversubscription.** `num_workers: 8` per run on a 12-core machine, with two runs going at
  once, left the GPUs mostly idle waiting on data loading (observed utilization near 0% between steps).
  Lowered to 4 in all four multidomain10 configs.
- **`UnicodeEncodeError` crash in `joint_v3`/`lwf_oracle`'s `save_progress()`.** `src/loggers/disk_logger.py`
  duplicates stdout/stderr to both a log file and the console; on Windows the console stream defaults to
  cp1252, which cannot encode the `->` arrow character printed after every task
  (`src/approach/joint.py:159`). A background run's reported exit code can look like success even when this
  crash happens, because `python ... | tail -150` reports `tail`'s exit code, not Python's -- always check
  `stderr-*.txt` and for a `Done!`/`Elapsed` line in `stdout-*.txt`, not just the task notification. Fixed by
  opening the log file as UTF-8 and reconfiguring the duplicated console stream with `errors='replace'` in
  `FileOutputDuplicator.__init__`.
