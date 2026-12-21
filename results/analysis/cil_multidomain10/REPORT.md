# CIL runs on multidomain10 (iNat-500 ViT-S/16 backbone)

All eight local CIL runs described in [CIL_LOCAL.md](../../../CIL_LOCAL.md) have finished, plus SimpleCIL
(frozen cosine-NCM, `simplecil_v2`) re-run on each one's final backbone (`models/task9.ckpt`), per
CIL_LOCAL.md section 6/7. All start from the same backbone
(`hf-hub:YiannisChionas/vit_small_patch16_224.inat500`), Adam 1e-4 cosine to 1e-6, 50 epochs/task, batch 64,
5-epoch head warm-up.

| Run | Approach | What it is | Wall time |
|---|---|---|---|
| `finetuning` | `finetuning` | Lower bound: current task only, no protection of old tasks | 21.6 h |
| `lwf_v2_l1` | `lwf_v2` | LwF, KD on the current task's images, lambda 1, T 2 | 20.3 h |
| `lwf_v2_l3` | `lwf_v2` | Same, lambda 3 | 13.3 h |
| `lwf_v2_l6` | `lwf_v2` | Same, lambda 6 | 10.1 h |
| `lwf_oracle_l1` | `lwf_oracle` | LwF with KD on the **old tasks'** images (no old labels), lambda 1, T 2 | 15.0 h |
| `lwf_oracle_l3` | `lwf_oracle` | Same, lambda 3 | 15.8 h |
| `lwf_oracle_l6` | `lwf_oracle` | Same, lambda 6 | 12.5 h |
| `joint_v3` | `joint_v3` | Upper bound: at task t, train on all domains 0..t together | 4.7 h (resumed from task 8; total wall time across both runs not tracked) |

(Several of these ran two-at-a-time on separate GPUs. `num_workers: 8` on a 12-core machine oversubscribed the
CPU when two ran at once -- see "Bugs found" below -- lowered to 4 partway through, which is part of why later
runs show shorter wall times than earlier ones of similar cost.)

## Final average accuracy (after all 10 tasks)

| Run | Avg TAw | Avg TAg |
|---|---|---|
| finetuning | 59.79% | 39.39% |
| lwf_v2_l1 | 60.64% | 39.59% |
| lwf_v2_l3 | 64.15% | 42.24% |
| lwf_v2_l6 | 66.97% | 42.78% |
| lwf_oracle_l6 | 71.66% | 57.78% |
| lwf_oracle_l1 | 72.97% | 58.91% |
| lwf_oracle_l3 | 73.56% | 61.36% |
| **joint_v3** | **74.47%** | **74.05%** |

## Final per-domain accuracy (TAw / TAg, after all 10 tasks seen)

| Task | Domain | finetuning | lwf_v2_l1 | lwf_v2_l3 | lwf_v2_l6 | lwf_oracle_l1 | lwf_oracle_l3 | lwf_oracle_l6 | joint_v3 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | HEST_subset | 23.4%/1.0% | 19.8%/0.6% | 31.2%/5.2% | 48.6%/6.4% | 78.0%/74.8% | 74.8%/73.7% | 78.3%/78.0% | 78.3%/78.1% |
| 1 | GalaxyZoo2_subset | 25.2%/0.0% | 16.9%/0.0% | 20.4%/0.0% | 25.2%/0.3% | 39.0%/7.5% | 39.2%/13.5% | 34.1%/12.1% | 40.3%/40.1% |
| 2 | Food101_subset | 48.0%/8.8% | 51.0%/4.6% | 61.1%/11.2% | 67.0%/20.5% | 74.0%/33.8% | 77.3%/50.4% | 72.3%/37.8% | 80.0%/78.9% |
| 3 | ChestXray14_subset | 14.6%/0.0% | 14.6%/0.0% | 19.7%/0.0% | 21.4%/0.0% | 20.5%/0.0% | 24.6%/0.0% | 16.5%/0.0% | 24.4%/24.4% |
| 4 | RESISC45_subset | 88.3%/72.8% | 93.1%/81.9% | 94.7%/85.1% | 95.4%/89.1% | 96.3%/95.1% | 94.2%/92.3% | 94.5%/90.9% | 96.7%/96.5% |
| 5 | Fashion_subset | 90.6%/63.7% | 92.6%/68.6% | 94.7%/80.3% | 94.6%/72.4% | 94.9%/91.4% | 96.1%/92.9% | 94.1%/81.4% | 95.8%/95.3% |
| 6 | Fish_subset | 66.9%/36.2% | 68.9%/29.4% | 75.9%/42.9% | 75.8%/45.3% | 77.8%/68.4% | 79.2%/68.8% | 78.4%/63.5% | 78.8%/77.5% |
| 7 | PlantDisease_subset | 93.5%/92.8% | 98.7%/96.6% | 99.3%/94.6% | 99.3%/97.5% | 99.3%/99.2% | 99.3%/98.6% | 99.4%/98.8% | 98.9%/98.9% |
| 8 | GTSRB_subset | 96.0%/94.9% | 94.0%/89.9% | 93.4%/90.0% | 90.4%/84.4% | 94.4%/90.8% | 94.9%/90.6% | 96.6%/94.8% | 94.9%/94.2% |
| 9 | Buildings_subset | 51.4%/23.7% | 56.8%/24.3% | 51.1%/13.1% | 52.0%/11.9% | 55.5%/28.1% | 56.0%/32.8% | 52.4%/20.5% | 56.6%/56.6% |

## SimpleCIL on the final backbones (CIL_LOCAL.md section 6/7)

Frozen backbone from each run's `task9.ckpt` (heads discarded), SimpleCIL cosine-NCM over all 10 domains --
measures how good each method's backbone is as a feature extractor, independent of its own trained heads.

| Backbone | Avg TAw | Avg TAg |
|---|---|---|
| pretrained (no CIL) | 58.9% | 57.5% |
| finetuning | 67.8% | 66.1% |
| lwf_v2 (lambda 1) | 69.0% | 67.3% |
| lwf_v2 (lambda 3) | 69.1% | 67.4% |
| lwf_v2 (lambda 6) | 69.8% | 68.1% |
| lwf_oracle (lambda 6) | 72.6% | 71.2% |
| lwf_oracle (lambda 1) | 73.5% | 72.3% |
| lwf_oracle (lambda 3) | 73.7% | 72.6% |
| **joint_v3** | **75.7%** | **75.3%** |

## Finding

**lwf_oracle vs lwf_v2, vs finetuning.** `lwf_oracle` clearly beats both the `finetuning` lower bound and
`lwf_v2` at every lambda on both average TAw and TAg, and the gap is largest exactly where it should be: on
the earliest tasks (HEST, GalaxyZoo2, Food101), which `finetuning` and `lwf_v2` have mostly forgotten by task
9 but `lwf_oracle` retains far better. This is the expected result for KD computed on the old tasks' own
images rather than the current task's images -- the distillation signal sits on the right data distribution
for each old head.

**Lambda sweep (1 / 3 / 6) behaves differently for the two LwF variants.** For plain `lwf_v2`, raising lambda
monotonically helps its own CIL accuracy (avg TAw 60.6% -> 64.2% -> 67.0%, TAg 39.6% -> 42.2% -> 42.8%) --
more weight on a weak (current-task-image) distillation signal is still a net positive, presumably because it
acts as extra regularization even if it's not seeing the old tasks' real images. For `lwf_oracle`, lambda
barely matters and isn't monotonic (avg TAw: l1 73.0%, l3 73.6%, l6 71.7%; TAg: l1 58.9%, l3 61.4%, l6 57.8%)
-- lambda 3 edges out both 1 and 6 on this run, but all three sit within a few points of each other, so this
looks like noise around a plateau rather than a real trend; the KD signal is already on-distribution at
lambda 1, so turning it up further doesn't buy much.

**SimpleCIL-on-final-backbone confirms training helps the backbone, and lambda matters even less there.** Every
method's final backbone beats the pretrained-only baseline (58.9%/57.5%) by 9-17 points, and the ranking
matches the CIL results (finetuning < lwf_v2 < lwf_oracle < joint_v3). But the lambda sweep that showed a real
trend for lwf_v2's own CIL heads (60.6% -> 67.0% TAw) nearly vanishes once you throw the heads away and just
look at the backbone (69.0% -> 69.8% TAw) -- most of what lambda changes is how well the *heads* avoid
forgetting, not how good the underlying features get. The oracle backbones land within 1.1 points of each
other regardless of lambda (72.6-73.7%), consistent with the CIL-level finding above.

**lwf_oracle's backbone is also better than its own trained heads.** Frozen-backbone cosine-NCM on the
lwf_oracle backbones (71.2-72.6% TAg) beats those same runs' own trained task heads (57.8-61.4% TAg) by a wide
margin -- the backbone retained more usable structure than the linear heads did, even though the heads were
trained with the (stronger) oracle-style KD. `joint_v3`'s backbone (75.3% TAg) is the best of either kind, and
is also within 1.3 points of its own CIL heads (74.1% TAg) -- unsurprising since joint training never has to
protect against forgetting in the first place.

**Three domains stay hard for every approach**: GalaxyZoo2 (13-40% TAg even for the best methods),
ChestXray14 (0-24% TAw for everything except joint_v3's 24.4%), and Buildings (12-57% TAw, generally the
worst non-trivial domain). These are consistent with the per-domain difficulty seen in the interclass-distance
reports (`results/analysis/interclass_distance*/REPORT.md`) and the SimpleCIL baselines
(`results/analysis/simplecil_multidomain10/REPORT.md`) -- GalaxyZoo2 and ChestXray14 have the tightest
in-domain class clusters (hardest to tell classes apart at all), so no amount of forgetting protection fixes a
domain where the backbone's features barely separate the classes in the first place.

## Bugs found and fixed while running these

- **CPU dataloader oversubscription.** `num_workers: 8` per run on a 12-core machine, with two runs going at
  once, left the GPUs mostly idle waiting on data loading (observed utilization near 0% between steps).
  Lowered to 4 in all multidomain10 configs.
- **`UnicodeEncodeError` crash in `joint_v3`/`lwf_oracle`'s `save_progress()`.** `src/loggers/disk_logger.py`
  duplicates stdout/stderr to both a log file and the console; on Windows the console stream defaults to
  cp1252, which cannot encode the `->` arrow character printed after every task
  (`src/approach/joint.py:159`). A background run's reported exit code can look like success even when this
  crash happens, because `python ... | tail -150` reports `tail`'s exit code, not Python's -- always check
  `stderr-*.txt` and for a `Done!`/`Elapsed` line in `stdout-*.txt`, not just the task notification. Fixed by
  opening the log file as UTF-8 and reconfiguring the duplicated console stream with `errors='replace'` in
  `FileOutputDuplicator.__init__`.
- **`joint_v3` cut off mid-run (not a crash) when a session ended.** It had reached task 8/10 with no error in
  stderr; `checkpoint_count: 4` had already saved `task7.ckpt`, so it resumed cleanly with `--start-at-task 8`
  instead of re-running from scratch.
- **GPU index mix-up when queuing a run.** `CUDA_VISIBLE_DEVICES=1` was used once for a run intended for the
  5070 Ti, actually targeting the already-busy 5060 Ti (`torch.cuda.get_device_name` orders the 5070 Ti as
  index 0 and the 5060 Ti as index 1, opposite to `nvidia-smi`'s PCI-bus order) -- caught before it allocated
  GPU memory and restarted with the correct index.
