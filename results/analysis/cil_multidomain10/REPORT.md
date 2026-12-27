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
| `joint_v3` | `joint_v3` | Upper bound: at task t, train on all domains 0..t together ~16.7 h (12.0 h for tasks 0-7, cut off during task 8, + 4.7 h resumed from task 8) |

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

## Accuracy right after learning each domain (TAw, diagonal of `acc_taw`)

How well each domain is learned before any forgetting, next to the final average (from the raw matrices in
`experiment_results/local_inat500_cil_challenge/<run>/results/`):

| Run | HEST | Galaxy | Food | Chest | RESISC | Fashion | Fish | Plant | GTSRB | Build | avg right after | final avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| finetuning | 80.0 | 43.2 | 81.9 | 25.2 | 97.5 | 96.7 | 77.9 | 99.8 | 99.2 | 51.4 | 75.3 | 59.8 |
| lwf_v2_l1 | 79.9 | 43.6 | 82.8 | 24.7 | 97.9 | 97.0 | 79.0 | 99.7 | 96.8 | 56.8 | 75.8 | 60.6 |
| lwf_v2_l3 | 78.6 | 46.1 | 83.8 | 24.0 | 97.5 | 97.0 | 79.1 | 99.8 | 92.6 | 51.1 | 75.0 | 64.2 |
| lwf_v2_l6 | 79.3 | 43.4 | 81.8 | 24.1 | 97.5 | 96.4 | 77.7 | 99.9 | 90.5 | 52.0 | 74.3 | 67.0 |
| lwf_oracle_l1 | 78.6 | 44.7 | 81.8 | 28.2 | 97.3 | 96.3 | 80.4 | 99.4 | 95.9 | 55.5 | 75.8 | 73.0 |
| lwf_oracle_l3 | 78.6 | 39.6 | 82.2 | 25.9 | 97.0 | 96.1 | 80.8 | 99.5 | 95.5 | 56.0 | 75.1 | 73.6 |
| lwf_oracle_l6 | 80.3 | 38.3 | 78.9 | 19.1 | 94.2 | 95.0 | 80.8 | 99.2 | 96.2 | 52.4 | 73.4 | 71.7 |
| joint_v3 | 78.9 | 46.8 | 78.2 | 21.9 | 93.7 | 94.8 | 75.3 | 98.1 | 92.7 | 56.6 | 73.7 | 74.5 |

**Run-to-run noise.** Task 0 is trained identically in every run (lambda only acts from task 1 on), yet its
test TAw ranges 78.6-80.3% across the 8 runs (nondeterministic GPU kernels, two different GPUs). All results
are one seed: per-domain differences of 1-2 points are within noise; with 1000 test images per domain the
binomial standard error is also ~1.5 points. Use a paired test (McNemar on the same test images) or 2-3 seeds
before reading a trend into small gaps (e.g. lwf_oracle l1 vs l3 vs l6).

## SimpleCIL on the final backbones (CIL_LOCAL.md section 6/7)

Frozen backbone from each run's `task9.ckpt` (heads discarded), SimpleCIL cosine-NCM over all 10 domains --
measures how good each method's backbone is as a feature extractor, independent of its own trained heads.

This is a **feature probe, not a CIL result**: the prototypes of every domain are computed with the final
backbone from that domain's training images, i.e. it needs all past training data at the end (not
exemplar-free). Compare these numbers with each other and with the pretrained baseline (whose backbone never
changes), not with the CIL accuracies above.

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
-- lambda 3 edges out both 1 and 6 on this run, but all three sit within a few points of each other (one seed,
see "Run-to-run noise" above), so this looks like noise around a plateau rather than a real trend; the KD signal is already on-distribution at
lambda 1, so turning it up further doesn't buy much.

Higher lambda also costs `lwf_v2` plasticity on the last tasks: GTSRB TAw right after learning 96.8 / 92.6 /
90.5 and Buildings final TAg 24.3 / 13.1 / 11.9 for lambda 1 / 3 / 6 -- the average gain comes from the early
tasks.

**SimpleCIL-on-final-backbone confirms training helps the backbone, and lambda matters even less there.** Every
method's final backbone beats the pretrained-only baseline (58.9%/57.5%) by 9-17 points, and the ranking
matches the CIL results (finetuning < lwf_v2 < lwf_oracle < joint_v3). But the lambda sweep that showed a real
trend for lwf_v2's own CIL heads (60.6% -> 67.0% TAw) nearly vanishes once you throw the heads away and just
look at the backbone (69.0% -> 69.8% TAw) -- most of what lambda changes is how well the *heads* avoid
forgetting, not how good the underlying features get. The oracle backbones land within 1.1 points of each
other regardless of lambda (72.6-73.7%), consistent with the CIL-level finding above.

**lwf_oracle's backbone probes better than its own trained heads.** Frozen-backbone cosine-NCM on the
lwf_oracle backbones (71.2-72.6% TAg) is well above those same runs' own task heads (57.8-61.4% TAg) -- the
backbone retains more usable structure than the heads exploit. The probe uses all domains' training images at
the end (see above), so this shows where the loss is (heads / cross-task calibration, not features); it is not
a CIL method that beats lwf_oracle. `joint_v3`'s backbone (75.3% TAg) is the best of either kind, and
is also within 1.3 points of its own CIL heads (74.1% TAg) -- unsurprising since joint training never has to
protect against forgetting in the first place.

**Three domains stay hard for every approach**: GalaxyZoo2 (final TAw 16.9-40.3%, TAg 0.0-40.1%),
ChestXray14 (final TAw 14.6-24.6%; TAg 0.0% for every run except joint_v3's 24.4%), and Buildings (final TAw
51.1-56.8%, TAg 11.9-56.6%). They are hard to *learn*, not only forgotten: accuracy right after learning the
domain is 38.3-46.8% (GalaxyZoo2), 19.1-28.2% (ChestXray14) and 51.1-56.8% (Buildings) in every run, joint_v3
included (table above). Consistent with the low k-NN / linear-probe accuracy of these domains in the
interclass-distance reports (`results/analysis/interclass_distance*/REPORT.md`) and the SimpleCIL baselines
(`results/analysis/simplecil_multidomain10/REPORT.md`).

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
- **DataLoader workers restarted every epoch (throughput ~10x below estimate).** An epoch of 3,600 train
  images took 44-80 s and validating just 400 images 26-34 s. On Windows workers are started with `spawn`
  (each re-imports torch), and the framework's loaders started them anew for every train/validation pass.
  Fixed with trainer option `persistent_workers` (default off, so HPC runs are unchanged; on in the
  multidomain10 CIL configs): each task gets copies of its train/validation loaders whose workers live for the
  whole task and stop after it. `joint_v3` builds its own loaders and does not use it.
- **Validation leaks for HEST (known limitation, left as is -- decision 2026-12-21).** Validation is a random 10% of the training images, but HEST's test split
  is by whole slide (WSI): best validation accuracy 99.2-99.8% vs test right after training 78.6-80.0%, so the
  best-epoch choice is made on images from training slides. Same risk for ChestXray14 (patient split) and GTSRB
  (track split; e.g. lwf_oracle_l1 validation 99.2% vs test 95.9%). Needs a group-level validation split;
  GTSRB's track ids are not in its file names (`<idx>.jpg`), so that domain needs its subset rebuilt first.
  Not fixed: it only affects which epoch is kept, and all runs would need re-running.
- **Best epoch is early on the hard domains.** By validation loss the kept model comes from epoch 2-11 for
  GalaxyZoo2, ChestXray14 and Buildings (finetuning and lwf_oracle_l1), so most of their 50 epochs are not
  used.

## Figures

Average accuracy / forgetting over the tasks seen so far, after each task, for all runs: `figures/cil/` (the 8 CIL
runs) and `figures/simplecil/` (SimpleCIL on each final backbone + the pretrained baseline), each with
`taw_acc.png`, `tag_acc.png`, `taw_forg.png`, `tag_forg.png`. One color per method, line style per lambda; same
colors in both sets. Regenerate from the repo root (`TN` = the 10 domain names, in task order):

```
E=experiment_results/local_inat500_cil_challenge; O=results/analysis/cil_multidomain10/figures
TN=(HEST GalaxyZoo2 Food101 ChestXray14 RESISC45 Fashion Fish PlantDisease GTSRB Buildings)
python src/plot_compare_approach.py --no_show --title "multidomain10 CIL (iNat-500 ViT-S)" --save_dir $O/cil --task_names $TN \
  --run "finetuning=$E/finetuning" \
  --run "lwf_v2 λ1|lwf_v2=$E/lwf_v2_l1" --run "lwf_v2 λ3|lwf_v2=$E/lwf_v2_l3" --run "lwf_v2 λ6|lwf_v2=$E/lwf_v2_l6" \
  --run "lwf_oracle λ1|lwf_oracle=$E/lwf_oracle_l1" --run "lwf_oracle λ3|lwf_oracle=$E/lwf_oracle_l3" --run "lwf_oracle λ6|lwf_oracle=$E/lwf_oracle_l6" \
  --run "joint_v3=$E/joint_v3"
python src/plot_compare_approach.py --no_show --title "multidomain10 SimpleCIL on each backbone" --save_dir $O/simplecil --task_names $TN \
  --run "finetuning=$E/simplecil_finetuning" \
  --run "lwf_v2 λ1|lwf_v2=$E/simplecil_lwf_v2_l1" --run "lwf_v2 λ3|lwf_v2=$E/simplecil_lwf_v2_l3" --run "lwf_v2 λ6|lwf_v2=$E/simplecil_lwf_v2_l6" \
  --run "lwf_oracle λ1|lwf_oracle=$E/simplecil_lwf_oracle_l1" --run "lwf_oracle λ3|lwf_oracle=$E/simplecil_lwf_oracle_l3" --run "lwf_oracle λ6|lwf_oracle=$E/simplecil_lwf_oracle_l6" \
  --run "joint_v3=$E/simplecil_joint_v3" --run "pretrained (no CIL)=$E/simplecil"
```

`figures/lwf_l3_vs_simplecil/`: lwf_v2 λ3, lwf_oracle λ3 and SimpleCIL on the pretrained backbone (`--family_order`
keeps each method's color from the charts above):

```
python src/plot_compare_approach.py --no_show --title "multidomain10: LwF vs LwF-oracle (λ3) vs SimpleCIL" \
  --save_dir $O/lwf_l3_vs_simplecil --task_names $TN \
  --family_order finetuning lwf_v2 lwf_oracle joint_v3 "pretrained (no CIL)" \
  --run "lwf_v2 λ3|lwf_v2=$E/lwf_v2_l3" --run "lwf_oracle λ3|lwf_oracle=$E/lwf_oracle_l3" \
  --run "SimpleCIL (pretrained)|pretrained (no CIL)=$E/simplecil"
```

## ViT_Hydra4f (lambda=1)

Two CIL runs on the `ViT_Hydra4f_iNat500` backbone (4 tokens, one fixed filter each: full, colour, shape,
texture; see `PRETRAINING_REPORT.md`), same recipe as `lwf_v2_l1` (Adam 1e-4 cosine, 50 epochs/task, lambda 1,
T 2), compared to that plain-ViT-S run:

| Run | What it is | Wall time |
|---|---|---|
| `lwf_hydra_v17_l1` | LwF-Hydra: every token on its own filter, each head CE + 1x KD from its own old head; answer = average of the 4 heads | 8.7 h |
| `lwf_hydra_v17_full_l1` | Same code/backbone, `full` token only (plain images, no other heads) -- control for the architecture alone | 4.7 h |
| `lwf_v2_l1` (reference) | Plain ViT-S backbone, single token | 20.3 h |

### Average accuracy / forgetting after task 9

| Run | Avg TAw | Avg TAg | Avg forg TAw | Avg forg TAg |
|---|---|---|---|---|
| lwf_v2_l1 | 60.64% | 39.59% | 16.9% | 28.8% |
| lwf_hydra_v17_full_l1 | 59.49% | 39.11% | 18.8% | 32.0% |
| lwf_hydra_v17_l1, its `full` head | 62.95% | **42.69%** | 16.0% | 30.7% |
| **lwf_hydra_v17_l1** (average of the 4 heads) | **64.28%** | 42.05% | **15.4%** | 31.3% |

Forgetting = mean over the first 9 domains of (best earlier accuracy - accuracy after task 9), from the logs in
`experiment_results/local_hydra4f_cil_challenge/`.

`lwf_hydra_v17_full_l1` (same backbone, `full` token only) lands close to `lwf_v2_l1` (-1.15 TAw, -0.48 TAg), so
the Hydra4f backbone alone is not the source of the gain. `lwf_hydra_v17_l1` beats `lwf_v2_l1` on both accuracies
(+3.64 TAw, +2.46 TAg), with less forgetting on TAw (15.4% vs 16.9%) and more on TAg (31.3% vs 28.8%).

Where the difference to `lwf_v2_l1` comes from:

| Step | TAw | TAg |
|---|---|---|
| Hydra4f backbone (`lwf_hydra_v17_full_l1` - `lwf_v2_l1`) | -1.15 | -0.48 |
| Training on the 4 views with KD on each head (`full` head of v17 - `lwf_hydra_v17_full_l1`) | +3.46 | +3.58 |
| Averaging the heads (average - `full` head of v17) | +1.33 | -0.64 |
| Total | +3.64 | +2.46 |

Plain `lwf_v2` with a higher lambda reaches 64.15 / 42.24 (lambda 3) and 66.97 / 42.78 (lambda 6) TAw / TAg;
`lwf_hydra_v17` with lambda 3 and 6: see "Lambda sweep" below. All runs are one seed (see "Run-to-run noise").

### Per-domain accuracy after task 9, and right after learning each domain

TAw / TAg after all 10 tasks seen, and accuracy on a domain right when it was learned (diagonal, no forgetting
yet) for both runs:

| Task | Domain | lwf_v2_l1 after t9 | lwf_hydra_v17_l1 after t9 | lwf_v2_l1 right after learning | lwf_hydra_v17_l1 right after learning |
|---|---|---|---|---|---|
| 0 | HEST_subset | 19.8% / 0.6% | 35.3% / 0.0% | 79.9% | 80.2% |
| 1 | GalaxyZoo2_subset | 16.9% / 0.0% | 16.0% / 0.0% | 43.6% | 50.0% |
| 2 | Food101_subset | 51.0% / 4.6% | 50.0% / 2.8% | 82.8% | 86.0% |
| 3 | ChestXray14_subset | 14.6% / 0.0% | 17.3% / 0.0% | 24.7% | 26.8% |
| 4 | RESISC45_subset | 93.1% / 81.9% | 95.7% / 83.9% | 97.9% | 98.4% |
| 5 | Fashion_subset | 92.6% / 68.6% | 94.9% / 59.1% | 97.0% | 96.4% |
| 6 | Fish_subset | 68.9% / 29.4% | 75.1% / 48.8% | 79.0% | 83.9% |
| 7 | PlantDisease_subset | 98.7% / 96.6% | 99.2% / 97.4% | 99.7% | 99.8% |
| 8 | GTSRB_subset | 94.0% / 89.9% | 98.3% / 97.4% | 96.8% | 98.8% |
| 9 | Buildings_subset | 56.8% / 24.3% | 61.0% / 31.1% | 56.8% | 61.0% |

`lwf_hydra_v17_l1` is higher than `lwf_v2_l1` right after learning on 9 of 10 domains (all except Fashion; HEST by
only 0.3 points): mean 78.13% vs 75.82% TAw.

### Per-head breakdown (mean over the 10 domains), after task 1 and after task 9

From the `task d TAw / TAg softmax over all classes / TAg softmax per task` lines logged after each task.

**After task 1 (mean of its 2 domain lines):**

| Head | TAw | TAg (softmax over all classes) | TAg (softmax per task) |
|---|---|---|---|
| full | 59.15 | 58.60 | 56.80 |
| colour | 52.00 | 47.80 | 46.80 |
| shape | 43.90 | 26.20 | 24.45 |
| texture | 54.80 | 43.35 | 39.15 |
| average | 60.75 | 54.70 | 56.70 |

**After task 9 (mean of its 10 domain lines):**

| Head | TAw | TAg (softmax over all classes) | TAg (softmax per task) |
|---|---|---|---|
| full | 62.95 | 42.69 | 39.29 |
| colour | 56.41 | 33.37 | 30.98 |
| shape | 53.52 | 30.65 | 28.86 |
| texture | 55.84 | 31.80 | 30.04 |
| average | 64.28 | 42.05 | 41.71 |

`full` is the strongest single head on every metric at both points.

- **TAw:** the average is above `full` after every task from task 1 on (+1.6 after task 1, +1.3 after task 9).
- **TAg, softmax over all classes (the reported TAg):** the average is below `full` after every task from task 1 on
  (-3.9 after task 1, -0.6 after task 9).
- **TAg, softmax per task:** the average is about equal to `full` after task 1 (-0.1) and above it after task 9
  (+2.4), but 41.71 is still below the 42.69 of `full` with the softmax over all classes.

### SimpleCIL on the pretrained backbone, one token at a time

`simplecil_v3`: class means of one token with its own filter, no training. Same protocol as the plain ViT-S
SimpleCIL baseline.

| Token | Avg TAw | Avg TAg |
|---|---|---|
| **full** | **60.24%** | **59.13%** |
| colour | 56.51% | 53.90% |
| texture | 54.18% | 52.17% |
| shape | 53.22% | 50.38% |
| plain ViT-S (reference) | 58.91% | 57.54% |

TAw per domain:

| Token | HEST | Galaxy | Food | Chest | RESISC | Fashion | Fish | Plant | GTSRB | Build |
|---|---|---|---|---|---|---|---|---|---|---|
| full | 56.3 | 29.6 | 68.8 | 18.1 | 85.3 | 82.5 | 58.4 | 94.1 | 69.7 | 39.6 |
| colour | 42.2 | 27.3 | 56.5 | 15.9 | 81.6 | 80.9 | 48.6 | 87.3 | 85.3 | 39.5 |
| shape | 45.8 | 31.2 | 54.4 | 18.7 | 80.3 | 54.2 | 55.6 | 87.4 | 67.2 | 37.4 |
| texture | 57.1 | 26.4 | 58.1 | 17.2 | 83.1 | 58.9 | 56.3 | 88.0 | 60.1 | 36.6 |
| plain ViT-S | 57.1 | 25.8 | 68.4 | 17.4 | 83.9 | 80.5 | 58.6 | 94.1 | 62.4 | 40.9 |

### Lambda sweep: lwf_hydra_v17 at lambda 1, 3 and 6

Same recipe, only lambda changes (see `lwf_v2`'s own lambda sweep above for the single-token comparison).

| Run | Wall time | Avg TAw | Avg TAg | Avg forg TAw | Avg forg TAg |
|---|---|---|---|---|---|
| lwf_hydra_v17_l1 | 8.7 h | 64.28% | 42.05% | 15.4% | 31.3% |
| lwf_hydra_v17_l3 | 8.7 h | 70.11% | 44.92% | 8.8% | 26.1% |
| **lwf_hydra_v17_l6** | 16.3 h | **71.30%** | **47.83%** | **7.4%** | **21.5%** |

Next to plain `lwf_v2` with the same lambda (TAw / TAg after task 9):

| lambda | lwf_v2 | lwf_hydra_v17, `full` head | lwf_hydra_v17, average | average - lwf_v2 | average - `full` head |
|---|---|---|---|---|---|
| 1 | 60.64 / 39.59 | 62.95 / 42.69 | 64.28 / 42.05 | +3.64 / +2.46 | +1.33 / -0.64 |
| 3 | 64.15 / 42.24 | 67.87 / 43.73 | 70.11 / 44.92 | +5.96 / +2.68 | +2.24 / +1.19 |
| 6 | 66.97 / 42.78 | 69.67 / 45.61 | **71.30 / 47.83** | +4.33 / +5.05 | +1.63 / +2.22 |

Accuracy right after learning each domain (mean TAw of the diagonal) and forgetting after task 9:

| lambda | lwf_v2 right after | lwf_hydra_v17 right after | lwf_v2 forg TAw / TAg | lwf_hydra_v17 forg TAw / TAg |
|---|---|---|---|---|
| 1 | 75.82 | 78.13 | 16.87 / 28.84 | 15.39 / 31.27 |
| 3 | 74.96 | 77.99 | 12.09 / 24.78 | 8.76 / 26.09 |
| 6 | 74.26 | 77.95 | 8.36 / 23.52 | 7.43 / 21.51 |

Both methods improve on TAw, TAg and both forgetting measures from lambda 1 to 3 to 6. `lwf_hydra_v17` is above
`lwf_v2` on both accuracies at every lambda; it forgets less on TAw at every lambda, and on TAg only at lambda 6.
Right after learning, `lwf_v2` loses 1.56 points from lambda 1 to 6 and `lwf_hydra_v17` 0.18. There is no `full`-only
control at lambda 3 and 6, and no control with one token and one head trained on the 4 views, so these runs do not
separate the effect of the heads from the effect of seeing 4 versions of every image. One seed.

Per head after task 9 (mean over the 10 domains):

| Head | TAw, lambda 3 | TAg, all classes, lambda 3 | TAg, per task, lambda 3 | TAw, lambda 6 | TAg, all classes, lambda 6 | TAg, per task, lambda 6 |
|---|---|---|---|---|---|---|
| full | 67.87 | 43.73 | 41.98 | 69.67 | 45.61 | 44.62 |
| colour | 60.04 | 36.53 | 34.59 | 60.88 | 37.10 | 34.74 |
| shape | 57.82 | 32.44 | 30.07 | 61.69 | 34.88 | 33.32 |
| texture | 62.72 | 36.98 | 33.95 | 64.44 | 39.30 | 35.68 |
| **average** | **70.11** | **44.92** | **44.38** | **71.30** | **47.83** | **47.94** |

Final per-domain accuracy (TAw / TAg, after all 10 tasks seen):

| Task | Domain | lwf_hydra_v17_l1 | lwf_hydra_v17_l3 | lwf_hydra_v17_l6 |
|---|---|---|---|---|
| 0 | HEST_subset | 35.3% / 0.0% | 48.8% / 3.3% | 54.6% / 12.7% |
| 1 | GalaxyZoo2_subset | 16.0% / 0.0% | 32.9% / 0.0% | 29.2% / 0.2% |
| 2 | Food101_subset | 50.0% / 2.8% | 71.8% / 20.7% | 78.6% / 28.2% |
| 3 | ChestXray14_subset | 17.3% / 0.0% | 20.9% / 0.0% | 22.5% / 0.0% |
| 4 | RESISC45_subset | 95.7% / 83.9% | 96.1% / 82.3% | 97.1% / 84.9% |
| 5 | Fashion_subset | 94.9% / 59.1% | 94.4% / 69.5% | 95.0% / 83.1% |
| 6 | Fish_subset | 75.1% / 48.8% | 79.8% / 54.3% | 81.9% / 55.2% |
| 7 | PlantDisease_subset | 99.2% / 97.4% | 99.6% / 96.7% | 99.5% / 95.3% |
| 8 | GTSRB_subset | 98.3% / 97.4% | 97.4% / 96.1% | 96.1% / 94.9% |
| 9 | Buildings_subset | 61.0% / 31.1% | 59.4% / 26.3% | 58.5% / 23.8% |

From lambda 1 to 6 the largest TAw gains are on Food101 (50.0 -> 78.6) and HEST (35.3 -> 54.6), and the largest TAg
gains on Food101 (2.8 -> 28.2), Fashion (59.1 -> 83.1) and HEST (0.0 -> 12.7). The last two domains go down: GTSRB
98.3 / 97.4 -> 96.1 / 94.9 and Buildings 61.0 / 31.1 -> 58.5 / 23.8. GalaxyZoo2 and ChestXray14 stay at about 0% TAg
at every lambda.

### SimpleCIL on the trained ViT_Hydra4f backbones (`simplecil_v4`, `full` token)

Frozen backbone from each run's `task9.ckpt` (heads discarded), SimpleCIL cosine-NCM on the `full` token only
(plain images, as for the single-token `lwf_v2` backbones; the other tokens were not run on the trained backbones).

| Backbone | Avg TAw | Avg TAg |
|---|---|---|
| pretrained (no CIL), `simplecil_v3` full token | 60.24% | 59.13% |
| lwf_hydra_v17_full_l1 | 68.22% | 66.35% |
| lwf_hydra_v17_l1 | 70.14% | 68.88% |
| lwf_hydra_v17_l3 | 71.98% | 70.68% |
| **lwf_hydra_v17_l6** | **72.38%** | **70.94%** |

TAw / TAg next to the plain ViT-S backbones trained with `lwf_v2`:

| lambda | lwf_v2 backbone | lwf_hydra_v17 backbone, `full` token | Difference |
|---|---|---|---|
| before CIL | 58.91 / 57.54 | 60.24 / 59.13 | +1.33 / +1.59 |
| 1 | 68.99 / 67.29 | 70.14 / 68.88 | +1.15 / +1.59 |
| 3 | 69.05 / 67.41 | 71.98 / 70.68 | +2.93 / +3.27 |
| 6 | 69.80 / 68.06 | 72.38 / 70.94 | +2.58 / +2.88 |

`lwf_hydra_v17_full_l1` (68.22 / 66.35) is below the `lwf_v2` lambda 1 backbone, although it starts from the better
pretrained backbone. The `lwf_oracle` backbones give 73.5 / 73.7 / 72.6 TAw and 72.3 / 72.6 / 71.2 TAg for lambda
1 / 3 / 6.
