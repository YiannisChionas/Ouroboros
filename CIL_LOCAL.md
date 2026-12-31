# Multidomain10 CIL runs on a local GPU (RTX 5070 Ti)

Five runs on the 10-domain benchmark (task d = domain d, 10 classes each), starting from our iNat-500 ViT-S/16
(`hf-hub:YiannisChionas/vit_small_patch16_224.inat500`). Configs in `configs/vit_small_inat500/multidomain10/`:

| Config | Approach | What it is |
|---|---|---|
| `finetuning.json` | `finetuning` | Lower bound: current task only, no protection of old tasks |
| `lwf_v2_l1.json` | `lwf_v2` | LwF, KD on the current task's images, λ 1, T 2 |
| `lwf_v2_l3.json` | `lwf_v2` | Same as `lwf_v2_l1` with λ 3 (added after the first four runs) |
| `lwf_oracle_l1.json` | `lwf_oracle` | LwF with KD on the **old tasks'** images (no old labels), λ 1, T 2: upper bound for LwF's KD |
| `joint_v3.json` | `joint_v3` | Upper bound: at task t, train on all domains 0..t together |

Same recipe for all five: Adam lr 1e-4, cosine to 1e-6, 50 epochs per task, batch 64, 5-epoch head warm-up at
lr 1e-3 from task 1 on, 10% of train held out for best-model selection, RandomResizedCrop 224 + horizontal flip,
ImageNet mean/std (`normalize: in1k`, as the backbone was trained), fp32.

`"persistent_workers": true` (added 2026-12-21): train/validation DataLoader workers start once per task instead of
once per epoch -- on Windows each start re-imports torch in every worker, which dominated the first runs' epoch
times. Not used by `joint_v3`, which builds its own loaders.

## 1. Environment

The same `ouroboros` conda env as pretraining (see [PRETRAINING.md](PRETRAINING.md), step 1). Nothing extra.

The backbone is a **private** Hugging Face repo, so log in once on the machine:

```
hf auth login
```

## 2. Data

The ten `data/*_subset` folders (built with the scripts in `data/*_dataset_prep/`) and the list files over them:

```
python data/multidomain_prep/build_lists.py --root data --check-images
```

This writes `data/train.txt`, `test.txt`, `classes.txt`, `domains.json` (default `--domains` = all ten, in task
order). See [data/multidomain_prep/README.md](data/multidomain_prep/README.md).

The configs point to `"data_path": "C:/Users/yiann/Documents/Ouroboros/data"`. If the repo lives elsewhere, change
`data_path` in the configs (absolute path, forward slashes, no spaces).

## 3. Run

From the **repo root** (results go to `./results/`):

```
python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/finetuning.json
python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/lwf_v2_l1.json
python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/lwf_v2_l3.json
python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/lwf_oracle_l1.json
python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/joint_v3.json
```

One at a time (they would share the GPU's compute). Each prints per epoch `time=`, validation loss/accuracy and lr,
and after every task the test accuracy on all tasks seen so far.

Estimated time (fp32, assuming ~500 img/s training on the 5070 Ti; check the first epoch's `time=`):

| Run | ~Time |
|---|---|
| finetuning | 1.2 h |
| lwf_v2_l1 | 1.5 h (actual: 20.3 h with two runs sharing the CPU at num_workers 8) |
| lwf_v2_l3 | same as lwf_v2_l1 |
| lwf_oracle_l1 | 2.4 h |
| joint_v3 | 5.9 h (task t trains on t+1 domains) |

## 4. Output

`results/vit_small_inat500/multidomain10/<config name>/10/`:

- `stdout-*.txt` -- the full log; at the end the `TAw Acc` / `TAg Acc` / `TAw Forg` / `TAg Forg` matrices
- `acc_taw-<t>.txt`, `acc_tag-<t>.txt`, `forg_*-<t>.txt` -- 10x10 matrices (row = after task t, column = task)
- `models/task2.ckpt`, `task4.ckpt`, `task7.ckpt`, `task9.ckpt` -- kept checkpoints (`"checkpoint_count": 4`)
- `oracle_progress/` (lwf_oracle), `joint_progress/` (joint) -- image lists needed to resume
- `figures/` -- last-layer weight/bias plots after the last task

## 5. If a run stops

Checkpoints are kept after tasks 2, 4, 7 and 9 only. Resume from the task after the last kept checkpoint, e.g.
after a crash during task 6 (last kept: task 4):

```
python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/lwf_oracle_l1.json --start-at-task 5
```

Valid resume points: `--start-at-task 3`, `5` or `8`. Tasks after the checkpoint are re-trained from scratch;
metrics up to the checkpoint are loaded from the `*-<t>.txt` files.

## Notes

- GTSRB's `Keep_right` flipped horizontally looks like a keep-left sign (no such class in the subset): mild label
  noise from the flip augmentation, same for every run.
- `joint_v3` and `lwf_oracle` keep only image paths in memory, not images.
- Review of the benchmark and the SimpleCIL baselines: [REVIEW_2026-12-17_multidomain10_simplecil.md](REVIEW_2026-12-17_multidomain10_simplecil.md),
  `results/analysis/simplecil_multidomain10/REPORT.md`.

## 6. SimpleCIL on the trained backbones (after the CIL runs)

Measures how good each method's final backbone is as a frozen feature extractor: approach `simplecil_v2` loads the
backbone (`model.*`) of a run's `models/task9.ckpt`, ignores its heads, and runs SimpleCIL (cosine nearest class
mean, prototypes from all 400 train images per class, no training). The output has the same format as the
baseline `simplecil.json` (pretrained iNat-500 backbone before any CIL), so all runs compare directly.

| Config | Backbone from |
|---|---|
| `simplecil.json` (already run) | pretrained iNat-500 ViT-S, before CIL |
| `simplecil_finetuning.json` | `results/vit_small_inat500/multidomain10/finetuning/10/models/task9.ckpt` |
| `simplecil_lwf_v2_l1.json` | `.../lwf_v2_l1/10/models/task9.ckpt` |
| `simplecil_lwf_v2_l3.json` | `.../lwf_v2_l3/10/models/task9.ckpt` (only after lwf_v2_l3 has finished) |
| `simplecil_lwf_oracle_l1.json` | `.../lwf_oracle_l1/10/models/task9.ckpt` |
| `simplecil_joint_v3.json` | `.../joint_v3/10/models/task9.ckpt` (only after joint_v3 has finished) |

Steps (from the repo root, same env as above):

1. Check the checkpoint exists for each run, e.g.
   `ls results/vit_small_inat500/multidomain10/lwf_oracle_l1/10/models/task9.ckpt`. If it is missing the run did
   not finish task 9 -- do not run that config.
2. Run each config (a few minutes each, no training; they can run one after another or one per GPU):
   ```
   python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/simplecil_finetuning.json
   python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/simplecil_lwf_v2_l1.json
   python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/simplecil_lwf_v2_l3.json
   python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/simplecil_lwf_oracle_l1.json
   python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/simplecil_joint_v3.json
   ```
3. Check each run: `stdout-*.txt` in `results/vit_small_inat500/multidomain10/simplecil_<run>/10/` must contain
   `Loaded backbone (150 tensors) from results/.../<run>/10/models/task9.ckpt`, ten `Stored 10 prototypes` lines
   and the final `TAw Acc` / `TAg Acc` matrices. `stderr-*.txt` must be empty of tracebacks.
4. Report in `results/analysis/cil_multidomain10/REPORT.md`, new section "SimpleCIL on the final backbones": one
   table with avg TAw / avg TAg (last row of `acc_taw-9.txt` / `acc_tag-9.txt`, averaged) for the six backbones
   (baseline `simplecil` + five runs), and one per-domain table (TAw / TAg after task 9). Numbers only, next to
   the CIL results of the same method already in that report.

Note: the backbone sees all 10 domains during CIL, so these numbers measure features after training on the same
domains they are evaluated on (not transfer to unseen data).

## 7. λ=3 (`lwf_v2_l3`)

Added after the first results (lwf_v2_l1 was barely above finetuning). Steps for the agent:

1. `git pull`. Do not run it while another training run uses the same CPU (see the num_workers fix).
2. `python src/main_incremental.py --config configs/vit_small_inat500/multidomain10/lwf_v2_l3.json`
3. Check `stdout-*.txt` in `results/vit_small_inat500/multidomain10/lwf_v2_l3/10/` ends with the four matrices and
   `models/task9.ckpt` exists; then run `simplecil_lwf_v2_l3.json` (section 6).
4. In `results/analysis/cil_multidomain10/REPORT.md` add `lwf_v2_l3` as a column/row next to `lwf_v2_l1` in the
   average and per-domain tables, and in the SimpleCIL section. Numbers only.

## 8. Backbone maps: finetuning vs joint (`analyze_backbone_map.py`)

2D PCA maps of the backbones of all 8 CIL runs (checkpoints after tasks 2, 4, 7, 9) and the pretrained one, in
weight space and in feature space, plus full-dimensional distances. No training. Needs about 10 GB of free RAM
(all backbones are held in memory). Steps for the agent:

1. `git pull`, then from the repo root, same env as above: `python src/analyze_backbone_map.py --root data`
2. Check the output: one `... done` line for `pretrained` and for each run and task (33 in total). A
   `MISSING, skipped: ...` line means that checkpoint is not there: report which ones, do not retrain anything.
3. Outputs in `results/analysis/backbone_map/`: `weights.png`, `features.png`, `images.png`, `maps.md`, `maps.npz`.
   The folder is gitignored, so add them explicitly:
   `git add -f results/analysis/backbone_map/`, then commit and push.
4. Report the tables of `maps.md`, including "Every run vs joint_v3" (added 2026-12-23: if the committed `maps.md`
   does not have it, rerun step 1; the other tables should come out the same). Numbers only.

## 9. ViT_Hydra4f: token distance, then CIL with λ=1

Needs `results/pretraining/ViT_Hydra4f_iNat500/vit_hydra4f_final.pth` (from the pretraining run on this PC) and the
iNat-500 256px copy used for it. Same env as above, from the repo root, after `git pull`. Run in this order, one at a
time. Report numbers only; commit and push after each of the steps A, B and C.

### A. Token distance (no training, minutes)

```
python src/analyze_hydra4f_tokens.py --inat C:/Users/yiann/data/iNat-500_256 --multidomain data --num-workers 4
```

Check: two lines `... images done` (50000 for iNat-500, 10000 for multidomain10), and in `tokens.md` the head accuracies
must be those of the pretraining log at epoch 300 (full 75.12, colour 48.75, shape 45.96, texture 57.71, average 72.97;
differences of a few hundredths are fine). If they differ more, stop and report.
(2026-12-26: the first run failed this check because of two bugs in the script, now fixed, see
`results/analysis/hydra4f_tokens/ISSUE.md`. Rerun step A: all its tables change, not only the head accuracies.)
Then `git add -f results/analysis/hydra4f_tokens/`, commit, push, and go on with B without waiting.

### B. CIL runs, λ=1

| Config (`configs/vit_hydra4f_inat500/multidomain10/`) | What it is |
|---|---|
| `lwf_hydra_v17_l1.json` | LwF-Hydra: every token on its own filter, each head with CE + 1 x KD from its own old head; answer = average of the 4 heads |
| `lwf_hydra_v17_full_l1.json` | LwF on the `full` token only (`"tokens": ["full"]`): the same code and backbone, plain images, no other heads |

```
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/lwf_hydra_v17_l1.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/lwf_hydra_v17_full_l1.json
```

Recipe of `lwf_v2_l1` (section 3). The first run makes 4 passes per image: note the `time=` of its first epochs and the
estimated total, and report it if it is above 2 days. Resume as in section 5 (`--start-at-task 3`, `5` or `8`).

Check: `Loaded vit-hydra-views backbone weights from ...`, ten `>>> Test on task` blocks, the four matrices, `Done!`, no
traceback in `stderr-*.txt`. Do not delete `models/`: the checkpoints are needed later.

Report in `results/analysis/cil_multidomain10/REPORT.md`, new section "ViT_Hydra4f (λ=1)":
1. Average TAw / TAg after task 9 and average forgetting of both runs, next to `lwf_v2_l1` (plain ViT-S backbone).
2. Per-domain TAw / TAg after task 9 of both runs, and the accuracy right after learning each domain.
3. For `lwf_hydra_v17_l1`, from the ten lines `task  d TAw / TAg softmax over all classes / TAg softmax per task: ...`
   printed after task 9: a table with the mean over the ten domains of the 3 numbers, for `full`, `colour`, `shape`,
   `texture` and `average`. The same table after task 1 (mean of its two lines).

### C. SimpleCIL, one token at a time (last)

Approach `simplecil_v3` on the pretrained backbone (before CIL): class means of the feature of one token, which sees the
images through its own filter. No training, no linear heads.

```
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/simplecil_full.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/simplecil_colour.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/simplecil_shape.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/simplecil_texture.json
```

Check: `SimpleCIL on token <k> (<name>)` with the right name, ten `Stored 10 prototypes` lines, the matrices. Report in
the same section: average TAw / TAg after task 9 of the four, next to the baseline `simplecil.json` (plain ViT-S), and
one per-domain table.

## 10. `lwf_hydra_v17` with λ=3 and λ=6, then SimpleCIL on the `full` token

`git pull` first. Same env and order rules as section 9 (one run at a time per GPU). Report numbers only.

### A. CIL runs

```
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/lwf_hydra_v17_l3.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/lwf_hydra_v17_l6.json
```

Only λ differs from `lwf_hydra_v17_l1` (about 9 h each). Same checks as section 9B; resume as in section 5. Do not
delete `models/`.

### B. SimpleCIL on the trained backbones, `full` token (after both runs of A have finished)

Approach `simplecil_v4`: `simplecil_v3` on the backbone of a run's `models/task9.ckpt` (its CIL heads are ignored). It
uses the `full` token only, i.e. plain images. The two λ=1 runs are included so that all λ compare; their checkpoints are
already on this PC. No training, about as long as the runs of section 9C.

```
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/simplecil_lwf_hydra_v17_full_l1.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/simplecil_lwf_hydra_v17_l1.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/simplecil_lwf_hydra_v17_l3.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/simplecil_lwf_hydra_v17_l6.json
```

Check: `Loaded backbone (150 tensors) from results/.../<run>/10/models/task9.ckpt` with the right run,
`SimpleCIL on token 0 (full)`, ten `Stored 10 prototypes` lines, the matrices, `Done!`.

### Report

In `results/analysis/cil_multidomain10/REPORT.md`, section "ViT_Hydra4f":
1. Average TAw / TAg after task 9 and average forgetting (from the `forg_*` matrices) of `lwf_hydra_v17` for λ = 1, 3, 6,
   both for the average of the heads and for the `full` head alone, next to `lwf_v2` with the same λ.
2. Per-domain TAw / TAg after task 9 and the per-head table after task 9 (as in section 9B) for λ=3 and λ=6.
3. SimpleCIL: average TAw / TAg of the four backbones above, next to `simplecil_full` (before CIL) and
   `simplecil_lwf_v2_l1` / `_l3` / `_l6` (plain ViT-S).

Copy the logs and matrices (without `models/`) to `experiment_results/local_hydra4f_cil_challenge/<run>/` as before, then
commit and push.

## 11. ViT-Hydra with one token and in the oracle setting, λ=6

`git pull` first. Same env and order rules as section 9 (one run at a time per GPU). Report numbers only.

Purpose: how much the 4 tokens add when the KD uses the new images (normal LwF) and when it uses the old images (oracle).
All four runs start from the same ViT-Hydra checkpoint, λ=6:

| | KD on the new task's images | KD on the old tasks' images (oracle) |
|---|---|---|
| `full` token only | `lwf_hydra_v17_full_l6` | `lwf_hydra_v18_full_l6` |
| 4 tokens | `lwf_hydra_v17_l6` (done, section 10) | `lwf_hydra_v18_l6` |

`lwf_hydra_v18` = `lwf_hydra_v17` with the KD images of `lwf_oracle` (random batch of the old tasks' train images every
step, no old labels).

```
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/lwf_hydra_v17_full_l6.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/lwf_hydra_v18_full_l6.json
python src/main_incremental.py --config configs/vit_hydra4f_inat500/multidomain10/lwf_hydra_v18_l6.json
```

Time: `lwf_hydra_v17_full_l1` took 4.7 h and `lwf_hydra_v17_l1` 8.7 h; the oracle runs process twice as many images per
step, so expect up to about twice that for the same number of tokens. Resume as in section 5 (`--start-at-task 3`, `5` or
`8`); the oracle runs also need their `oracle_progress/` folder for it. Same checks as section 9B; do not delete `models/`.

Report in `results/analysis/cil_multidomain10/REPORT.md`, section "ViT_Hydra4f":
1. Average TAw / TAg after task 9 and average forgetting (from the `forg_*` matrices) of the four runs, next to `lwf_v2_l6`
   and `lwf_oracle_l6` (plain ViT-S). For the 4-token runs give both the average of the heads and the `full` head alone.
2. The differences "4 tokens - `full` token only", once for the new-image column and once for the oracle column.
3. Per-domain TAw / TAg after task 9 of the three new runs, and the per-head table after task 9 of `lwf_hydra_v18_l6`.

Copy the logs and matrices (without `models/` and `oracle_progress/`) to
`experiment_results/local_hydra4f_cil_challenge/<run>/`, then commit and push the logs and the report together.

## 12. Frozen task picker (`analyze_task_picker.py`)

`git pull` first. Same env as section 9. No training: it reads the final checkpoints (`models/task9.ckpt`) of the finished
runs, so it can run between two trainings, not next to one on the same GPU. Report numbers only.

Purpose: the pretrained backbone, never trained on the tasks, picks the task (nearest class mean); the trained model picks
the class inside that task. How high is TAg then, compared with the run's own TAg and with SimpleCIL?

```
python src/analyze_task_picker.py --root data
```

1. The column "Check against the log" must say `ok` for the two pickers and for every run (the script recomputes the logged
   TAw / TAg). On `MISMATCH` stop and report it; do not use the numbers.
2. A run without `task9.ckpt` is printed as `MISSING, skipped`: list these in the report, do not retrain them.
3. Output: `results/analysis/task_picker/task_picker.md`. Copy its tables "Pickers" and "Runs" to
   `results/analysis/cil_multidomain10/REPORT.md`, new section "Frozen task picker", then
   `git add -f results/analysis/task_picker/`, commit and push both.
