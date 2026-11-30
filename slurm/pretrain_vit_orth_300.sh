#!/bin/bash
#SBATCH --job-name=pretrain_vit_orth_300
#SBATCH --partition=yoda
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.out
#SBATCH --error=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.err

# vit-orth pretraining, 300 epochs, on the 200 mammal classes of iNat-500 (resized copy, shorter side 256).
# SimpleCIL on classes 200-499 at the end. Submit with --job-name=pretrain_vit_orth_300_<TAG>.
#
# Env vars (sbatch --export=ALL,...):
#   TAG     A_vits      ViT-S/16, global batch 1024 (= pilot setup)
#           A_convstem  ViT-S conv stem, global batch 256
#           B_convstem  conv stem, batch 256, fixed penalty on g_cka and g_var   (needs EPS_CKA)
#           C_convstem  conv stem, batch 256, augmented Lagrangian                 (needs EPS_CKA)
#   EPS_CKA   bound on the within-class debiased CKA (from run A's shuffled-pair noise floor)
#   VAR_MIN   within-class std floor for B / C (default 0.1, below run A's minimum dimension 0.13)
#   EVAL_ONLY=1  evaluation + SimpleCIL of the last checkpoint, no training
#   EVAL_TRAIN=N with EVAL_ONLY: also evaluate on N train images per class (test transform)
#   DIAG_G=1     with EVAL_ONLY + EVAL_TRAIN: g under augmentation / BN train mode / drop path, then exit
#   DIAG_VIEWS=K with EVAL_ONLY + EVAL_TRAIN: g between images vs between K augmented views, then exit
# Each job resumes from the last checkpoint; SIGUSR1 5 min before the limit -> checkpoint and exit.

set -euo pipefail

BASE_DIR="/home/it219111"
PROJECT_DIR="${BASE_DIR}/git/Ouroboros"
CONDA_ENV="test_env"
DATA="/var/local/storage/${USER}/inat500_256"
OUT_DIR="${PROJECT_DIR}/results/pretraining/vit_orth_300_${TAG}"

case "$TAG" in
  A_vits)     RUN_ARGS=(--mode none --arch vit_s          --batch-size 1024) ;;
  A_convstem) RUN_ARGS=(--mode none --arch vit_s_convstem --batch-size 256) ;;
  B_convstem) RUN_ARGS=(--mode penalty    --arch vit_s_convstem --batch-size 256 --w-cka 1.0 --w-var 1.0
                        --eps-cka "$EPS_CKA" --var-min "${VAR_MIN:-0.1}") ;;
  C_convstem) RUN_ARGS=(--mode lagrangian --arch vit_s_convstem --batch-size 256
                        --eps-cka "$EPS_CKA" --var-min "${VAR_MIN:-0.1}") ;;
  *) echo "unknown TAG=$TAG"; exit 1 ;;
esac

if [ ! -f "${DATA}/.complete" ]; then
  echo "ERROR: ${DATA} not ready (run slurm/data/resize_inat500_256.sh first)"; exit 1
fi

source "${BASE_DIR}/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export TMPDIR=/tmp
echo "Node: $(hostname)  TAG=$TAG"

EXTRA=()
[ -n "${EVAL_TRAIN:-}" ] && EXTRA+=(--eval-train "$EVAL_TRAIN")
[ "${DIAG_G:-0}" = "1" ] && EXTRA+=(--diag-g)
[ -n "${DIAG_VIEWS:-}" ] && EXTRA+=(--diag-views "$DIAG_VIEWS")
[ "${EVAL_ONLY:-0}" = "1" ] && EXTRA+=(--eval-only)

# exec: python replaces the batch shell, so it receives SIGUSR1 directly
exec python -u "${PROJECT_DIR}/src/pretrain_vit_orth.py" \
  --data          "$DATA" \
  --num-classes   200 \
  --output-dir    "$OUT_DIR" \
  "${RUN_ARGS[@]}" \
  --epochs        300 \
  --warmup-epochs 5 \
  --micro-batch   256 \
  --num-workers   3 \
  --eval-every    20 \
  --resume \
  ${EXTRA[@]+"${EXTRA[@]}"}
