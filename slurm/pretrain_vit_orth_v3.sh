#!/bin/bash
#SBATCH --job-name=pretrain_vit_orth_v3
#SBATCH --partition=yoda
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.out
#SBATCH --error=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.err

# vit-orth v3 (pretrain_vit_orth_v3.py): input-gradient constraint between the cls and dist heads,
# ViT-S conv stem, 200 mammal classes of iNat-500 (resized copy). Submit with --job-name=pretrain_vit_orth_v3_<TAG>.
#
# Env vars (sbatch --export=ALL,...):
#   TAG          output dir results/pretraining/vit_orth_v3_<TAG>
#   MODE         none | penalty | lagrangian
#   EPOCHS       total epochs (own cosine schedule)
#   EPS_GRAD     bound on the mean cos^2 of the two heads' input gradients (lagrangian)
#   GRAD_IMAGES  images per clean micro-batch for the constraint (default 64)
#   EVAL_WEIGHTS eval-only of an existing vit_orth_final.pth (path relative to the project), nothing is written;
#                TAG / MODE / EPOCHS are then ignored.
# Each job resumes from the last checkpoint; SIGUSR1 5 min before the limit -> checkpoint and exit.

set -euo pipefail

BASE_DIR="/home/it219111"
PROJECT_DIR="${BASE_DIR}/git/Ouroboros"
CONDA_ENV="test_env"
DATA="/var/local/storage/${USER}/inat500_256"

if [ ! -f "${DATA}/.complete" ]; then
  echo "ERROR: ${DATA} not ready (run slurm/data/resize_inat500_256.sh first)"; exit 1
fi

source "${BASE_DIR}/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export TMPDIR=/tmp
echo "Node: $(hostname)  TAG=${TAG:-}  MODE=${MODE:-}  EVAL_WEIGHTS=${EVAL_WEIGHTS:-}"

if [ -n "${EVAL_WEIGHTS:-}" ]; then
  exec python -u "${PROJECT_DIR}/src/pretrain_vit_orth_v3.py" \
    --data "$DATA" --output-dir /tmp/unused --mode none --eval-only \
    --weights "${PROJECT_DIR}/${EVAL_WEIGHTS}" --micro-batch 256 --num-workers 3
fi

EXTRA=()
[ -n "${EPS_GRAD:-}" ] && EXTRA+=(--eps-grad "$EPS_GRAD")
[ -n "${GRAD_IMAGES:-}" ] && EXTRA+=(--grad-images "$GRAD_IMAGES")

# exec: python replaces the batch shell, so it receives SIGUSR1 directly
exec python -u "${PROJECT_DIR}/src/pretrain_vit_orth_v3.py" \
  --data          "$DATA" \
  --output-dir    "${PROJECT_DIR}/results/pretraining/vit_orth_v3_${TAG}" \
  --mode          "$MODE" \
  --arch          vit_s_convstem \
  --epochs        "$EPOCHS" \
  --batch-size    256 \
  --micro-batch   256 \
  --warmup-epochs 5 \
  --num-workers   3 \
  --eval-every    10 \
  --resume \
  ${EXTRA[@]+"${EXTRA[@]}"}
