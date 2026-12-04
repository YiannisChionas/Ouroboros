#!/bin/bash
#SBATCH --job-name=pretrain_vit_orth_v2
#SBATCH --partition=yoda
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.out
#SBATCH --error=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.err

# vit-orth v2 (pretrain_vit_orth_v2.py): attention-overlap constraint between the cls and dist tokens,
# ViT-S conv stem, 200 mammal classes of iNat-500 (resized copy). Submit with --job-name=pretrain_vit_orth_v2_<TAG>.
#
# Env vars (sbatch --export=ALL,...):
#   TAG       output dir results/pretraining/vit_orth_v2_<TAG>
#   MODE      none | penalty | lagrangian
#   EPOCHS    total epochs (own cosine schedule)
#   EPS_ATTN  bound on the overlap (lagrangian)
#   ATTN_BLOCKS  constrained blocks: unset = 8-11, "all" = 0-11, or underscore-separated (e.g. 4_5_6_7)
#   EVAL_DIR  eval-only of an existing checkpoint dir (e.g. results/pretraining/vit_orth_300_A_convstem): overlap
#             per block, g, top-1, SimpleCIL; nothing is written there. TAG / MODE / EPOCHS are then ignored.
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
echo "Node: $(hostname)  TAG=${TAG:-}  MODE=${MODE:-}  EVAL_DIR=${EVAL_DIR:-}"

if [ -n "${EVAL_DIR:-}" ]; then
  exec python -u "${PROJECT_DIR}/src/pretrain_vit_orth_v2.py" \
    --data "$DATA" --output-dir "${PROJECT_DIR}/${EVAL_DIR}" --mode none --eval-only \
    --micro-batch 256 --num-workers 3
fi

EXTRA=()
[ -n "${EPS_ATTN:-}" ] && EXTRA+=(--eps-attn "$EPS_ATTN")
case "${ATTN_BLOCKS:-}" in
  "")  ;;                                             # script default: blocks 8-11
  all) EXTRA+=(--attn-blocks $(seq 0 11)) ;;
  *)   EXTRA+=(--attn-blocks ${ATTN_BLOCKS//_/ }) ;;  # e.g. 4_5_6_7
esac

# exec: python replaces the batch shell, so it receives SIGUSR1 directly
exec python -u "${PROJECT_DIR}/src/pretrain_vit_orth_v2.py" \
  --data          "$DATA" \
  --output-dir    "${PROJECT_DIR}/results/pretraining/vit_orth_v2_${TAG}" \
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
