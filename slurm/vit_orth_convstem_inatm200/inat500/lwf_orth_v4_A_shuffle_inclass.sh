#!/bin/bash
#SBATCH --job-name=lwf_orth_v4_A_shuffle_inclass_inat500_vit_orth_convstem_inatm200
#SBATCH --partition=yoda
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=05:00:00
#SBATCH --output=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.out
#SBATCH --error=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.err

set -euo pipefail

BASE_DIR="/home/it219111"
PROJECT_DIR="${BASE_DIR}/git/Ouroboros"
CONDA_ENV="test_env"
CONFIG="${PROJECT_DIR}/configs/vit_orth_convstem_inatm200/inat500/lwf_orth_v4_A_shuffle_inclass.json"

# Resized iNat-500 copy (shorter side 256) on the node's local disk, made by slurm/data/resize_inat500_256.sh (hpc02 only).
DATA="/var/local/storage/${USER}/inat500_256"
if [ ! -f "${DATA}/.complete" ]; then
  echo "ERROR: ${DATA} not ready (run slurm/data/resize_inat500_256.sh first)"; exit 1
fi

source "${BASE_DIR}/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"

echo "START_TASK=$START_TASK STOP_TASK=$STOP_TASK"

python -u "${PROJECT_DIR}/src/main_incremental.py" \
  --config "$CONFIG" \
  --start-at-task "$START_TASK" \
  --stop-at-task  "$STOP_TASK"
