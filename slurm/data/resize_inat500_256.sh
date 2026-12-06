#!/bin/bash
#SBATCH --job-name=resize_inat500_256
#SBATCH --partition=yoda
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.out
#SBATCH --error=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.err

# CPU job (no GPU): resized copy of iNat-500 (shorter side 256) on the node's local disk, for the
# vit-orth pretraining dataloader. Must run on the node of the training jobs (yoda = hpc02).
# Resumable: already written images are skipped; <dst>/.complete marks the end.

set -euo pipefail

BASE_DIR="/home/it219111"
PROJECT_DIR="${BASE_DIR}/git/Ouroboros"
CONDA_ENV="test_env"

SRC_DATA="/opt/storage/users/${USER}/data/inat500"
LOCAL_DATA="/var/local/storage/${USER}/inat500"
DST="/var/local/storage/${USER}/inat500_256"
# /var/local/storage is scratch (periodic cleanup since 2026-12): submitted before every vit-orth chain,
# it exits at once when the resized copy is still there
if [ -f "${DST}/.complete" ]; then
  echo "Node: $(hostname)  ${DST} already complete, nothing to do"; exit 0
fi
mkdir -p "/var/local/storage/${USER}"
flock "/var/local/storage/${USER}/inat500.lock" bash -c "
  if [ ! -f '${LOCAL_DATA}/.complete' ]; then
    mkdir -p '${LOCAL_DATA}' && rsync -a '${SRC_DATA}/' '${LOCAL_DATA}/' && touch '${LOCAL_DATA}/.complete'
  fi"

source "${BASE_DIR}/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
echo "Node: $(hostname)"

python -u "${PROJECT_DIR}/src/resize_dataset.py" --src "$LOCAL_DATA" --dst "$DST" --size 256 --workers 4
df -h /var/local/storage | tail -1
