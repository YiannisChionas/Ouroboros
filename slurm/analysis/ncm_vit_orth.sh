#!/bin/bash
#SBATCH --job-name=ncm_vit_orth
#SBATCH --partition=yoda
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.out
#SBATCH --error=/home/it219111/experiments/Ouroboros/logs/%x/%x-%j.err

# NCM / SimpleCIL (500-way, all iNat-500 classes, prototypes from all train images) of the vit-orth backbones:
# pretrained (before CIL) A / B / C and the final (task 29) CIL checkpoints. One pass over the data for all models.
# RUNS (env, optional): space-separated CIL run names to evaluate instead of the default list (no "start" models
# then unless START=1); OUT (env, optional): json output name.
# CKPT_TASK (env, default 29): the CIL checkpoint task (task9.ckpt for 10-task runs);
# SEEN_HI (env, optional): CIL classes [200, SEEN_HI) already learned -> seen / unseen split (300 after 10 tasks).

set -euo pipefail

BASE_DIR="/home/it219111"
PROJECT_DIR="${BASE_DIR}/git/Ouroboros"
CONDA_ENV="test_env"
DATA="/var/local/storage/${USER}/inat500_256"
CFG="${PROJECT_DIR}/configs/vit_orth_convstem_inatm200/inat500"
RES="${PROJECT_DIR}/results/vit_orth_convstem_inatm200/inat500"

if [ ! -f "${DATA}/.complete" ]; then
  echo "ERROR: ${DATA} not ready (run slurm/data/resize_inat500_256.sh first)"; exit 1
fi

MODELS=()
if [ -z "${RUNS:-}" ] || [ "${START:-0}" = "1" ]; then
  for X in A B C; do MODELS+=(--model "start_${X}" "${CFG}/lwf_orth_${X}.json"); done
fi
for r in ${RUNS:-lwf_orth_A lwf_orth_B lwf_orth_C lwf_orth_v2_B lwf_orth_v2_C lwf_orth_v3_A_f5 lwf_orth_v3_B_f5 lwf_orth_v3_C_f5 lwf_orth_v3_A_cls_f5}; do
  MODELS+=(--model "$r" "${CFG}/${r}.json" "${RES}/${r}/10/models/task${CKPT_TASK:-29}.ckpt")
done

source "${BASE_DIR}/miniconda3/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export TMPDIR=/tmp
echo "Node: $(hostname)"

python -u "${PROJECT_DIR}/src/analyze_ncm.py" \
  --data "$DATA" \
  --out  "${PROJECT_DIR}/results/analysis/${OUT:-ncm_vit_orth}.json" \
  --batch 256 --workers 3 \
  ${SEEN_HI:+--seen-hi "$SEEN_HI"} \
  "${MODELS[@]}"
