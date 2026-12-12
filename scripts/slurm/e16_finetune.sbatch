#!/bin/bash
# E16 Chronos-2 fine-tuning: LoRA x {cov-b1, cov-b2n, cov-b2n-p} x seeds 0-2 (tasks 0-8), full cov-b2n s0 (task 9).
#   sbatch --array=0-9 scripts/slurm/e16_finetune.sbatch
#SBATCH --job-name=vc-e16-ft
#SBATCH --partition=h100-ferranti,h100-preemptable-ferranti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
COVS=(cov-b1 cov-b2n cov-b2n-p)
if [ "$SLURM_ARRAY_TASK_ID" -lt 9 ]; then
  COV=${COVS[$((SLURM_ARRAY_TASK_ID % 3))]}; SEED=$((SLURM_ARRAY_TASK_ID / 3)); MODE=lora
else
  COV=cov-b2n; SEED=0; MODE=full
fi
cd /weka/gehler/gfh527/valleycast
export HF_HOME=/weka/gehler/gfh527/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
echo "$MODE $COV s$SEED on $(hostname) $(date)"
.venv/bin/python experiments/e16_tsfm_adapt.py finetune --cov "$COV" --mode "$MODE" --seed "$SEED"
echo "done $(date)"
