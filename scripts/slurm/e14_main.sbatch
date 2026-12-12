#!/bin/bash
# E14 main-split replication (docs/prereg/2026-12-13-e14-main.md), neural arms on Ferranti H100.
# Needs data/seq/BTCUSDT for 2026-10-26 .. 12-10 and data/forecasts/e14_main/rows.parquet + meta.
#   sbatch --array=0-20 scripts/slurm/e14_main.sbatch
#SBATCH --job-name=vc-e14-main
#SBATCH --partition=h100-ferranti,h100-preemptable-ferranti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
TASKS=("mlp_B1 mlp_B2n mlp_B2n-p" hyb_L1 hyb_full hyb_plac dlob_full dlob_touch dlob_plac)
N=${#TASKS[@]}
ARMS=${TASKS[$((SLURM_ARRAY_TASK_ID % N))]}
SEED=$((SLURM_ARRAY_TASK_ID / N))
cd /weka/gehler/gfh527/valleycast
export OMP_NUM_THREADS=8
echo "$ARMS s$SEED on $(hostname) $(date)"
.venv/bin/python experiments/e14_seq.py --split main --arms $ARMS --seeds "$SEED" --no-summary
echo "done $(date)"
