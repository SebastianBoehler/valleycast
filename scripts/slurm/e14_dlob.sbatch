#!/bin/bash
# E14 B3: DeepLOB arms on Ferranti H100, one array task per (arm, seed).
# Needs data/seq/BTCUSDT/*.npy (57 days) and data/forecasts/e14/rows.parquet + rows_meta.json
# rsynced from the workstation; forecasts land in data/forecasts/e14/ and are summarised locally.
#   sbatch --array=0-8 scripts/slurm/e14_dlob.sbatch
#SBATCH --job-name=vc-e14-dlob
#SBATCH --partition=h100-ferranti,h100-preemptable-ferranti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
ARMS=(dlob_full dlob_touch dlob_plac)
ARM=${ARMS[$((SLURM_ARRAY_TASK_ID % 3))]}
SEED=$((SLURM_ARRAY_TASK_ID / 3))
cd /weka/gehler/gfh527/valleycast
export OMP_NUM_THREADS=8
echo "$ARM s$SEED on $(hostname) $(date)"
.venv/bin/python experiments/e14_seq.py --arms "$ARM" --seeds "$SEED" --no-summary
echo "done $(date)"
