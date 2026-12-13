#!/bin/bash
# E19 forward hybrid (docs/prereg/2026-12-13-forward-hybrid.md): fit and save frozen models on
# E12's training window. Needs data/seq/BTCUSDT 2026-11-12 .. 12-10 and data/forecasts/e14_fwd/rows.parquet.
#   sbatch --array=0-19 scripts/slurm/e19_fwd.sbatch
#SBATCH --job-name=vc-e19-fwd
#SBATCH --partition=h100-ferranti,h100-preemptable-ferranti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=03:00:00
#SBATCH --exclude=mlcbm002
#SBATCH --output=logs/%x-%A_%a.out
ARMS=(hyb_full hyb_L1 hyb_plac mlp_B1)
ARM=${ARMS[$((SLURM_ARRAY_TASK_ID % 4))]}
SEED=$((SLURM_ARRAY_TASK_ID / 4))
cd /weka/gehler/gfh527/valleycast
export OMP_NUM_THREADS=8
echo "$ARM s$SEED on $(hostname) $(date)"
.venv/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)" || { echo "no CUDA on $(hostname)"; exit 3; }
.venv/bin/python experiments/e14_seq.py --split fwd --arms "$ARM" --seeds "$SEED" --no-summary
echo "done $(date)"
