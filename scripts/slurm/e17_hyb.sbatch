#!/bin/bash
# E17 C: hybrid ablations on split R (12 arms x seeds 0-2 = 36 tasks).
#   sbatch --array=0-35 scripts/slurm/e17_hyb.sbatch
#SBATCH --job-name=vc-e17-hyb
#SBATCH --partition=h100-ferranti,h100-preemptable-ferranti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
ARMS=(hyb_full_T1 hyb_L1_T1 hyb_full_T20 hyb_L1_T20 hyb_full_T300 hyb_L1_T300
      hyb_full_d32 hyb_L1_d32 hyb_full_d128 hyb_L1_d128 hyb_full_notr hyb_L1_notr)
ARM=${ARMS[$((SLURM_ARRAY_TASK_ID % 12))]}
SEED=$((SLURM_ARRAY_TASK_ID / 12))
cd /weka/gehler/gfh527/valleycast
export OMP_NUM_THREADS=8
echo "$ARM s$SEED on $(hostname) $(date)"
.venv/bin/python experiments/e14_seq.py --arms "$ARM" --seeds "$SEED" --no-summary
echo "done $(date)"
