#!/bin/bash
# E14 main-split GBDT comparators (B1, B2n, B2n-p; seeds 0-2) on the same rows, Ferranti CPU node.
#SBATCH --job-name=vc-e14-gbdt
#SBATCH --partition=cpu-ferranti
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
cd /weka/gehler/gfh527/valleycast
echo "gbdt on $(hostname) $(date)"
.venv/bin/python experiments/e14_seq.py --split main --arms --gbdt B1 B2n B2n-p --seeds 0 1 2 --no-summary
echo "done $(date)"
