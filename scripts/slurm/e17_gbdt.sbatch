#!/bin/bash
# E17 A/B: GBDT settings (hp) and horizons (h) on a Ferranti CPU node.
#   sbatch --export=ALL,PART=hp scripts/slurm/e17_gbdt.sbatch ; sbatch --export=ALL,PART=h scripts/slurm/e17_gbdt.sbatch
#SBATCH --job-name=vc-e17-gbdt
#SBATCH --partition=cpu-ferranti
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
cd /weka/gehler/gfh527/valleycast
echo "e17 gbdt $PART on $(hostname) $(date)"
.venv/bin/python experiments/e17_ablations.py gbdt --part "$PART"
echo "done $(date)"
