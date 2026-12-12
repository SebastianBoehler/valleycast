#!/bin/bash
# E16 zero-shot arms (docs/prereg/2026-12-13-tsfm-adapt.md), one array task per model:input.
#   sbatch --array=0-11 scripts/slurm/e16_zeroshot.sbatch
#SBATCH --job-name=vc-e16-zs
#SBATCH --partition=h100-ferranti,h100-preemptable-ferranti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
RUNS=(chronos2:ret5c128 chronos3_small:ret5c128 chronos3_base:ret5c128 timesfm25:ret5c128 tirex:ret5c128
      chronos3_small:ret1 chronos3_base:ret1 chronos3_base:cov1-b2n
      chronos2:fcov-b1 chronos2:fcov-b2n chronos3_base:fcov-b1 chronos3_base:fcov-b2n)
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
cd /weka/gehler/gfh527/valleycast
export HF_HOME=/weka/gehler/gfh527/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
echo "$RUN on $(hostname) $(date)"
.venv/bin/python experiments/e16_tsfm_adapt.py forecast --runs "$RUN"
echo "done $(date)"
