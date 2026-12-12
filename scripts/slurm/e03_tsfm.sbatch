#!/bin/bash
# E03 TSFM panel forecasts on the Tübingen ML cloud (Ferranti H100), one array task per model:input.
# Needs data/features/e03/grid100 and data/features/e04/score for the R calibration+test days
# (rsync from the workstation) and the uv env from `uv sync --group tsfm`.
#   sbatch --array=0-7 scripts/slurm/e03_tsfm.sbatch
#SBATCH --job-name=vc-e03-tsfm
#SBATCH --partition=h100-ferranti,h100-preemptable-ferranti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%A_%a.out
RUNS=(chronos3_small:cov-b1 chronos3_small:cov-b2n chronos3_small:level tirex:ret5 tirex:level
      chronos3_base:ret5 chronos3_base:cov-b2n chronos3_base:level chronos3_base:cov-b1)  # 8: registered cell omitted in the first submission
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
cd /weka/gehler/gfh527/valleycast
export HF_HOME=/weka/gehler/gfh527/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
echo "$RUN on $(hostname) $(date)"
.venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"
.venv/bin/python experiments/e03_tsfm_panel.py forecast --runs "$RUN" 2>&1 | grep -v "^  "
echo "done $(date)"
