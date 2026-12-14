#!/bin/bash
#SBATCH --job-name=lstar_extra
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48gb
#SBATCH --time=04:00:00
#SBATCH --exclude=cn02
#SBATCH --output=logs/extra_%j.log
# Generality (6-31G H4, H2O) and extended-depth (12N layers) checks: 48 + 23 tasks. Resumable.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
for cfg in configs/extra.yaml configs/extended.yaml; do
  lstar systems "${cfg}"
  lstar run "${cfg}" --all --workers "${SLURM_CPUS_PER_TASK}" --skip-done
done
