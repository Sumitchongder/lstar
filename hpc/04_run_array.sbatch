#!/bin/bash
#SBATCH --job-name=lstar_run
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48gb
#SBATCH --time=2-00:00:00
#SBATCH --array=0-7
#SBATCH --exclude=cn02
#SBATCH --output=logs/run_%x_%A_%a.log
# Molecular tasks split round-robin over the array (8 x 16 CPUs = 128 CPUs, below the 160-CPU user limit).
# Resumable: resubmitting skips finished tasks.
# Usage: sbatch hpc/04_run_array.sbatch configs/main.yaml
set -euo pipefail
CONFIG="${1:?usage: sbatch hpc/04_run_array.sbatch CONFIG.yaml}"
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
M=$(( SLURM_ARRAY_TASK_MAX + 1 ))
lstar run "${CONFIG}" --chunk "${SLURM_ARRAY_TASK_ID}/${M}" --workers "${SLURM_CPUS_PER_TASK}" --skip-done
