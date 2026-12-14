#!/bin/bash
#SBATCH --job-name=lstar_post
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48gb
#SBATCH --time=2-00:00:00
#SBATCH --array=0-5
#SBATCH --exclude=cn02
#SBATCH --output=logs/post_%x_%A_%a.log
# Post-hoc DMRG-reference tasks (configs/posthoc.yaml, 158 tasks) split round-robin over 6 x 16 CPUs.
# Resumable: resubmitting skips finished tasks. Needs block2 (installed by 00_setup_env.sbatch).
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
M=$(( SLURM_ARRAY_TASK_MAX + 1 ))
lstar run configs/posthoc.yaml --chunk "${SLURM_ARRAY_TASK_ID}/${M}" --workers "${SLURM_CPUS_PER_TASK}" --skip-done
