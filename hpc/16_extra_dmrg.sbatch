#!/bin/bash
#SBATCH --job-name=lstar_xdmrg
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48gb
#SBATCH --time=1-00:00:00
#SBATCH --exclude=cn02
#SBATCH --output=logs/xdmrg_%j.log
# Recompute the 12 DMRG-reference tasks of configs/extra.yaml (H4/6-31G, H2O) with the v0.3.2 reference.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
lstar run configs/extra.yaml --all --workers "${SLURM_CPUS_PER_TASK}" --skip-done
