#!/bin/bash
#SBATCH --job-name=lstar_sys
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12gb
#SBATCH --time=06:00:00
#SBATCH --output=logs/sys_%x_%j.log
# Integrals, FCI, orbital entropies and orderings for every geometry of a config (serial along each
# dissociation curve so that RHF follows the previous geometry).
# Usage: sbatch hpc/03_systems.sbatch configs/main.yaml
set -euo pipefail
CONFIG="${1:?usage: sbatch hpc/03_systems.sbatch CONFIG.yaml}"
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
lstar systems "${CONFIG}"
