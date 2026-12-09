#!/bin/bash
#SBATCH --job-name=lstar_analyze
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=02:00:00
#SBATCH --output=logs/analyze_%j.log
# Tables, hypothesis tests, figures, DMRG cross-check and the hardware export.
# Usage: sbatch hpc/06_analyze.sbatch configs/main.yaml
set -euo pipefail
CONFIG="${1:-configs/main.yaml}"
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
lstar analyze "${CONFIG}"
lstar figures "${CONFIG}"
python scripts/dmrg_crosscheck.py "${CONFIG}" --threads "${SLURM_CPUS_PER_TASK}"
