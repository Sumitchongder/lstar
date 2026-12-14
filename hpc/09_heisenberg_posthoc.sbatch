#!/bin/bash
#SBATCH --job-name=lstar_hpost
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --exclude=cn02
#SBATCH --output=logs/hpost_%j.log
# Heisenberg post-hoc checks: TT-SVD vs variational DMRG references and round-off sensitivity of L*.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
python scripts/heisenberg_posthoc.py --seeds 5 --eps 1e-8 --workers "${SLURM_CPUS_PER_TASK}" --out results/heisenberg
