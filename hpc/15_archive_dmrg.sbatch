#!/bin/bash
#SBATCH --job-name=lstar_arch
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=00:30:00
#SBATCH --exclude=cn02
#SBATCH --output=logs/arch_%j.log
# v0.3.2: the DMRG reference is now the lowest-energy state of five DMRG starts (src/lstar/dmrg.py). Move all
# v0.2/v0.3.1 DMRG-reference runs to runs_dmrg_v031/ (kept for comparison) so that they are recomputed.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
python scripts/redo_failed_dmrg.py configs/posthoc.yaml --all --dest runs_dmrg_v031
python scripts/redo_failed_dmrg.py configs/extra.yaml --all --dest runs_dmrg_v031
