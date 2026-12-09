#!/bin/bash
#SBATCH --job-name=lstar_smoke
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_%j.log
# Unit tests + the smoke study (minutes). Run once after setup and after every code change.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
pytest -q
lstar systems configs/smoke.yaml
lstar run configs/smoke.yaml --all --workers "${SLURM_CPUS_PER_TASK}"
lstar analyze configs/smoke.yaml
lstar figures configs/smoke.yaml
echo "smoke OK"
