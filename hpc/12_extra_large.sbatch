#!/bin/bash
#SBATCH --job-name=lstar_xl
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24gb
#SBATCH --time=2-00:00:00
#SBATCH --exclude=cn02
#SBATCH --output=logs/xl_%j.log
# 24 qubits in 6-31G (H6): 4 encoding-only tasks, 2 at a time.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
lstar systems configs/extra_large.yaml
lstar run configs/extra_large.yaml --all --workers 2 --threads 4 --skip-done
