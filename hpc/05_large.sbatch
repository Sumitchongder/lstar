#!/bin/bash
#SBATCH --job-name=lstar_large
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24gb
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/large_%j.log
# 24-qubit encodings (H12): 4 tasks, 2 at a time (about 8-10 GB each).
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
lstar systems configs/large.yaml
lstar run configs/large.yaml --all --workers 2 --threads 4 --skip-done
lstar analyze configs/large.yaml
