#!/bin/bash
#SBATCH --job-name=lstar_paper
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=02:00:00
#SBATCH --exclude=cn02
#SBATCH --output=logs/paper_%j.log
# Final tables, statistics and figures for the paper (after the main, large and post-hoc runs).
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
lstar analyze configs/main.yaml
lstar analyze configs/large.yaml
python scripts/paper_stats.py configs/main.yaml --boot 2000
python scripts/paper_figures.py configs/main.yaml --heis results/heisenberg
tar czf results/paper_bundle.tgz results/main/summary.json results/main/tables results/main/paper results/large/summary.json \
    results/large/tables results/heisenberg/summary.json results/heisenberg/posthoc.csv results/heisenberg/posthoc_summary.json \
    results/heisenberg/tables 2>/dev/null || true
ls -l results/paper_bundle.tgz
