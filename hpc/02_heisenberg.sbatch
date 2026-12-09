#!/bin/bash
#SBATCH --job-name=lstar_heis
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32gb
#SBATCH --time=04:00:00
#SBATCH --output=logs/heis_%j.log
# Kill test: Heisenberg reproduction (20 tasks, N = 8..16). Resumable: rerun the same command after a timeout.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
lstar run configs/heisenberg.yaml --all --workers "${SLURM_CPUS_PER_TASK}" --skip-done
lstar analyze configs/heisenberg.yaml
lstar figures configs/heisenberg.yaml
# exit code 3 (and no molecular production via the dependency in submit_all.sh) if the kill test fails
python -c "import json, sys; d=json.load(open('results/heisenberg/summary.json')); print('KILL TEST:', d['killtest']); sys.exit(0 if d['killtest']['pass'] else 3)"
