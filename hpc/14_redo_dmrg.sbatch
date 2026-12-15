#!/bin/bash
#SBATCH --job-name=lstar_redo
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48gb
#SBATCH --time=2-00:00:00
#SBATCH --exclude=cn02
#SBATCH --output=logs/redo_%j.log
# SUPERSEDED by 15_archive_dmrg + 08_posthoc_array + 16_extra_dmrg (v0.3.2). Kept for the record.
# Recompute the DMRG-reference runs whose warm-up had converged to the wrong state (13 of 158), with the fixed
# warm-up. Other runs are untouched (--skip-done).
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
python scripts/redo_failed_dmrg.py configs/posthoc.yaml
python scripts/redo_failed_dmrg.py configs/extra.yaml
lstar run configs/posthoc.yaml --all --workers "${SLURM_CPUS_PER_TASK}" --skip-done
lstar run configs/extra.yaml --all --workers "${SLURM_CPUS_PER_TASK}" --skip-done
python scripts/redo_failed_dmrg.py configs/posthoc.yaml --dry-run   # should report 0 runs
