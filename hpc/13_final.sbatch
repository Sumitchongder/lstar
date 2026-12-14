#!/bin/bash
#SBATCH --job-name=lstar_final
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=03:00:00
#SBATCH --exclude=cn02
#SBATCH --output=logs/final_%j.log
# Final analysis of every study, statistics, figures, environment lock file and the bundle for the paper.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
for cfg in main large extra extra_large extended; do
  lstar analyze "configs/${cfg}.yaml"
done
lstar figures configs/main.yaml
for cfg in main extra extended; do
  python scripts/paper_stats.py "configs/${cfg}.yaml" --boot 2000
done
python scripts/paper_figures.py configs/main.yaml --heis results/heisenberg
mkdir -p environment
python -m pip freeze > environment/requirements-lock-hpc.txt
python -c "import sys, numpy, scipy, pyscf, qiskit, pyblock2; print(sys.version); print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'pyscf', pyscf.__version__, 'qiskit', qiskit.__version__)" > environment/versions-hpc.txt
tar czf results/paper_bundle_final.tgz environment \
    results/main/summary.json results/main/tables results/main/paper results/main/figures \
    results/large/summary.json results/large/tables \
    results/extra/summary.json results/extra/tables results/extra/paper \
    results/extra_large/summary.json results/extra_large/tables \
    results/extended/summary.json results/extended/tables results/extended/paper \
    results/heisenberg/summary.json results/heisenberg/tables results/heisenberg/figures \
    results/heisenberg/posthoc.csv results/heisenberg/posthoc_summary.json
ls -l results/paper_bundle_final.tgz
