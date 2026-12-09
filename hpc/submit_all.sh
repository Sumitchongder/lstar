#!/bin/bash
# Submit the whole study with dependencies. Run from the repository root on the login node: it only calls sbatch.
#   bash hpc/submit_all.sh
set -euo pipefail
mkdir -p logs
smoke=$(sbatch --parsable hpc/01_smoke.sbatch)
heis=$(sbatch --parsable --dependency=afterok:${smoke} hpc/02_heisenberg.sbatch)
sys=$(sbatch --parsable --dependency=afterok:${smoke} hpc/03_systems.sbatch configs/main.yaml)
# molecular production only after the kill test job has finished successfully (check its verdict before the paper)
run=$(sbatch --parsable --dependency=afterok:${sys}:${heis} hpc/04_run_array.sbatch configs/main.yaml)
ana=$(sbatch --parsable --dependency=afterok:${run} hpc/06_analyze.sbatch configs/main.yaml)
hw=$(sbatch --parsable --dependency=afterok:${smoke} hpc/07_hw_export.sbatch)
echo "smoke ${smoke} | heisenberg ${heis} | systems ${sys} | runs ${run} (array) | analysis ${ana} | hardware export ${hw}"
echo "Large (24-qubit) runs are separate: sbatch hpc/05_large.sbatch"
echo "Monitor: squeue -u \$USER ; tail -n 50 logs/<file>.log"
