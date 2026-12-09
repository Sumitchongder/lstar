#!/bin/bash
# Common environment for all jobs (sourced by the sbatch scripts; never run work on the login node).
# Code and data live in /scratch/data/$USER; Python comes from the cluster module plus a virtual
# environment created once by hpc/00_setup_env.sbatch.
export SCRATCH_ROOT="/scratch/data/${USER}"
export REPO_DIR="${REPO_DIR:-${SCRATCH_ROOT}/lstar}"
export PY_MODULE="${PY_MODULE:-python/3.11.7-gcc-12.2.0-5lq34nv}"
export VENV_DIR="${VENV_DIR:-${SCRATCH_ROOT}/venvs/lstar}"
export PIP_CACHE_DIR="${SCRATCH_ROOT}/.cache/pip"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
# one single-threaded process per CPU
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

module unload python/3.7 python/3.8 python/3.10 2>/dev/null || true
module load "${PY_MODULE}" || { echo "ERROR: could not load module ${PY_MODULE} (check: module avail python)"; exit 1; }

if [ -f "${VENV_DIR}/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
elif [ -z "${LSTAR_SETUP:-}" ]; then
  echo "ERROR: ${VENV_DIR} does not exist yet. Run (and wait for) sbatch hpc/00_setup_env.sbatch first."
  exit 1
fi
cd "${REPO_DIR}" || { echo "ERROR: REPO_DIR ${REPO_DIR} not found"; exit 1; }
mkdir -p logs results
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} array=${SLURM_ARRAY_TASK_ID:-none} cpus=${SLURM_CPUS_PER_TASK:-1} python=$(python --version 2>&1)"
