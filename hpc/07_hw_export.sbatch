#!/bin/bash
#SBATCH --job-name=lstar_hw
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4gb
#SBATCH --time=00:30:00
#SBATCH --output=logs/hw_%j.log
# Classical part of the hardware experiment: H4 encoding, L*, and the circuits' layer file for the notebook.
set -euo pipefail
source "${REPO_DIR:-/scratch/data/${USER}/lstar}/hpc/env.sh"
lstar systems configs/hardware.yaml
lstar run configs/hardware.yaml --all
lstar analyze configs/hardware.yaml
# depth scan l = 1..6 (at 8 qubits chi_ref = N gives r0 = 1/2 and a degenerate L*; see docs/research_plan.md)
# The committed export (hardware/h4_R1.500_layers.npz, made 9 Dec 2026) is frozen: the MPD gates of symmetric
# molecules depend on round-off (docs/conventions.md), so regenerating would change the circuits. Only write a
# new file if none exists.
[ -f hardware/h4_R1.500_layers.npz ] && { echo "frozen export exists; not overwriting"; exit 0; }
lstar export-hw configs/hardware.yaml --task h4_R1.500_canonical_chi8 --layers 1 2 3 4 5 6 --out hardware/h4_R1.500_layers.npz
