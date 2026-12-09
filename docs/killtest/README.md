# Heisenberg kill test (frozen copy, 9 Dec 2026)

Produced with `lstar run configs/heisenberg.yaml --all` and `lstar analyze/figures configs/heisenberg.yaml`
(lstar 0.1.0). `summary.json` holds the verdict under the relaxed (0.95) and first (0.999) plateau rules
(`killtest`, `killtest_strict_plateau`) and the L*-vs-N fits for every counting convention. The HPC job
`hpc/02_heisenberg.sbatch` recomputes all of this.
