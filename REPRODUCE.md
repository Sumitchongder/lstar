# Reproducing every number, table and figure

All heavy steps run on a Slurm cluster (`hpc/`); analysis steps also run on a laptop once the run files exist.
Exact package versions of the production runs: `environment/requirements-lock-hpc.txt`, `environment/versions-hpc.txt`.

| Paper item | Produced by | Command |
|---|---|---|
| Heisenberg reproduction, threshold sensitivity (Fig. 1, Table I) | `configs/heisenberg.yaml` | `sbatch hpc/02_heisenberg.sbatch` |
| Heisenberg reference and round-off checks (SI) | `scripts/heisenberg_posthoc.py` | `sbatch hpc/09_heisenberg_posthoc.sbatch` |
| Molecular study, H1–H4 (Tables II–III, Figs. 2–6) | `configs/main.yaml` | `sbatch hpc/03_systems.sbatch configs/main.yaml` then `sbatch hpc/04_run_array.sbatch configs/main.yaml` |
| 24-qubit H12 (Table II) | `configs/large.yaml` | `sbatch hpc/05_large.sbatch` |
| DMRG-reference check (Fig. 7, SI) | `configs/posthoc.yaml` | `sbatch hpc/08_posthoc_array.sbatch` |
| Basis-set and geometry checks: H4/6-31G, H2O, H6/6-31G (SI) | `configs/extra.yaml`, `configs/extra_large.yaml` | `sbatch hpc/11_extra.sbatch`, `sbatch hpc/12_extra_large.sbatch` |
| Extended depth (SI) | `configs/extended.yaml` | `sbatch hpc/11_extra.sbatch` |
| Robustness to round-off (SI) | `scripts/robustness.py` | see `docs/commands.md` |
| DMRG energy cross-check (SI) | `scripts/dmrg_crosscheck.py` | `sbatch hpc/06_analyze.sbatch` |
| Statistics, cost-model sensitivity, all paper figures | `scripts/paper_stats.py`, `scripts/paper_figures.py` | `sbatch hpc/13_final.sbatch` |
| Hardware runs (Fig. 8) | `notebooks/qpu_h4_depth_scan.ipynb` | results in `results/qpu/20261214-142022_qpu` (ibm_marrakesh), `results/qpu/20261214-143229_qpu` (ibm_fez) |
| Hardware diagnostics and figure | `scripts/qpu_diagnostics.py`, `scripts/qpu_figure.py` | `python scripts/qpu_diagnostics.py results/qpu/<dir>`; `python scripts/qpu_figure.py --run ibm_marrakesh=results/qpu/20261214-142022_qpu --run ibm_fez=results/qpu/20261214-143229_qpu --sim results/qpu/20261214-143148_simulate` |

Pre-specified hypotheses and decision rules: `docs/research_plan.md` (version 1, 9 Dec 2026, before the molecular
production runs). Every later change: `docs/deviations.md`, dated, with the reason and whether it was decided
before or after the relevant results.
