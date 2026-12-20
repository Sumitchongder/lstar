# Reproducing every number, table and figure

All heavy steps run on a Slurm cluster (`hpc/`); analysis steps also run on a laptop once the run files exist.
Exact package versions of the production runs: `environment/requirements-lock-hpc.txt`, `environment/versions-hpc.txt`.

| Paper item | Produced by | Command |
|---|---|---|
| Heisenberg reproduction and threshold sensitivity (Fig. 1) | `configs/heisenberg.yaml` | `sbatch hpc/02_heisenberg.sbatch` |
| Heisenberg reference and round-off checks (Sec. IV A) | `scripts/heisenberg_posthoc.py` | `sbatch hpc/09_heisenberg_posthoc.sbatch` |
| Molecular study, H1 to H4 (Figs. 2, 3, 5; Table II) | `configs/main.yaml` | `sbatch hpc/03_systems.sbatch configs/main.yaml` then `sbatch hpc/04_run_array.sbatch configs/main.yaml` |
| 24-qubit H12 (Fig. 2) | `configs/large.yaml` | `sbatch hpc/05_large.sbatch` |
| DMRG-reference check, five DMRG starts per task (Fig. 4, Table VII) | `configs/posthoc.yaml`, `configs/extra.yaml` | `sbatch hpc/15_archive_dmrg.sbatch`, then `hpc/08_posthoc_array.sbatch` and `hpc/16_extra_dmrg.sbatch` (see `docs/commands.md`, section 8) |
| Basis-set and geometry checks: H4/6-31G, H2O, H6/6-31G (Fig. 2) | `configs/extra.yaml`, `configs/extra_large.yaml` | `sbatch hpc/11_extra.sbatch`, `sbatch hpc/12_extra_large.sbatch` |
| Extended depth, 12N layers (Sec. IV E) | `configs/extended.yaml` | `sbatch hpc/11_extra.sbatch` |
| Robustness to round-off (Sec. IV G) | `scripts/robustness.py` | see `docs/commands.md` |
| Statistics, cost-model sensitivity, results bundle (Tables V, VI) | `scripts/paper_stats.py`, `scripts/paper_figures.py` | `sbatch hpc/13_final.sbatch` |
| Hardware runs (Fig. 6, Table III) | `notebooks/qpu_h4_depth_scan.ipynb` | results in `results/qpu/20261214-142022_qpu` (ibm_marrakesh), `results/qpu/20261214-143229_qpu` (ibm_fez) |
| Hardware diagnostics and figure | `scripts/qpu_diagnostics.py`, `scripts/qpu_figure.py` | `python scripts/qpu_diagnostics.py results/qpu/<dir>`; `python scripts/qpu_figure.py --run ibm_marrakesh=results/qpu/20261214-142022_qpu --run ibm_fez=results/qpu/20261214-143229_qpu --sim results/qpu/20261214-143148_simulate` |
| Manuscript figures 1 to 5, Tables II, III, V, VI, VII (from the results bundle) | `paper/analysis/make_paper_assets.py` | `python paper/analysis/make_paper_assets.py --results results --out paper` |
| Manuscript | `paper/main.tex` | `cd paper && latexmk -pdf main.tex` |

Pre-specified hypotheses and decision rules: `docs/research_plan.md` (version 1, 9 Dec 2026, before the molecular
production runs). Every later change: `docs/deviations.md`, dated, with the reason and whether it was decided
before or after the relevant results.
