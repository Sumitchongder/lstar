# Commands

All commands are run from the repository root. Replace `<user>` with your HPC user name.

## 1. Create the GitHub repository and push (Windows PowerShell, from `E:\Projects\lstar`)

Create an empty repository named `lstar` on github.com (no README, no licence, no .gitignore), then:

```powershell
cd E:\Projects\lstar
git init -b main
git add .
git status            # check: no .env, no qiskit-ibm.json, no results/ folders
git commit -m "lstar 0.1.0: MPD encoding, rank-law fits, molecular pipeline, PITE, HPC and QPU tooling"
git remote add origin https://github.com/Sumitchongder/lstar.git
git push -u origin main
```

Later updates: `git add -A; git commit -m "<what changed>"; git push`.

Tag the version used for the paper once the results are final:

```powershell
git tag -a v1.0.0 -m "version used for the arXiv submission"
git push origin v1.0.0
```

## 2. HPC (all work runs in Slurm jobs; the login node only runs git and sbatch)

```bash
cd /scratch/data/$USER
git clone https://github.com/Sumitchongder/lstar.git
cd lstar
mkdir -p logs
sbatch hpc/00_setup_env.sbatch          # once; wait until it finishes: squeue -u $USER
tail -n 5 logs/setup_*.log              # must end with "OK 0.1.0 ..."
bash hpc/submit_all.sh                  # smoke -> Heisenberg kill test -> systems -> runs (array) -> analysis; hardware export
```

`submit_all.sh` makes the molecular runs depend on the kill-test job, which exits with code 3 if the kill test
fails; the runs then never start (`squeue` shows `DependencyNeverSatisfied`; cancel them with `scancel`).

Monitor and inspect:

```bash
squeue -u $USER
tail -n 50 logs/heis_<jobid>.log
tail -n 20 logs/run_lstar_run_<arrayid>_3.log
lstar tasks configs/main.yaml | wc -l            # 618 tasks (login node: listing only, no computation)
ls results/main/runs/*.json | wc -l               # finished tasks
```

A run array that hit the time limit is resumed by submitting it again (finished tasks are skipped):

```bash
sbatch hpc/04_run_array.sbatch configs/main.yaml
```

24-qubit runs and the robustness check:

```bash
sbatch hpc/05_large.sbatch
sbatch --partition=small --time=12:00:00 --cpus-per-task=4 --mem=12gb -N 1 -n 1 \
       --output=logs/robust_%j.log --wrap "source hpc/env.sh && python scripts/robustness.py configs/main.yaml --max-qubits 16"
```

Copy results to your laptop (run on the laptop):

```powershell
scp -r <user>@<hpc-host>:/scratch/data/<user>/lstar/results/main/tables  E:\Projects\lstar\results\main\
scp -r <user>@<hpc-host>:/scratch/data/<user>/lstar/results/main/figures E:\Projects\lstar\results\main\
scp <user>@<hpc-host>:/scratch/data/<user>/lstar/results/main/summary.json E:\Projects\lstar\results\main\
```

## 3. IBM Quantum account (once, in a terminal; never in the notebook or the repository)

```powershell
python -c "from getpass import getpass; from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token=getpass('API key: '), instance=getpass('CRN: '), overwrite=True)"
```

The key is stored in `%USERPROFILE%\.qiskit\qiskit-ibm.json`. Never commit that file (it is in `.gitignore`).

## 4. QPU run (laptop)

```powershell
pip install -e ".[dev,hardware]"
git pull                                  # gets hardware/h4_R1.500_layers.npz produced by hpc/07_hw_export.sbatch
jupyter lab notebooks/qpu_h4_depth_scan.ipynb
```

Run the cells in order: noiseless check, FakeFez simulation, then the QPU cell. Commit the result folder:

```powershell
git add -f results/qpu/<dir>
git commit -m "QPU depth scan, <backend>, <date>"
git push
```

## 5. Local smoke test (laptop, a few minutes)

```powershell
pip install -e ".[dev]"
pytest -q
lstar systems configs/smoke.yaml
lstar run configs/smoke.yaml --all --workers 2
lstar analyze configs/smoke.yaml
lstar figures configs/smoke.yaml
```

## 6. Post-hoc checks and paper statistics (December 2026)

```bash
cd /scratch/data/$USER/lstar
git pull
a=$(sbatch --parsable hpc/08_posthoc_array.sbatch)      # 158 DMRG-reference tasks, 6 x 16 CPUs
h=$(sbatch --parsable hpc/09_heisenberg_posthoc.sbatch) # Heisenberg checks, 16 CPUs, test partition
sbatch --dependency=afterok:${a}:${h} hpc/10_paper.sbatch
```

The last job writes `results/paper_bundle.tgz` (tables, statistics, figures). Copy it to the laptop with
`scp <user>@<host>:/scratch/data/<user>/lstar/results/paper_bundle.tgz E:\Projects\lstar\results\`.

## 7. Final checks and bundle (December 2026)

```bash
cd /scratch/data/$USER/lstar
git pull
scancel 612165                                   # old paper job (superseded by 13_final)
x=$(sbatch --parsable hpc/11_extra.sbatch)       # H4/6-31G, H2O, extended depth: ~1-3 h, test partition
sbatch hpc/12_extra_large.sbatch                 # H6/6-31G 24 qubits: up to ~1-2 days (optional for the first draft)
sbatch --dependency=afterok:612163:${x} hpc/13_final.sbatch
```

`13_final.sbatch` writes `results/paper_bundle_final.tgz`; rerun it after `12_extra_large` finishes to include it.

## 8. v0.3.2: DMRG references as best of five starts (15 Dec 2026)

Login node: only git / sbatch / squeue / sacct / ls / tail. Archiving runs inside job 15.

```bash
cd /scratch/data/$USER/lstar && git pull
a=$(sbatch --parsable hpc/15_archive_dmrg.sbatch)
p=$(sbatch --parsable --dependency=afterok:${a} hpc/08_posthoc_array.sbatch)
x=$(sbatch --parsable --dependency=afterok:${a} hpc/16_extra_dmrg.sbatch)
sbatch --dependency=afterok:${p}:${x} hpc/13_final.sbatch
```
6 × 16 + 16 = 112 CPUs. A failing task no longer stops `lstar run`: it is printed as `FAILED` and the job ends
with exit code 1 (so 13_final will not start; check `grep FAILED logs/post_*.log logs/xdmrg_*.log`).
