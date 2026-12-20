# lstar: testing the logistic Schmidt-rank rule (L*) of MPD encodings for molecules

[![CI](https://github.com/Sumitchongder/lstar/actions/workflows/ci.yml/badge.svg)](https://github.com/Sumitchongder/lstar/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Watanabe *et al.* ([arXiv:2605.30141](https://arxiv.org/abs/2605.30141)) prepare ground states in three stages:
an MPS from DMRG, a layered optimisation-free matrix-product-disentangler (MPD) encoder
([Ran, PRA 101, 032310 (2020)](https://doi.org/10.1103/PhysRevA.101.032310)), and probabilistic imaginary-time
evolution (PITE). For a spin chain they find that the central-bond Schmidt rank grows logistically with the
number of encoder layers and use the logistic midpoint L* to decide when to stop encoding and start PITE.

This repository tests that rule on molecular Hamiltonians (H4 to H12 chains, LiH, N2 active spaces; 8 to 24 qubits)
across bond lengths, orbital bases and orbital orderings, and measures two things that matter only for
fermions: the particle-number/S_z leakage of the encoder, and the modelled cost of PITE from the encoded state.

**Paper:** S. T. Chongder, *Layered matrix-product-state encoding of molecular ground states: testing a logistic
Schmidt-rank rule* (manuscript in `paper/`, arXiv submission planned for January 2027).

## Main findings

* **Spin chain.** The logistic law and the linear growth of L* with N are reproduced qualitatively, but L*
  depends on the threshold used to count the Schmidt rank, by up to a factor of about two.
* **H1, validity (not supported).** 79% of molecular fits are valid (95% CI 70 to 88%), below the 80% rule:
  nearly all hydrogen chains, 27% for LiH, 28 to 61% for N2, 2 of 18 for H2O.
* **Reference construction (post hoc).** With variational DMRG references instead of truncations of the exact
  state, valid fits drop from 74% to 37% on the same 158 targets; for LiH none is valid although the DMRG
  references are nearly exact. In 17 stretched cases the lowest-energy bond-M DMRG state is nearly orthogonal
  to the ground state.
* **H2, what sets L* (not supported).** L* is set by the number of qubits (0.45 layers per qubit for hydrogen
  chains), not by correlation strength.
* **H3, hand-off depth (not supported).** round(L*) is within one layer of the cheapest depth in 8% of cases
  under two gate models; stopping at L* costs a median 1.7 times the minimum, yet starting PITE from the
  encoder is still 1.4 times cheaper than from Hartree-Fock.
* **H4, orbital ordering.** Fiedler orders lower L* significantly but by only 0.08 layers (median).
* **Leakage and round-off.** The encoder leaks up to 7% (median) out of the particle-number sector, and L*
  moves by a median 0.5 layers under perturbations of norm 1e-8.
* **Hardware (ibm_marrakesh, ibm_fez, 8-qubit H4).** Hartree-Fock has a lower energy than every encoder depth.

## What is implemented

| Module | Content |
|---|---|
| `mps.py` | TT-SVD, Schmidt values, Ran-type MPD layers (kernel completion), gate application |
| `encode.py` | layer-by-layer encoding; singular values, F(l), truncation fidelity per layer |
| `counting.py` | Schmidt-rank conventions (discarded weight, relative threshold); primary = weight 1e-10 |
| `fit.py` | logistic law r(l) = 1/[1+(1/r0−1)e^{−γl}], L* = ln(1/r0−1)/γ, and a free-plateau variant |
| `spin.py` | staggered-field Heisenberg chain (the paper's model) |
| `molecules.py` | PySCF RHF/CASCI integrals, canonical or Löwdin orbitals, FCI ground and first excited state |
| `fermion.py` | JW mapping of CI vectors with fermionic signs for any spin-orbital order; sector Hamiltonian (PySCF matvec); independent JW Pauli construction (tests, hardware observables, gate model) |
| `orderings.py` | orbital entropies and mutual information from the FCI vector; canonical, Fiedler, GA orders |
| `pite.py` | Watanabe's first-order PITE schedule, exact dense or Chebyshev evaluation, K_safe, P_cum |
| `circuits.py` | Qiskit encoder circuits (verified against the NumPy encoder), CNOT counts, Trotter gate model |
| `pipeline.py`, `config.py`, `cli.py` | tasks, resumable runs, YAML studies, `lstar` command |
| `analysis.py`, `figures.py` | tables, pre-specified hypothesis tests, sensitivity to all conventions, figures + CSV |
| `hardware.py` | export of encoder layers, EstimatorV2/SamplerV2 runs (QPU, noisy or ideal simulation), report |
| `dmrg.py` | block2 DMRG: energy cross-check, and DMRG references (lowest-energy state of five DMRG runs at bond dimension M) |

## Heisenberg reproduction (kill test)

N = 8–16, h_z ∈ {0, 0.01, 0.5, 1}, χ = N, 8N layers (`configs/heisenberg.yaml`).

* The logistic shape and L* growing linearly with N are reproduced (all fits R² ≥ 0.95 for N ≥ 10;
  slopes 0.48–0.78 layers per site, linear R² 0.97–0.996, with the primary convention; HPC run).
* Absolute L* values depend on the unstated threshold used to count the Schmidt rank (factor up to ≈ 2
  between reasonable choices). We therefore call the reproduction qualitative and report every result under
  seven conventions (`docs/conventions.md`).

## Quick start

```bash
pip install -e ".[dev]"            # add ,dmrg for block2 and ,hardware for IBM Runtime
pytest -q
lstar systems configs/smoke.yaml && lstar run configs/smoke.yaml --all --workers 2
lstar analyze configs/smoke.yaml && lstar figures configs/smoke.yaml
```

Full study on a Slurm cluster: `bash hpc/submit_all.sh` (see `docs/commands.md`). Hardware depth scan:
`notebooks/qpu_h4_depth_scan.ipynb`.

## Documents

* `REPRODUCE.md`: which command produces every table and figure of the paper

* `docs/research_plan.md`: question, prior work, design, hypotheses H1–H4 with decision rules (fixed before the molecular runs)
* `docs/conventions.md`: qubit order, JW signs, encoder, rank counting, fits, PITE
* `docs/deviations.md`: every change to the original plan, dated, with the reason
* `docs/references.md`: references checked online, and those not yet verified
* `docs/commands.md`: GitHub, HPC, IBM account, QPU and local commands

## Reproducibility

Every run writes the singular values of every layer, the fidelities and the gates themselves
(`results/<study>/runs/*.npz`), so rank curves can be recounted under any convention without rerunning.
Systems (integrals, FCI vectors, orbital entropies, orderings) are stored in `results/<study>/systems`.
The MPD construction is not unique when Schmidt values are degenerate; `scripts/robustness.py` measures how
much this matters.

## Licence and citation

Apache-2.0. If you use this code, please cite it via `CITATION.cff` and cite Watanabe *et al.* and Ran.

AI assistance: the code and documents were drafted with an AI assistant (Claude, Anthropic) and checked,
run and are maintained by the author, who takes responsibility for them.
