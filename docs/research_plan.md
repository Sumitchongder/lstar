# Research plan: testing the logistic Schmidt-rank rule (L*) for molecules

Working title: *Matrix-product-state encoding limits for strongly correlated molecules: testing the logistic
Schmidt-rank rule for DMRG-guided PITE*

Plan version 1, fixed on 9 December 2026, **before the molecular production runs**. At this date the only
molecular calculations run were software tests on H4 (8 qubits) and LiH (12 qubits) and a runtime check on
one geometry each of H6, H8 and H10 (no hypothesis statistics were computed). The Heisenberg kill test
(Sec. 3) was completed before this version. Later changes go to `docs/deviations.md` with a date and a reason.

## 1. Question and prior work

Watanabe, Nishi, Kosugi, Tsuneyuki and Matsushita (arXiv:2605.30141) prepare ground states in three stages:
an MPS from DMRG, a layered, optimisation-free matrix-product-disentangler (MPD) encoder (Ran, PRA 101, 032310
(2020)), then probabilistic imaginary-time evolution (PITE). For the staggered-field Heisenberg chain they
report that the central-bond Schmidt rank of the disentangled state grows logistically with the number of
layers, define L* from the logistic fit, report L* = O(N), and use L* as the hand-off point to PITE.

The question here is whether that rule carries over to molecular Hamiltonians under the Jordan–Wigner map,
where (i) the qubit order is a choice (orbital ordering, spin layout), (ii) the encoder does not conserve particle
number or S_z, and (iii) correlation strength can be tuned by bond stretching.

Closest prior work found (searched 9 Dec 2026):

* Liu, Chang, Li, Fang, arXiv:2610.33834 (Oct 2026) benchmark MPS-to-circuit compilers, including Ran's MPD,
  for H10, H20, H50 at 1.0 Å (orthogonalised AOs), iron–sulfur clusters and FeMoco. They do not study the
  Schmidt-rank growth law, a layer stopping rule tied to rank growth, symmetry leakage (listed as future work),
  orbital-ordering effects, bond stretching, or a hand-off to imaginary-time evolution.
* Mansuroglu & Schuch, PRA 113, 042430 (2026); Szołdra, Mukherjee, Schmelcher, arXiv:2602.12042 (QST 2026);
  Green, Snow, Wang, arXiv:2512.20537: MPS preparation circuits (variational, sequential/brick-wall, Schmidt
  spectrum optimisation), not molecules-specific rank laws.
* Fomichev et al., PRX Quantum 5, 040339 (2024): initial-state preparation for quantum chemistry (energy
  distribution as quality metric).

What would be new: a test of the logistic rank law and of L* as a depth rule on molecular Hamiltonians across
bond lengths, orbital bases and orderings, plus the particle-number/S_z leakage of MPD encoders and the PITE cost
from the encoded state. Nothing here claims a new encoding or PITE algorithm.

## 2. Design

| Item | Choice |
|---|---|
| Systems | H4, H6, H8, H10 linear chains (R = 0.75–3.0 Å, 6 points); LiH (1.0–4.0 Å); N2 CAS(6e,6o) and CAS(10e,8o) (0.9–2.4 Å). STO-3G. 8–20 qubits. H12 (24 qubits): encoding and leakage only. |
| Orbitals | RHF canonical; for H chains also Löwdin-orthogonalised AOs (local basis, as in arXiv:2610.33834). |
| Qubit layout | JW, spin orbitals interleaved (α_p, β_p adjacent); control: blocked (all α then all β), canonical order. |
| Orderings | canonical; Fiedler vector of the mutual-information Laplacian; GA minimising I_dist = Σ I_ij \|i−j\|² (seeded with canonical and Fiedler). |
| Reference MPS | TT-SVD of the FCI ground state at χ = N (the paper's choice), χ = 2N and exact. Optional block2 DMRG cross-check of the reference quality (`scripts/dmrg_crosscheck.py`). |
| Encoder | Ran-type MPD exactly as in the reproduction: per layer, kernel completion of the χ = 2 truncation, n−1 two-qubit gates + 1 one-qubit gate; L_max = 6N layers. |
| Rank counting | Primary: discarded weight ≤ 1e-10 (Sec. 3). Sensitivity: weight 1e-6, 1e-8; relative 1e-3, 1e-4, 1e-6, 1e-10. |
| Logistic fit | r(l) = 1/[1+(1/r0−1)e^{−γl}], L* = ln(1/r0−1)/γ; three-parameter variant with free plateau reported alongside. |
| Fit validity | R² ≥ 0.95, max r ≥ 0.95, r0 < 0.5. |
| PITE | Watanabe's first-order operator (m0 = 0.999, s = 22.34), E_shift = E_FCI, sΔτ_max = 0.62π/Δ (Δ = gap to next eigenvalue in the target (N_α, N_β) sector), linear ramp from 0.1 Δτ_max over K_safe steps (ε_alg = 5×10⁻⁷). Exact evaluation (dense eigendecomposition up to dimension 6000, Chebyshev otherwise). |
| Starts | HF determinant; encoder state at every l (stride for 20 qubits), post-selected on the target sector. |
| Success probability | P = w_sector × Π p_k up to chemical accuracy (1.5936 mHa). |
| Cost model | Encoder: CNOTs of each layer transpiled on a line (Qiskit, opt. level 2). PITE step k: controlled real-time evolution of length x_k = sΔτ_k, cut into ⌈x_k/δt⌉ second-order Trotter slices (δt = 0.5 Ha⁻¹), each costed by the Pauli-gadget count 2 × Σ 2w(P) (upper bound). HF in a rotated basis: 4 n_occ n_virt CNOTs. Expected cost = (encoder + slices × slice cost) / P. |
| 20-qubit PITE | Chebyshev evaluation is skipped (and recorded) when a step needs more than 20 000 terms, i.e. for very small gaps at long bond lengths; encoding and leakage are still computed. |
| Indicators | S_mid (central-bond entropy of the exact state in the chosen order), Σ s_i, max s_i, 1 − \|⟨HF\|ψ0⟩\|², I_dist, correlation energy, gap, N. |

## 3. Kill test (done before this plan): Heisenberg reproduction

Model and protocol as in the paper (N = 8–16, h_z ∈ {0, 0.01, 0.5, 1}, χ = N, 8N layers).

Finding that forced a convention: in exact arithmetic each layer creates many tiny Schmidt values, so the
rank count depends on an unstated threshold. With relative thresholds 1e-3 the ratio never saturates; with very
small thresholds the rank roughly doubles per layer. **Primary convention fixed on the Heisenberg data:
discarded weight ≤ 1e-10** (standard DMRG truncation criterion, scale-free). This was chosen because, of the
conventions tried, it gave valid fits for all (N ≥ 10, h_z) cases with a plateau rule of 0.95; relative 1e-6
does too and is reported as a sensitivity analysis.

Criterion (per h_z): all fits valid for N ≥ 10, L* increasing with N, linear fit of L* vs N with R² ≥ 0.9.
Result (weight 1e-10, official HPC run; the local kill test of 9 Dec gave slightly different values because
the MPD construction is sensitive to round-off, see §5): pass for all four h_z. Slopes 0.48–0.78 layers per
site (linear R² 0.97–0.996); L*(N = 16) = 3.67, 3.77, 6.15, 6.91 for h_z = 0, 0.01, 0.5, 1. With the first
plateau rule (max r ≥ 0.999) only h_z = 1 fails (N = 14 and 16); see `docs/deviations.md`. L* differs by up
to a factor of about 2 between thresholds (N = 14, h_z = 0.5: 2.13 to 4.71 across the three conventions that
are valid for every case, 2.13 to 6.65 across all conventions with a valid fit). The reproduction is therefore **qualitative**: logistic shape
and linear-in-N growth are reproduced, absolute L* values depend on the threshold, so every result is reported
under all seven conventions.

PITE in the spin model (local kill test, 9 Dec): from the MPD state at l ≥ 2 (h_z = 0.5, N = 16) chemical-accuracy
convergence needed 2–3 steps with P ≈ 0.99, versus 8 steps and P ≈ 0.46 from the Néel state. (Not part of the
HPC bundle and not quoted in the paper.)

## 4. Hypotheses and decision rules (molecules)

All tests use the primary convention, χ = N and interleaved orderings unless stated; every test is repeated for
every convention in `summary.json["sensitivity"]` and reported in full.

* **H1 (law holds).** Fraction of valid logistic fits ≥ 0.8. Otherwise we report that the logistic law does not
  describe molecular MPD encodings in general and characterise when it fails (system size, bond length).
* **H2 (correlation predicts L*).** Canonical ordering, valid fits: adding any one indicator to a linear model
  L* ~ N raises adjusted R² by ≥ 0.1. All five indicators are reported; the best one is labelled exploratory.
* **H3 (L* as a depth rule).** round(L*) is within one layer of the depth l_opt that minimises the expected CNOT
  cost to chemical accuracy in ≥ 70 % of valid tasks. We also report the median cost ratio C(L*)/C(l_opt).
* **H4 (ordering).** Fiedler and GA orders give lower L* than canonical: one-sided Wilcoxon signed-rank test,
  p < 0.01, over systems where both fits are valid.
* **Descriptive (no decision rule):** sector leakage vs l; χ = 2N and exact references; blocked vs interleaved;
  Löwdin vs canonical orbitals; F(L*); l at which the encoder alone reaches chemical accuracy after
  post-selection.

Expected small-system behaviour (stated in advance): at 8 qubits χ = N gives r0 = N/χ_max = 1/2, so L* is
degenerate; H4/8-qubit tasks are reported but excluded from H1–H4 (n ≥ 10 qubits only).

## 5. Robustness checks (pre-specified)

* MPD non-uniqueness: when the second and third Schmidt values of a bond coincide the χ = 2 truncation is not
  unique and results can depend on round-off. This is already visible for H4 (R = 1.5 Å): repeated builds
  differing only at round-off level gave F(l = 4) between 0.948 and 0.966. `scripts/robustness.py` perturbs the target by norm 1e-8 (5 seeds)
  and reports the spread of L* and F(L*). If the spread of L* exceeds 1 layer for a task, that task is flagged.
* DMRG cross-check of the reference energies (block2).
* Cost model: conclusions about l_opt are re-checked with the Trotter-slice cost set to zero (encoder-only
  view), halved, and with δt halved, to show which conclusions depend on the model.

## 6. Hardware (IBM, ≤ 10 QPU minutes)

H4/STO-3G, R = 1.5 Å, 8 qubits, canonical interleaved order, χ = N. Because L* is degenerate at 8 qubits (Sec. 4),
the hardware experiment is a **depth scan l = 1…6 plus HF**, measuring ⟨H⟩ of the raw encoder state (EstimatorV2,
TREX only, 1000 shots per measurement basis, 68 bases) and the target-sector weight (SamplerV2, 4000 shots);
estimated QPU time about 3 minutes. Question: at which depth does hardware noise
overtake the noiseless gain? The circuits are frozen in `hardware/h4_R1.500_layers.npz` (9 Dec 2026; noiseless
errors 124, 90, 62, 35, 27, 15 mHa for l = 1…6). Prediction from the FakeFez noise model without mitigation:
lowest energy at l = 1–2 (138 mHa), sector weight falling from 0.91 (l = 1) to 0.70 (l = 6). The hardware
result is reported whatever it is. No claim about L* is made from hardware.

*Added 14 Dec 2026 (after the first run, before the second):* ibm_marrakesh gave lowest encoder energy at l = 1
(as predicted) but HF below every encoder depth and a flat sector weight ≈ 0.46, traced to physical qubit 98.
The identical circuits are repeated once on ibm_fez with the decision rule recorded in `docs/deviations.md`
(rule committed 14:30 IST, fez run submitted 14:32 IST).

*Outcome (14 Dec 2026).* ibm_fez (jobs dcfr1bfamn1s73atbplg, dcfr1bvamn1s73atbpn0): sector weight 0.738 (l = 1)
falling monotonically to 0.548 (l = 6); no single defective qubit (largest mean excess occupation −0.07).
The pre-specified rule is therefore not met in either branch: the weight decreases with depth as for gate
noise, but starts below the 0.8 threshold. Particle-number errors on fez are mostly losses (N < 4: 16 % at l = 1,
22 % at l = 6; N > 4: 9–16 %), on marrakesh mostly gains (N > 4: 42 % at l = 1), consistent with the qubit-98
fault there. On both devices HF (164 / 162 mHa above E_FCI) is below every encoder depth; the lowest encoder
energy is at l = 2 on fez (193 mHa) and l = 1 on marrakesh (269 mHa), in line with the prediction of a minimum
at l = 1–2. Reported: both runs, the per-qubit diagnostics, and the statement that on current hardware, without
error mitigation beyond TREX, the MPD encoder for H4 does not improve on HF at any depth tested.

## 7. What the paper will and will not claim

Will: whether the logistic law and L* = O(N) hold for these molecular systems under stated counting conventions;
how L* depends on correlation, orbital basis and ordering; how much particle-number leakage MPD encoders create;
the modelled PITE cost from encoded vs HF starts; one small hardware depth scan.

Will not: any claim of quantum advantage; any statement about other encoders or larger molecules beyond 24
qubits; hardware PITE; gate counts beyond the stated models.

## 8. Timeline and submission

HPC runs (December 2026), analysis and robustness checks, paper draft after the results. arXiv submission not
before January 2027 (two-per-month limit used in December). Target journal after arXiv: J. Chem. Theory
Comput., Phys. Rev. A or Phys. Rev. Research.

## 9. Outcome of the pre-specified tests (recorded 14 Dec 2026, primary convention, ≥ 10 qubits)

| | Rule | Result | Verdict |
|---|---|---|---|
| H1 | ≥ 80 % valid fits | 79.1 % (121/153); H chains 99 %, LiH 27 %, N2 CAS(6,6) 28 %, N2 CAS(10,8) 61 % | not supported |
| H2 | ΔR²_adj ≥ 0.10 beyond N | N alone 0.73; best indicator +0.05 | not supported |
| H3 | ≥ 70 % within one layer of l_opt | 7.8 %; median cost at L* = 1.72 × minimum; l_opt at the deepest evaluated layer in 44 % of tasks | not supported |
| H4 | Wilcoxon p < 0.01 | Fiedler p = 0.0009 (median −0.08 layers); GA p = 0.024 | Fiedler: significant but negligible effect; GA: not supported |
| H12 (24 qubits) | descriptive | 6/6 valid fits | n/a |

Robustness (valid fits, n ≤ 16): median L* spread under 1e-8 perturbations 0.50 layers; 16 % of tasks spread
> 1 layer (max 1.9). Starting PITE from the encoder at round(L*) instead of HF lowers the modelled expected cost by
a median factor 1.44 (HF cheaper in 24 % of tasks); at the cost-optimal depth by 2.4. Reference choice matters:
valid fraction 79 % (χ = N), 82 % (χ = 2N), 27 % (exact state).

## 10. Post-hoc analyses (decided after the results; reported as such)

1. DMRG references (M = N/2 and M = N) for molecules (`configs/posthoc.yaml`).
2. Heisenberg: DMRG vs TT-SVD references and round-off sensitivity of L* (`scripts/heisenberg_posthoc.py`).
3. Uncertainty and effect sizes, validity vs entanglement, near-optimal-depth analysis (`scripts/paper_stats.py`).

These can qualify or explain the pre-specified results but cannot replace them.
