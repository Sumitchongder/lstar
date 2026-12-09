# Deviations and decisions (dated)

| Date | Item | Original plan | Change | Reason | Decided before molecular results? |
|---|---|---|---|---|---|
| 9 Dec 2026 | Reference MPS | DMRG (block2/TeNPy) MPS at several χ | TT-SVD truncation of the FCI state at χ = N, 2N, exact; block2 DMRG as a cross-check of reference energies | Exact, deterministic, no optimiser noise; the systems are FCI-tractable. A qubit MPS of bond χ is not the same object as a spatial-orbital DMRG MPS of bond M. | Yes |
| 9 Dec 2026 | Rank-counting threshold | not specified (paper silent) | Primary: discarded weight 1e-10; six alternatives reported | Kill test showed strong threshold dependence | Yes (chosen on Heisenberg data) |
| 9 Dec 2026 | Fit validity plateau | max r ≥ 0.999 | max r ≥ 0.95 | With 0.999 the gapped N = 16 Heisenberg fits (R² 0.984–0.991, plateaus 0.984–0.996) were rejected although the logistic describes them well. Kill test: pass with 0.95, fails h_z = 0.5 and 1 with 0.999; both verdicts are written to `summary.json`. | Yes (changed after seeing the Heisenberg results) |
| 9 Dec 2026 | Leakage treatment in PITE | penalty λ(N−N_e)² + λS_z² | post-selection on the target (N_α, N_β) sector; success probability multiplied by the sector weight | H commutes with N_α, N_β, so post-selecting at the end is equivalent and needs no penalty parameter | Yes |
| 9 Dec 2026 | Néel-type start for molecules | Néel-type determinant | HF determinant (Néel kept for the spin model) | A Néel pattern has no natural meaning in a canonical MO basis | Yes |
| 9 Dec 2026 | Orbital bases | canonical | canonical + Löwdin for H chains | Closest prior work (arXiv:2610.33834) uses orthogonalised AOs; orbital locality is expected to change L* | Yes |
| 9 Dec 2026 | Hardware | L*−1, L*, L*+1 for a 6–8-qubit H chain | depth scan l = 1…6 + HF on H4 (8 qubits) | At 8 qubits χ = N gives r0 = 1/2, so L* is degenerate | Yes |
| 9 Dec 2026 | PITE Δτ_min | not stated in paper | 0.1 Δτ_max | needed to define the linear schedule | Yes |
| 9 Dec 2026 | Gate cost | transpiled PITE circuits | Pauli-gadget model for a controlled second-order Trotter slice (upper bound) × ⌈x_k/δt⌉ slices per PITE step, δt = 0.5 Ha⁻¹; transpiled CNOTs for encoder layers | Full PITE circuits at 20 qubits are impractical to transpile; the evolution length x_k = 0.62π/Δ grows as the gap closes, which a fixed per-step cost would hide | Yes |
| 9 Dec 2026 | 20-qubit PITE | all geometries | skipped (recorded) when > 20 000 Chebyshev terms per step | Stretched H10 has gaps ~10⁻⁴ Ha; exact evaluation would take thousands of CPU hours | Yes |
