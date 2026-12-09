# Conventions

## States and qubits
* A state of n qubits is a vector of length 2^n; site k is axis k of `psi.reshape((2,)*n)` (site 0 = most
  significant bit). Site k is Qiskit qubit n−1−k, so Qiskit statevectors equal ours without reordering.
* Jordan–Wigner: site k holds spin orbital `order[k]` (labels α_p = p, β_p = norb + p); |1⟩ = occupied;
  a†_k = Z_0 … Z_{k−1} (X_k − iY_k)/2. PySCF CI vectors are mapped with the sign of the permutation from
  canonical creation order (all α ascending, then all β ascending) to the site order. Matrix elements are tested
  against an independent JW construction (`tests/test_fermion.py`).
* Interleaved layout: α_p, β_p on adjacent sites; blocked: all α, then all β.

## MPD encoder
* One layer: left-canonical χ = 2 truncation of the current state; each tensor completed to a unitary by QR
  (kernel completion, no optimisation). P = G_0 G_{0,1} … G_{n−2,n−1} prepares the truncation from |0…0⟩; the
  layer applied to the untruncated state is U = P†. n−1 two-qubit gates and one one-qubit gate per layer.
* Encoder with l layers: P_1 … P_l |0…0⟩ (P_l acts first). F(l) = |⟨ψ_exact|P_1 … P_l|0⟩|².
* Non-uniqueness: if the 2nd and 3rd Schmidt values of a bond coincide, the χ = 2 truncation is not unique, and
  the completion of each isometry is arbitrary. Results can depend on round-off in such cases
  (`scripts/robustness.py`).

## Schmidt-rank counting
χ_cut(l) is counted on the central bond (cut after site ⌊n/2⌋). χ_max = 2^⌊n/2⌋.
* `weight:eps` — smallest k such that the discarded weight Σ_{i>k} s_i² ≤ eps (s normalised). **Primary:
  weight 1e-10.**
* `rel:tol` — number of s_i > tol·s_0.

Why it matters: the MPD layer applied to a bond-χ state creates new singular values that are tiny but nonzero.
In the Heisenberg reproduction (N = 16, h_z = 0.5) the curve r(l) reaches 0.95 after about 8 layers with weight
1e-10, but never saturates with relative 1e-3. L* changes by up to a factor of about 2 across reasonable
thresholds. Watanabe et al. do not state their threshold.

## Fits
Two-parameter logistic with plateau 1 (the paper's form) by bounded least squares over all layers 0…L_max;
L* = ln(1/r0 − 1)/γ. Three-parameter variant (free plateau A, L* at A/2) reported alongside. A fit is valid when
R² ≥ 0.95, max r ≥ 0.95 and r0 < 0.5.

## PITE
f_k(H) = m0[cos(sΔτ_k(H − E_shift)) − (1/s) sin(sΔτ_k(H − E_shift))], m0 = 0.999, s = 22.34, E_shift = exact
ground energy. Success probability p_k = ‖f_k ψ‖²; P_cum = Π p_k; for molecules P also includes the weight of
the target sector (post-selection on N_α, N_β). sΔτ_max = 0.62π/Δ, Δ = gap to the next eigenvalue of the target
sector. Linear ramp from 0.1·Δτ_max over K_safe steps (the paper does not state Δτ_min). Operators are evaluated
exactly (no Trotter error); Trotter cost enters only through the gate-count model.

## Units
Energies in hartree; chemical accuracy 1.5936 × 10⁻³ Ha; bond lengths in Å.
