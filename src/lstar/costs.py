"""Gate-count models for one controlled second-order Trotter slice of exp(-i dt H) (the PITE building block).

Two models, both CNOT counts with all-to-all connectivity (connectivity and SWAPs are ignored in both, as stated
in the paper):

* ``pauli``: every Jordan-Wigner Pauli string P of weight w is a controlled Pauli gadget (2w CNOTs); a
  second-order slice sweeps the terms twice. An upper bound (no gate cancellation); used in the main study.
* ``df``: double factorisation (Motta et al., npj Quantum Inf. 7, 83 (2021)). The two-electron tensor is written
  as sum_l (sum_ij L^l_ij a+_i a_j)^2; each leaf is an orbital rotation (a Givens network of N(N-1)/2 rotations
  per spin, 2 CNOTs each) around a diagonal Coulomb operator. Only the diagonal part needs the PITE control
  (U D U^dag controlled = U (controlled D) U^dag): controlled Z_p Z_q terms are weight-3 gadgets (4 CNOTs), controlled
  Z_p terms 2 CNOTs. Consecutive rotations are merged, so a sweep has (L + 1) rotations and (L + 1) diagonal
  layers (one for the one-body part). Leaves are kept down to eigenvalue ``tol`` (Ha).

These are models, used only to compare starting states and depths at fixed Hamiltonian; ``scripts/paper_stats.py``
reports every cost conclusion under both models and several slice lengths.
"""

from __future__ import annotations

import numpy as np


def df_rank(eri: np.ndarray, tol: float = 1e-6) -> int:
    """Number of leaves of the first (eigenvalue) factorisation of the ERI supermatrix kept at |lambda| > tol."""
    n = eri.shape[0]
    v = np.asarray(eri).reshape(n * n, n * n)
    w = np.linalg.eigvalsh(0.5 * (v + v.T))
    return int(np.count_nonzero(np.abs(w) > tol))


def df_slice_cx(norb: int, n_leaves: int) -> int:
    """CNOTs of one controlled second-order Trotter slice in the double-factorised model."""
    n_so = 2 * norb
    givens = 2 * (norb * (norb - 1) // 2) * 2  # two spins, 2 CNOTs per Givens rotation
    diag = 4 * (n_so * (n_so - 1) // 2) + 2 * n_so
    sweep = (n_leaves + 1) * (givens + diag)
    return int(2 * sweep)


def pauli_slice_cx(weights: np.ndarray) -> int:
    """CNOTs of one controlled second-order Trotter slice in the Pauli-gadget model (same as circuits.py)."""
    return int(2 * np.sum(2 * np.asarray(weights)))


def pite_cx(x_steps, k: int, slice_cx: int, dt: float) -> int:
    """CNOTs of the first ``k`` PITE steps with step evolution lengths ``x_steps`` cut into slices of length dt."""
    if not k:
        return 0
    return int(sum(np.ceil(np.asarray(x_steps[:k]) / dt)) * slice_cx)
