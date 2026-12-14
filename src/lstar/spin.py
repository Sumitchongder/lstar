"""Spin-1/2 Heisenberg chain with a staggered field (the model of Watanabe et al., arXiv:2605.30141, Eq. 11).

    H = J sum_{i=1}^{N-1} S_i . S_{i+1} + h_z sum_{i=1}^{N} (-1)^i S_i^z ,  S = sigma / 2, open boundaries.

Spin up is |0> (sigma^z = +1). Site k = 0..N-1 corresponds to i = k + 1 and to bit N-1-k of the basis index.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def heisenberg_staggered(n: int, hz: float, J: float = 1.0) -> sp.csr_matrix:
    dim = 2**n
    idx = np.arange(dim)
    bits = (idx[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1  # bits[:, k] = state of site k (1 = down)
    sz = 0.5 * (1 - 2 * bits)  # S^z eigenvalues
    diag = J * np.sum(sz[:, :-1] * sz[:, 1:], axis=1)
    sign = np.array([(-1) ** (k + 1) for k in range(n)])
    diag = diag + hz * (sz @ sign)
    rows, cols, vals = [idx], [idx], [diag]
    for k in range(n - 1):
        anti = bits[:, k] != bits[:, k + 1]
        src = idx[anti]
        flip = (1 << (n - 1 - k)) | (1 << (n - 2 - k))
        rows.append(src ^ flip)
        cols.append(src)
        vals.append(np.full(src.size, 0.5 * J))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim))


def neel_state(n: int) -> np.ndarray:
    """|0101...> (up on site 0)."""
    v = np.zeros(2**n)
    v[int("".join("01"[k % 2] for k in range(n)), 2)] = 1.0
    return v


def heisenberg_as_fermions(n: int, hz: float, J: float = 1.0) -> tuple[np.ndarray, np.ndarray, float]:
    """(h1, eri, ecore) of spinless fermions equivalent to ``heisenberg_staggered`` (n_i = 1 for spin down).

    S^+_i S^-_{i+1} + h.c. -> hopping J/2 (nearest neighbours: no Jordan-Wigner string), S^z_i = 1/2 - n_i.
    Used with n/2 alpha electrons and no beta electrons, so that a spatial-orbital DMRG (block2) gives a qubit
    MPS of the same bond dimension. Checked against the spin Hamiltonian in tests/test_dmrg.py.
    """
    h1 = np.zeros((n, n))
    eri = np.zeros((n, n, n, n))
    ecore = 0.0
    sign = np.array([(-1) ** (k + 1) for k in range(n)], dtype=float)
    for i in range(n - 1):
        h1[i, i + 1] = h1[i + 1, i] = J / 2
        h1[i, i] -= J / 2
        h1[i + 1, i + 1] -= J / 2
        eri[i, i, i + 1, i + 1] = eri[i + 1, i + 1, i, i] = J
        ecore += J / 4
    for k in range(n):
        h1[k, k] -= hz * sign[k]
        ecore += hz * sign[k] / 2
    return h1, eri, ecore
