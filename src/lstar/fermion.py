"""Jordan-Wigner qubit states and operators for molecular Hamiltonians.

Mode labels
-----------
Spin orbitals carry canonical labels ``alpha_p = p`` and ``beta_p = norb + p`` (p = 0..norb-1). A *mode order*
is a sequence ``order`` of length ``2 norb``: qubit site k holds the spin orbital ``order[k]``. Sites follow
``lstar.mps`` (site 0 = most significant bit of the basis index). A JW basis state with occupations n_k is

    |n_0 ... n_{n-1}> = (a+_{order[0]})^{n_0} ... (a+_{order[n-1]})^{n_{n-1}} |vac>.

PySCF FCI vectors ``c[ia, ib]`` are taken as determinants a+_{alpha string, ascending} a+_{beta string,
ascending}|vac>. Changing the creation order from canonical to ``order`` gives the sign
(-1)^{number of inversions}. Any other constant convention only changes a global sign per (n_alpha, n_beta)
sector; ``tests/test_fermion.py`` checks matrix elements against an independent JW construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyscf.fci import cistring, direct_spin1


# ---------------------------------------------------------------------------
# mode orders
# ---------------------------------------------------------------------------
def interleaved(spatial_order) -> np.ndarray:
    """alpha_p, beta_p adjacent, spatial orbitals in ``spatial_order``."""
    spatial_order = np.asarray(spatial_order, dtype=int)
    norb = len(spatial_order)
    return np.ravel(np.column_stack([spatial_order, spatial_order + norb]))


def blocked(spatial_order) -> np.ndarray:
    """all alpha (in ``spatial_order``) then all beta (same order)."""
    spatial_order = np.asarray(spatial_order, dtype=int)
    return np.concatenate([spatial_order, spatial_order + len(spatial_order)])


# ---------------------------------------------------------------------------
# CI vector <-> qubit vector
# ---------------------------------------------------------------------------
@dataclass
class SectorMap:
    """Positions and JW signs of the determinants of one (n_alpha, n_beta) sector in the qubit vector."""

    norb: int
    nelec: tuple[int, int]
    order: np.ndarray
    index: np.ndarray  # (na_str * nb_str,) qubit-vector index of each determinant (C order of c[ia, ib])
    sign: np.ndarray  # (na_str * nb_str,) +-1

    @property
    def nqubits(self) -> int:
        return 2 * self.norb

    @property
    def shape(self) -> tuple[int, int]:
        na = cistring.num_strings(self.norb, self.nelec[0])
        nb = cistring.num_strings(self.norb, self.nelec[1])
        return na, nb


def _occupations(norb: int, nelec: int) -> np.ndarray:
    strs = np.asarray(cistring.make_strings(range(norb), nelec), dtype=np.int64)
    return ((strs[:, None] >> np.arange(norb)[None, :]) & 1).astype(np.int8)


def sector_map(norb: int, nelec: tuple[int, int], order) -> SectorMap:
    order = np.asarray(order, dtype=int)
    n = 2 * norb
    if sorted(order.tolist()) != list(range(n)):
        raise ValueError("order must be a permutation of 0..2*norb-1")
    occ_a = _occupations(norb, nelec[0])
    occ_b = _occupations(norb, nelec[1])
    na, nb = len(occ_a), len(occ_b)
    # canonical occupation of every determinant, C order (ia slow, ib fast)
    occ = np.zeros((na * nb, n), dtype=np.int8)
    occ[:, :norb] = np.repeat(occ_a, nb, axis=0)
    occ[:, norb:] = np.tile(occ_b, (na, 1))
    occ_site = occ[:, order]  # occupation of qubit site k
    # inversions among occupied sites: k < k' with order[k] > order[k']
    inv = np.triu((order[:, None] > order[None, :]).astype(np.int32), k=1)
    occ_f = occ_site.astype(np.int32)
    n_inv = np.einsum("dk,dk->d", occ_f @ inv, occ_f)
    sign = 1 - 2 * (n_inv % 2)
    weights = (1 << (n - 1 - np.arange(n))).astype(np.int64)
    index = occ_site.astype(np.int64) @ weights
    return SectorMap(norb=norb, nelec=tuple(nelec), order=order, index=index, sign=sign.astype(np.int8))


def ci_to_qubit(ci: np.ndarray, smap: SectorMap) -> np.ndarray:
    v = np.zeros(2**smap.nqubits, dtype=np.result_type(ci.dtype, np.float64))
    v[smap.index] = smap.sign * np.ravel(ci)
    return v


def qubit_to_ci(psi: np.ndarray, smap: SectorMap) -> np.ndarray:
    """Component of ``psi`` in the sector (not renormalised), as a CI array."""
    return (smap.sign * psi[smap.index]).reshape(smap.shape)


def sector_weights(psi: np.ndarray, norb: int, order) -> dict[tuple[int, int], float]:
    """Norm squared of ``psi`` in each (n_alpha, n_beta) sector."""
    order = np.asarray(order, dtype=int)
    n = 2 * norb
    idx = np.arange(2**n, dtype=np.int64)
    p = np.abs(psi) ** 2
    na = np.zeros(2**n, dtype=np.int8)
    nb = np.zeros(2**n, dtype=np.int8)
    for k in range(n):
        bit = ((idx >> (n - 1 - k)) & 1).astype(np.int8)
        if order[k] < norb:
            na += bit
        else:
            nb += bit
    key = na.astype(np.int64) * (norb + 1) + nb
    tot = np.bincount(key, weights=p, minlength=(norb + 1) ** 2)
    return {(a, b): float(tot[a * (norb + 1) + b]) for a in range(norb + 1) for b in range(norb + 1) if tot[a * (norb + 1) + b] > 0}


# ---------------------------------------------------------------------------
# Hamiltonian in one sector (PySCF)
# ---------------------------------------------------------------------------
class SectorHamiltonian:
    """H restricted to one (n_alpha, n_beta) sector, applied with PySCF's direct_spin1 kernel."""

    def __init__(self, h1: np.ndarray, eri: np.ndarray, ecore: float, norb: int, nelec: tuple[int, int]):
        self.norb, self.nelec, self.ecore = norb, tuple(nelec), float(ecore)
        self.h2 = direct_spin1.absorb_h1e(h1, eri, norb, nelec, 0.5)
        na = cistring.num_strings(norb, nelec[0])
        nb = cistring.num_strings(norb, nelec[1])
        self.shape = (na, nb)
        self.dim = na * nb
        self.link = (cistring.gen_linkstr_index_trilidx(range(norb), nelec[0]), cistring.gen_linkstr_index_trilidx(range(norb), nelec[1]))
        self.hdiag = direct_spin1.make_hdiag(h1, eri, norb, nelec) + self.ecore

    def __matmul__(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v)
        if np.iscomplexobj(v):
            return self @ v.real + 1j * (self @ v.imag)
        out = direct_spin1.contract_2e(self.h2, v.reshape(self.shape), self.norb, self.nelec, link_index=self.link)
        return np.ravel(out) + self.ecore * np.ravel(v)

    def linear_operator(self):
        from scipy.sparse.linalg import LinearOperator

        return LinearOperator((self.dim, self.dim), matvec=lambda x: self @ x, dtype=np.float64)


# ---------------------------------------------------------------------------
# Independent JW construction (Pauli strings as bit masks); used for tests, hardware observables and costs
# ---------------------------------------------------------------------------
def _ladder(site: int, n: int, dagger: bool) -> list[tuple[complex, int, int]]:
    """a or a+ on ``site`` as Pauli terms (coef, xmask, zmask); masks use bit (n-1-site) like the state index.

    a+ = Z_{<k} (X - iY)/2, a = Z_{<k} (X + iY)/2, with Y = i X Z represented as (x=1, z=1) and phase handled
    by the symplectic convention P(x, z) = i^{x.z} X^x Z^z.
    """
    b = 1 << (n - 1 - site)
    zstr = 0
    for k in range(site):
        zstr |= 1 << (n - 1 - k)
    # X = P(b, 0); Y = P(b, b) (Hermitian with the i^{x.z} phase)
    s = 1j if not dagger else -1j
    return [(0.5, b, zstr), (0.5 * s, b, zstr | b)]


def _pmul(a: tuple[complex, int, int], b: tuple[complex, int, int]) -> tuple[complex, int, int]:
    """Product of P(x1,z1) P(x2,z2) with P(x,z) = i^{popcount(x&z)} X^x Z^z."""
    c1, x1, z1 = a
    c2, x2, z2 = b
    # X^x1 Z^z1 X^x2 Z^z2 = (-1)^{popcount(z1 & x2)} X^{x1^x2} Z^{z1^z2}
    x, z = x1 ^ x2, z1 ^ z2
    k = bin(x1 & z1).count("1") + bin(x2 & z2).count("1") - bin(x & z).count("1") + 2 * bin(z1 & x2).count("1")
    return (c1 * c2 * (1j ** (k % 4)), x, z)


def jw_pauli_terms(h1: np.ndarray, eri: np.ndarray, ecore: float, norb: int, order, tol: float = 1e-12) -> dict[tuple[int, int], complex]:
    """H = ecore + sum h_pq a+_ps a_qs + 1/2 sum (pq|rs) a+_ps a+_rt a_st a_qs  as {(xmask, zmask): coef}."""
    order = np.asarray(order, dtype=int)
    n = 2 * norb
    site_of = np.empty(n, dtype=int)
    site_of[order] = np.arange(n)
    up = [[_ladder(site_of[m], n, True) for m in range(n)], [_ladder(site_of[m], n, False) for m in range(n)]]
    terms: dict[tuple[int, int], complex] = {(0, 0): complex(ecore)}

    def add(c, ops):
        acc = [(c, 0, 0)]
        for op in ops:
            acc = [_pmul(t, o) for t in acc for o in op]
        for cc, x, z in acc:
            terms[(x, z)] = terms.get((x, z), 0.0) + cc

    for sp in range(2):
        off = sp * norb
        for p in range(norb):
            for q in range(norb):
                if abs(h1[p, q]) > tol:
                    add(h1[p, q], [up[0][p + off], up[1][q + off]])
    for s1 in range(2):
        for s2 in range(2):
            o1, o2 = s1 * norb, s2 * norb
            for p in range(norb):
                for q in range(norb):
                    for r in range(norb):
                        for s in range(norb):
                            v = eri[p, q, r, s]
                            if abs(v) <= tol or (p + o1 == r + o2) or (q + o1 == s + o2):
                                continue
                            add(0.5 * v, [up[0][p + o1], up[0][r + o2], up[1][s + o2], up[1][q + o1]])
    return {k: v for k, v in terms.items() if abs(v) > tol}


def pauli_label(x: int, z: int, n: int) -> str:
    """Qiskit label (qubit n-1 leftmost) for site masks; site k is qiskit qubit n-1-k, i.e. bit (n-1-k)."""
    chars = []
    for q in reversed(range(n)):  # label position 0 is qubit n-1
        b = 1 << q
        xb, zb = bool(x & b), bool(z & b)
        chars.append("Y" if xb and zb else "X" if xb else "Z" if zb else "I")
    return "".join(chars)


def to_sparse_pauli_op(terms: dict[tuple[int, int], complex], n: int):
    """SparsePauliOp acting on the Qiskit statevector that equals our site-ordered vector.

    Our index bit (n-1-k) is site k; Qiskit's index bit q is qubit q. So site k is qubit (n-1-k) and the masks
    can be read directly as Qiskit qubit masks.
    """
    from qiskit.quantum_info import SparsePauliOp

    labels, coefs = [], []
    for (x, z), c in terms.items():
        labels.append(pauli_label(x, z, n))
        coefs.append(c)
    op = SparsePauliOp(labels, np.array(coefs)).simplify(atol=1e-12)
    if np.max(np.abs(op.coeffs.imag)) > 1e-9:
        raise RuntimeError("non-Hermitian JW Hamiltonian; check the mapping")
    return SparsePauliOp(op.paulis, op.coeffs.real)


def pauli_weights(terms: dict[tuple[int, int], complex]) -> np.ndarray:
    """Number of non-identity factors of each non-identity Pauli string."""
    return np.array([bin(x | z).count("1") for (x, z) in terms if (x | z)], dtype=int)
