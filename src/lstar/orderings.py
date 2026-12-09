"""Orbital entropies, mutual information and orbital orderings.

Single- and two-orbital reduced density matrices of spatial orbitals are computed exactly from the FCI vector:
the orbitals are moved to the front of the Jordan-Wigner order (with fermionic signs), where the fermionic and
qubit reduced density matrices coincide for parity-conserving states. Then

    s_i = -Tr rho_i ln rho_i,   I_ij = s_i + s_j - s_ij   (natural logarithm; I_ii = 0)

(Legeza & Solyom, PRB 68, 195116 (2003); Rissler, Noack & White, Chem. Phys. 323, 519 (2006); Barcza et al.,
PRA 83, 012508 (2011), Eq. 8). Some later works include a factor 1/2; orderings do not depend on it.

Orderings of spatial orbitals (spin orbitals interleaved alpha, beta within each spatial orbital):

* ``canonical``: RHF canonical (energy) order,
* ``fiedler``: order of the Fiedler vector of the graph Laplacian L = D - I (motivated by Barcza et al., used in
  practice e.g. by Olivares-Amaya et al., JCP 142, 034102 (2015)),
* ``ga``: genetic algorithm minimising I_dist = sum_ij I_ij |i - j|^2 (Barcza et al., Eq. 9 with eta = 2). The
  GA of Moritz, Hess & Reiher, JCP 122, 024107 (2005) optimised DMRG energies instead; ours optimises I_dist
  and is seeded with the Fiedler and canonical orders, so it never returns a worse cost than either.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .fermion import ci_to_qubit, interleaved, sector_map  # noqa: F401  (ci_to_qubit kept for callers)


def _vn(w: np.ndarray) -> float:
    w = np.clip(np.real(w), 0.0, None)
    w = w[w > 1e-15]
    return float(-np.sum(w * np.log(w)))


def _front_rdm(ci: np.ndarray, norb: int, nelec: tuple[int, int], orbs: list[int]) -> np.ndarray:
    """Reduced density matrix of the spatial orbitals ``orbs`` (moved to the front, interleaved)."""
    rest = [p for p in range(norb) if p not in orbs]
    order = interleaved(list(orbs) + rest)
    smap = sector_map(norb, nelec, order)
    n = 2 * norb
    k = 2 * len(orbs)
    amp = smap.sign * np.ravel(ci)
    local = smap.index >> (n - k)
    other = smap.index & ((1 << (n - k)) - 1)
    _, other_c = np.unique(other, return_inverse=True)
    A = sp.csr_matrix((amp, (local, other_c)), shape=(2**k, int(other_c.max()) + 1))
    return (A @ A.T).toarray()


def orbital_entropies(ci: np.ndarray, norb: int, nelec: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Single-orbital entropies s (norb,) and mutual information I (norb, norb)."""
    s = np.array([_vn(np.linalg.eigvalsh(_front_rdm(ci, norb, nelec, [p]))) for p in range(norb)])
    mi = np.zeros((norb, norb))
    for p in range(norb):
        for q in range(p + 1, norb):
            sij = _vn(np.linalg.eigvalsh(_front_rdm(ci, norb, nelec, [p, q])))
            mi[p, q] = mi[q, p] = max(s[p] + s[q] - sij, 0.0)
    return s, mi


def idist(mi: np.ndarray, perm, eta: float = 2.0) -> float:
    """sum_{i<j} I_{perm[i] perm[j]} |i - j|^eta for the spatial-orbital sequence ``perm``."""
    perm = np.asarray(perm)
    pos = np.empty(len(perm), dtype=int)
    pos[perm] = np.arange(len(perm))
    d = np.abs(pos[:, None] - pos[None, :]).astype(float) ** eta
    return float(0.5 * np.sum(mi * d))


def fiedler(mi: np.ndarray) -> np.ndarray:
    lap = np.diag(mi.sum(axis=1)) - mi
    w, v = np.linalg.eigh(lap)
    vec = v[:, 1]
    # deterministic orientation: the first orbital comes first if possible
    if vec[0] > vec[-1]:
        vec = -vec
    return np.argsort(vec, kind="stable")


def _ox(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Order crossover (OX1)."""
    n = len(p1)
    a, b = sorted(rng.choice(n, size=2, replace=False))
    child = -np.ones(n, dtype=int)
    child[a : b + 1] = p1[a : b + 1]
    fill = [g for g in p2 if g not in set(child[a : b + 1])]
    child[child < 0] = fill
    return child


def genetic(mi: np.ndarray, seed: int = 0, pop: int = 200, generations: int = 400, eta: float = 2.0,
            seeds: list[np.ndarray] | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = mi.shape[0]
    if n <= 2:
        return np.arange(n)
    popl = [np.asarray(s) for s in (seeds or [])] + [rng.permutation(n) for _ in range(pop - len(seeds or []))]
    cost = np.array([idist(mi, p, eta) for p in popl])
    for _ in range(generations):
        order = np.argsort(cost)
        elite = [popl[i] for i in order[: pop // 5]]
        children = []
        while len(children) < pop - len(elite):
            i, j = rng.integers(0, len(elite), size=2)
            c = _ox(elite[i], elite[j], rng)
            if rng.random() < 0.3:  # swap mutation
                a, b = rng.choice(n, size=2, replace=False)
                c[[a, b]] = c[[b, a]]
            if rng.random() < 0.2:  # reversal mutation
                a, b = sorted(rng.choice(n, size=2, replace=False))
                c[a : b + 1] = c[a : b + 1][::-1]
            children.append(c)
        popl = elite + children
        cost = np.array([idist(mi, p, eta) for p in popl])
    best = popl[int(np.argmin(cost))]
    # reflection symmetry: report the orientation with the smaller first element
    return best if best[0] <= best[-1] else best[::-1]


def spatial_orders(mi: np.ndarray, seed: int = 0) -> dict[str, np.ndarray]:
    norb = mi.shape[0]
    can = np.arange(norb)
    fd = fiedler(mi)
    ga = genetic(mi, seed=seed, seeds=[can, fd, fd[::-1]])
    return {"canonical": can, "fiedler": fd, "ga": ga}


def mode_order(name: str, spatial: np.ndarray) -> np.ndarray:
    """Spin-orbital order for a named layout: ``<ordering>`` (interleaved) or ``<ordering>-blocked``."""
    from .fermion import blocked

    return blocked(spatial) if name.endswith("-blocked") else interleaved(spatial)
