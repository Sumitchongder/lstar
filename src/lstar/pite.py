"""Probabilistic imaginary-time evolution (PITE) from a prepared state, following Watanabe et al.
(arXiv:2605.30141, Sec. II.C) with the first-order PITE operator of Kosugi et al.

Step k applies (post-selected on the ancilla) the non-unitary operator

    f_k(H) = m0 [ cos(s dtau_k (H - E_shift)) - (1/s) sin(s dtau_k (H - E_shift)) ],

with m0 = 0.999, s = 22.34, E_shift = E_0 (the reference energy; for molecules the exact FCI energy, as in the
paper's use of the DMRG energy). Its success probability is p_k = ||f_k psi_{k-1}||^2 and the cumulative success
probability is P_cum = prod_k p_k.

Schedule: s dtau_max = 0.62 pi / Delta_eff with Delta_eff the gap to the next eigenvalue of the target
sector; dtau_k rises linearly from dtau_min = ``dtau_min_frac`` * dtau_max (the paper does not state dtau_min;
our choice is recorded in every output) to dtau_max over K_safe steps, then stays at dtau_max, where

    K_safe = ceil( 3/(2 ln 2) * ln[(1 - w0) / (eps_t w0)] ),  eps_t = eps (4 - eps) / (2 - eps)^2,

with eps = eps_alg = 5e-7 (half of the paper's 1e-6 budget; the other half is reserved for Trotter error).

Two back-ends evaluate f_k exactly (no Trotter error): ``Dense`` (full eigendecomposition of the sector
Hamiltonian, for sector dimensions up to a few thousand) and ``Chebyshev`` (matrix-free, PySCF matvec).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.special import jv

M0 = 0.999
S_PITE = 22.34
EPS_TOTAL = 1e-6
DE_CHEM = 1.5936e-3  # 1 kcal/mol in hartree


def eps_tilde(eps: float) -> float:
    return eps * (4.0 - eps) / (2.0 - eps) ** 2


def k_safe(w0: float, eps: float = EPS_TOTAL / 2) -> int:
    if w0 <= 0.0:
        raise ValueError("initial ground-state weight is zero")
    if w0 >= 1.0:
        return 0
    val = (3.0 / (2.0 * np.log(2.0))) * np.log((1.0 - w0) / (eps_tilde(eps) * w0))
    return int(max(np.ceil(val), 0))


def schedule(k_ramp: int, n_steps: int, dtau_max: float, dtau_min_frac: float = 0.1) -> np.ndarray:
    k = np.arange(1, n_steps + 1)
    if k_ramp <= 1:
        return np.full(n_steps, dtau_max)
    lin = dtau_min_frac * dtau_max + (dtau_max - dtau_min_frac * dtau_max) * (k - 1) / (k_ramp - 1)
    return np.minimum(lin, dtau_max)


# ---------------------------------------------------------------------------
# back-ends
# ---------------------------------------------------------------------------
class Dense:
    def __init__(self, hmat: np.ndarray):
        self.evals, self.evecs = np.linalg.eigh(hmat)

    @property
    def e0(self) -> float:
        return float(self.evals[0])

    def to_eig(self, v):
        return self.evecs.T @ v

    def from_eig(self, c):
        return self.evecs @ c

    def apply(self, c, x, shift):
        """f(H) in the eigenbasis (c are eigen-coefficients)."""
        y = x * (self.evals - shift)
        return M0 * (np.cos(y) - np.sin(y) / S_PITE) * c

    def energy(self, c):
        p = np.abs(c) ** 2
        return float(np.sum(p * self.evals) / np.sum(p))


class Chebyshev:
    """Matrix-free f(H) v via one Chebyshev expansion of exp(-i x (H - shift)) (real H, real v)."""

    def __init__(self, op, dim: int, e_min: float | None = None, pad: float = 0.01):
        self.op, self.dim = op, dim
        lo = e_min if e_min is not None else float(eigsh(op, k=1, which="SA", tol=1e-8)[0][0])
        hi = float(eigsh(op, k=1, which="LA", tol=1e-6)[0][0])
        width = hi - lo
        self.lo, self.hi = lo - pad * width, hi + pad * width
        self.c, self.r = 0.5 * (self.hi + self.lo), 0.5 * (self.hi - self.lo)

    def to_eig(self, v):
        return v

    def from_eig(self, c):
        return c

    def _expm_i(self, v, t):
        z = t * self.r
        n = int(z + 10 * z ** (1 / 3) + 30)
        k = np.arange(n)
        cf = 2.0 * (-1j) ** k * jv(k, z)
        cf[0] = jv(0, z)
        if abs(cf[-1]) > 1e-14:
            raise RuntimeError("Chebyshev expansion not converged")

        def hs(x):
            return (self.op @ x - self.c * x) / self.r

        t0 = v.astype(float)
        out = cf[0] * t0
        t1 = hs(t0)
        out = out + cf[1] * t1
        for j in range(2, n):
            t2 = 2.0 * hs(t1) - t0
            out = out + cf[j] * t2
            t0, t1 = t1, t2
        return np.exp(-1j * t * self.c) * out

    def n_terms(self, x: float) -> int:
        z = x * self.r
        return int(z + 10 * z ** (1 / 3) + 30)

    def apply(self, v, x, shift):
        w = np.exp(1j * x * shift) * self._expm_i(v, x)
        return M0 * (w.real + w.imag / S_PITE)

    def energy(self, v):
        return float(np.dot(v, self.op @ v) / np.dot(v, v))


# ---------------------------------------------------------------------------
@dataclass
class PITEResult:
    w0: float
    e_init: float
    k_safe: int
    dtau_max: float
    dtau_min_frac: float
    p: list[float] = field(default_factory=list)
    energy: list[float] = field(default_factory=list)  # after each step
    fidelity: list[float] = field(default_factory=list)
    k_chem: int | None = None  # first step with E - E0 <= DE_CHEM (0 if the initial state already is)
    p_cum_chem: float | None = None
    k_fid: int | None = None  # first step with 1 - F <= eps_alg
    p_cum_fid: float | None = None
    x: list[float] = field(default_factory=list)  # s * dtau_k of each step (evolution time of the RTE pair)
    t_chem: float | None = None  # sum of x_k up to k_chem: total real-time evolution needed

    def to_dict(self) -> dict:
        return asdict(self)


def run_pite(backend, v0: np.ndarray, ground: np.ndarray, e0: float, gap: float, *, eps_alg: float = EPS_TOTAL / 2,
             dtau_min_frac: float = 0.1, k_max: int = 200, extra_steps: int = 5) -> PITEResult:
    """PITE from the (normalised) sector state ``v0``; ``ground`` is the exact ground state in the same basis."""
    c = backend.to_eig(v0 / np.linalg.norm(v0))
    g = backend.to_eig(ground / np.linalg.norm(ground))
    w0 = float(abs(np.vdot(g, c)) ** 2)
    ks = k_safe(w0, eps_alg)
    dtau_max = 0.62 * np.pi / (S_PITE * gap)
    res = PITEResult(w0=w0, e_init=backend.energy(c), k_safe=ks, dtau_max=float(dtau_max), dtau_min_frac=dtau_min_frac)
    if res.e_init - e0 <= DE_CHEM:
        res.k_chem, res.p_cum_chem, res.t_chem = 0, 1.0, 0.0
    if 1.0 - w0 <= eps_alg:
        res.k_fid, res.p_cum_fid = 0, 1.0
    n_steps = min(max(ks, 1) + extra_steps, k_max)
    taus = schedule(max(ks, 1), n_steps, dtau_max, dtau_min_frac)
    pc = 1.0
    for k, dt in enumerate(taus, start=1):
        c = backend.apply(c, S_PITE * dt, e0)
        pk = float(np.real(np.vdot(c, c)))
        c = c / np.sqrt(pk)
        pc *= pk
        e = backend.energy(c)
        f = float(abs(np.vdot(g, c)) ** 2)
        res.p.append(pk)
        res.x.append(float(S_PITE * dt))
        res.energy.append(e)
        res.fidelity.append(f)
        if res.k_chem is None and e - e0 <= DE_CHEM:
            res.k_chem, res.p_cum_chem = k, pc
            res.t_chem = float(sum(res.x))
        if res.k_fid is None and 1.0 - f <= eps_alg:
            res.k_fid, res.p_cum_fid = k, pc
        if res.k_chem is not None and res.k_fid is not None and k >= ks:
            break
    return res
