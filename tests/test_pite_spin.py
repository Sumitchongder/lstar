import numpy as np
import pytest
from scipy.sparse.linalg import eigsh

from lstar.pite import M0, Chebyshev, Dense, eps_tilde, k_safe, run_pite
from lstar.spin import heisenberg_staggered, neel_state


def test_heisenberg_n4():
    w = np.linalg.eigvalsh(heisenberg_staggered(4, 0.0).toarray())
    assert w[0] == pytest.approx(-0.75 - np.sqrt(3) / 2)


def test_k_safe_formula():
    e = 5e-7
    assert eps_tilde(e) == pytest.approx(e * (4 - e) / (2 - e) ** 2)
    assert k_safe(0.5, e) == int(np.ceil(3 / (2 * np.log(2)) * np.log(1 / eps_tilde(e))))
    assert k_safe(1.0) == 0


def test_dense_and_chebyshev_agree():
    H = heisenberg_staggered(8, 0.5)
    w, v = eigsh(H, k=2, which="SA")
    g = v[:, np.argmin(w)]
    e0, gap = w.min(), abs(w[1] - w[0])
    a = run_pite(Dense(H.toarray()), neel_state(8), g, e0, gap)
    b = run_pite(Chebyshev(H, 256, e_min=e0), neel_state(8), g, e0, gap)
    assert np.allclose(a.p, b.p, atol=1e-9)
    assert np.allclose(a.energy, b.energy, atol=1e-9)
    assert a.k_chem == b.k_chem


def test_pite_from_ground_state():
    H = heisenberg_staggered(6, 0.0)
    w, v = np.linalg.eigh(H.toarray())
    r = run_pite(Dense(H.toarray()), v[:, 0], v[:, 0], w[0], w[1] - w[0])
    assert r.k_chem == 0 and r.k_fid == 0
    assert all(p == pytest.approx(M0**2) for p in r.p)
