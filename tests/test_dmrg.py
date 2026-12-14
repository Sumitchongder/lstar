import numpy as np
import pytest

pytest.importorskip("pyblock2")

from lstar.dmrg import dmrg_state  # noqa: E402
from lstar.fermion import SectorHamiltonian, ci_to_qubit, interleaved, sector_map  # noqa: E402
from lstar.mps import schmidt_values  # noqa: E402


@pytest.mark.parametrize("perm", [[0, 1, 2, 3], [2, 0, 3, 1]])
def test_dmrg_state_signs_and_bond(h4, perm):
    s = h4
    hs = SectorHamiltonian(s.h1, s.eri, s.ecore, s.norb, s.nelec)
    e, ci = dmrg_state(s, perm, 16)  # M large: exact
    v = np.ravel(ci)
    assert e == pytest.approx(s.e0, abs=1e-8)
    assert abs(v @ np.ravel(s.ci0)) == pytest.approx(1.0, abs=1e-7)
    e2, ci2 = dmrg_state(s, perm, 2)  # M = N/2 for 8 qubits would be 4; M = 2 gives qubit bonds <= 4
    v2 = np.ravel(ci2)
    assert v2 @ (hs @ v2) == pytest.approx(e2, abs=1e-10)
    assert e2 >= s.e0 - 1e-10
    q = ci_to_qubit(ci2, sector_map(s.norb, s.nelec, interleaved(np.asarray(perm))))
    for cut in range(1, 8):
        sv = schmidt_values(q, 8, cut)
        assert np.sum(sv > 1e-9) <= 4


def test_spin_dmrg_reference_matches_spin_model():
    from scipy.sparse.linalg import eigsh

    from lstar.dmrg import spin_dmrg_reference
    from lstar.spin import heisenberg_staggered

    n = 8
    H = heisenberg_staggered(n, 0.5)
    w, v = eigsh(H, k=1, which="SA", tol=1e-12)
    e, vec = spin_dmrg_reference(n, 0.5, 64)
    assert e == pytest.approx(w[0], abs=1e-8)
    assert abs(vec @ v[:, 0]) == pytest.approx(1.0, abs=1e-7)
    assert vec @ (H @ vec) == pytest.approx(e, abs=1e-8)
