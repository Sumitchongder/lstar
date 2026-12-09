import numpy as np
import pytest

from lstar.fermion import (
    SectorHamiltonian,
    blocked,
    ci_to_qubit,
    interleaved,
    jw_pauli_terms,
    qubit_to_ci,
    sector_map,
    sector_weights,
    to_sparse_pauli_op,
)


@pytest.mark.parametrize("which", ["interleaved", "blocked", "random"])
def test_matrix_elements_match_pyscf(h4, which, rng):
    s = h4
    n = s.nqubits
    order = {"interleaved": interleaved(np.arange(s.norb)), "blocked": blocked(np.arange(s.norb)), "random": rng.permutation(n)}[which]
    mat = to_sparse_pauli_op(jw_pauli_terms(s.h1, s.eri, s.ecore, s.norb, order), n).to_matrix(sparse=True)
    smap = sector_map(s.norb, s.nelec, order)
    hs = SectorHamiltonian(s.h1, s.eri, s.ecore, s.norb, s.nelec)
    c = rng.normal(size=smap.shape)
    lhs = ci_to_qubit((hs @ np.ravel(c)).reshape(smap.shape), smap)
    rhs = mat @ ci_to_qubit(c, smap)
    assert np.allclose(lhs, rhs, atol=1e-10)
    g = ci_to_qubit(s.ci0, smap)
    assert np.real(np.vdot(g, mat @ g)) == pytest.approx(s.e0, abs=1e-9)


def test_roundtrip_and_sectors(h4):
    s = h4
    order = interleaved(np.arange(s.norb))
    smap = sector_map(s.norb, s.nelec, order)
    v = ci_to_qubit(s.ci0, smap)
    assert np.allclose(qubit_to_ci(v, smap), s.ci0)
    w = sector_weights(v, s.norb, order)
    assert w[tuple(s.nelec)] == pytest.approx(1.0)


def test_lowdin_system_energies():
    from lstar.fermion import SectorHamiltonian
    from lstar.molecules import MolConfig, build

    s, _ = build(MolConfig("hchain", 4, 1.5, orbitals="lowdin"))
    hs = SectorHamiltonian(s.h1, s.eri, s.ecore, s.norb, s.nelec)
    hf = np.ravel(s.hf_vector())
    assert hf @ (hs @ hf) == pytest.approx(s.e_hf, abs=1e-8)
    assert s.e0 == pytest.approx(-1.9961503255188, abs=1e-7)
    assert 0 < s.meta["hf_weight"] < 1
