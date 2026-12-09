import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from lstar.circuits import encoder_circuit, hf_circuit
from lstar.encode import encode, encoder_state, reference_mps
from lstar.fermion import ci_to_qubit, interleaved, jw_pauli_terms, sector_map, to_sparse_pauli_op


def test_encoder_circuit_matches_numpy(h4):
    s = h4
    n = s.nqubits
    order = interleaved(np.arange(s.norb))
    g = ci_to_qubit(s.ci0, sector_map(s.norb, s.nelec, order))
    tr = encode(reference_mps(g, n, n), g, n, 4, n)
    for l in (1, 2, 4):
        assert np.allclose(Statevector(encoder_circuit(tr.layers, l)).data, encoder_state(tr.layers, n, l), atol=1e-10)
        assert abs(np.vdot(g, encoder_state(tr.layers, n, l))) ** 2 == pytest.approx(tr.fid_exact[l], abs=1e-10)


def test_hf_circuit_energy(h4):
    s = h4
    n = s.nqubits
    order = interleaved(np.arange(s.norb))
    sites = [k for k in range(n) if order[k] % s.norb < s.nelec[0]]
    op = to_sparse_pauli_op(jw_pauli_terms(s.h1, s.eri, s.ecore, s.norb, order), n)
    sv = Statevector(hf_circuit(n, sites))
    assert np.real(sv.expectation_value(op)) == pytest.approx(s.e_hf, abs=1e-8)
