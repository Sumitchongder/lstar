import numpy as np

from lstar.costs import df_rank, df_slice_cx, pauli_slice_cx, pite_cx


def test_df_rank_of_exact_low_rank_tensor(rng):
    n = 4
    vecs = [rng.normal(size=(n, n)) for _ in range(3)]
    vecs = [0.5 * (v + v.T) for v in vecs]
    eri = sum(np.einsum("ij,kl->ijkl", v, v) for v in vecs)
    assert df_rank(eri, tol=1e-10) == 3


def test_slice_counts_and_pite_cost():
    assert df_slice_cx(2, 0) == 2 * (2 * 1 * 2 + 4 * 6 + 2 * 4)
    assert pauli_slice_cx(np.array([1, 2])) == 12
    assert pite_cx([0.3, 0.5, 1.2], 2, 10, 0.5) == (1 + 1) * 10
    assert pite_cx([0.3], 0, 10, 0.5) == 0
