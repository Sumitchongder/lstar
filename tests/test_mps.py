import numpy as np
import pytest

from lstar.mps import apply_layer, mpd_layer, mps_to_vector, schmidt_values, tt_svd, zero_state


@pytest.mark.parametrize("n", [3, 4, 6, 9])
@pytest.mark.parametrize("cplx", [False, True])
def test_layer_prepares_bond2_truncation(n, cplx, rng):
    psi = rng.normal(size=2**n) + (1j * rng.normal(size=2**n) if cplx else 0)
    psi /= np.linalg.norm(psi)
    layer, fid = mpd_layer(psi, n)
    trunc = mps_to_vector(tt_svd(psi, n, chi=2))
    prep = apply_layer(zero_state(n, psi.dtype), layer)
    assert np.allclose(prep, trunc, atol=1e-10)
    assert fid == pytest.approx(abs(np.vdot(trunc, psi)) ** 2)
    back = apply_layer(trunc, layer, dagger=True)
    assert abs(back[0]) == pytest.approx(1.0, abs=1e-10)


def test_dagger_is_inverse(rng):
    n = 6
    psi = rng.normal(size=2**n)
    layer, _ = mpd_layer(psi / np.linalg.norm(psi), n)
    v = rng.normal(size=2**n)
    assert np.allclose(apply_layer(apply_layer(v, layer, dagger=True), layer), v)


def test_tt_svd_exact_and_schmidt(rng):
    n = 8
    psi = rng.normal(size=2**n)
    psi /= np.linalg.norm(psi)
    assert np.allclose(mps_to_vector(tt_svd(psi, n)), psi)
    s = schmidt_values(psi, n)
    assert np.sum(s**2) == pytest.approx(1.0)
    assert len(s) == 2 ** (n // 2)
