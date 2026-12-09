import numpy as np
import pytest

from lstar.hardware import sector_from_counts
from lstar.orderings import fiedler, genetic, idist, orbital_entropies


def test_entropies(h4):
    s, mi = orbital_entropies(h4.ci0, h4.norb, h4.nelec)
    assert np.all(s >= 0) and np.all(s <= np.log(4) + 1e-12)
    assert np.allclose(mi, mi.T) and np.all(mi >= 0) and np.allclose(np.diag(mi), 0)
    f = fiedler(mi)
    assert sorted(f) == list(range(h4.norb))
    ga = genetic(mi, seed=0, pop=40, generations=40, seeds=[np.arange(h4.norb), f])
    assert idist(mi, ga) <= min(idist(mi, f), idist(mi, np.arange(h4.norb))) + 1e-12


def test_sector_counts():
    order = np.array([0, 2, 1, 3])  # alpha0 beta0 alpha1 beta1 for norb = 2
    counts = {"1100": 50, "1010": 30, "1000": 20}
    r = sector_from_counts(counts, 4, order, 2, (1, 1))
    assert r["w_sector"] == pytest.approx(0.5)
    assert r["w_number"] == pytest.approx(0.8)
