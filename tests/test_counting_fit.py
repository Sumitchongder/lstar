import numpy as np
import pytest

from lstar.counting import count_rank, parse
from lstar.fit import _logistic, fit_logistic, fit_logistic3


def test_conventions():
    s = np.sqrt(np.array([0.9, 0.1 - 2e-9, 1e-9, 1e-9]))
    assert count_rank(s, ("weight", 1e-8)) == 2
    assert count_rank(s, ("weight", 1e-10)) == 4
    assert count_rank(s, ("rel", 1e-3)) == 2
    assert count_rank(s, ("rel", 1e-6)) == 4
    assert parse("weight:1e-08") == ("weight", 1e-8)


def test_logistic_recovers_parameters():
    l = np.arange(60)
    y = _logistic(l, 0.05, 0.3)
    f = fit_logistic(y)
    assert f.r0 == pytest.approx(0.05, rel=1e-4)
    assert f.gamma == pytest.approx(0.3, rel=1e-4)
    assert f.l_star == pytest.approx(np.log(19) / 0.3, rel=1e-4)
    f3 = fit_logistic3(0.8 * y / y.max() * y.max())
    assert f3.r2 > 0.99


def test_run_files_keep_dotted_keys(tmp_path):
    from lstar.encode import EncodingTrace
    from lstar.pipeline import save_run

    tr = EncodingTrace(n=4, chi_ref=4, chi_max=4, svals=[np.ones(4) / 2])
    for key in ("x_R1.000_a", "x_R1.500_a"):
        save_run(tmp_path / key, tr, {"task": key})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x_R1.000_a.json", "x_R1.000_a.npz", "x_R1.500_a.json", "x_R1.500_a.npz"]
