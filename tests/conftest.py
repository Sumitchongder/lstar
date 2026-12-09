import numpy as np
import pytest

from lstar.molecules import MolConfig, build


@pytest.fixture(scope="session")
def h4():
    s, _ = build(MolConfig("hchain", 4, 1.5))
    return s


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
