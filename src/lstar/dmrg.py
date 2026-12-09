"""Optional DMRG cross-check with block2 (Zhai et al., J. Chem. Phys. 159, 234801 (2023)).

The encodings use the TT-SVD truncation of the FCI ground state (qubit MPS, bond dimension chi on every
spin-orbital bond) as the reference MPS. This module runs a conventional spin-adapted-free (SZ) block2 DMRG on
spatial-orbital sites in the same orbital order, so that the quality of the reference can be compared with a
DMRG calculation of similar bond dimension. A spatial-orbital MPS of bond dimension M has qubit bond dimension
at most M across orbital boundaries and at most 2M inside an orbital, so the comparison is indicative only.
"""

from __future__ import annotations

import tempfile

import numpy as np

from .encode import reference_mps
from .fermion import SectorHamiltonian, ci_to_qubit, qubit_to_ci, sector_map
from .molecules import MolSystem
from .orderings import mode_order


def dmrg_energy(s: MolSystem, spatial_order, bond_dim: int, n_sweeps: int = 20, threads: int = 1) -> float:
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    perm = np.asarray(spatial_order)
    h1 = s.h1[np.ix_(perm, perm)]
    eri = s.eri[np.ix_(perm, perm, perm, perm)]
    with tempfile.TemporaryDirectory() as tmp:
        d = DMRGDriver(scratch=tmp, symm_type=SymmetryTypes.SZ, n_threads=threads, stack_mem=1 << 30)
        d.initialize_system(n_sites=s.norb, n_elec=sum(s.nelec), spin=0, orb_sym=[0] * s.norb)
        mpo = d.get_qc_mpo(h1e=h1, g2e=eri, ecore=s.ecore, iprint=0)
        ket = d.get_random_mps(tag="KET", bond_dim=bond_dim, nroots=1)
        noises = [1e-4] * (n_sweeps // 2) + [0.0] * (n_sweeps - n_sweeps // 2)
        e = d.dmrg(mpo, ket, n_sweeps=n_sweeps, bond_dims=[bond_dim] * n_sweeps, noises=noises, thrds=[1e-10] * n_sweeps, iprint=0)
        d.finalize()
    return float(e)


def ttsvd_energy(s: MolSystem, ordering: str, spatial_order, chi: int) -> tuple[float, float]:
    """(energy of the sector-projected TT-SVD reference, its weight in the target sector)."""
    order = mode_order(ordering, np.asarray(spatial_order))
    smap = sector_map(s.norb, s.nelec, order)
    g = ci_to_qubit(s.ci0, smap)
    ref = reference_mps(g, s.nqubits, chi)
    ci = np.ravel(qubit_to_ci(ref, smap))
    w = float(ci @ ci)
    hs = SectorHamiltonian(s.h1, s.eri, s.ecore, s.norb, s.nelec)
    return float(ci @ (hs @ ci) / w), w
