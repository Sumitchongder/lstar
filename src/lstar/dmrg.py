"""DMRG with block2 (Zhai et al., J. Chem. Phys. 159, 234801 (2023)): cross-check and DMRG references.

The primary encodings use the TT-SVD truncation of the FCI ground state (qubit MPS, bond dimension chi on every
spin-orbital bond). This module provides

* ``dmrg_energy``: SZ DMRG energy on spatial-orbital sites in a given orbital order (cross-check), and
* ``dmrg_state``: the DMRG ground state itself as a CI array, used as an alternative, energy-optimised reference
  (``reference: dmrg`` in a config). With bond dimension M = N/2 (N qubits) the state has qubit bond dimension at
  most M across orbital boundaries and at most 2M = N inside an orbital, so it fits exactly in a qubit MPS with
  chi = N: it is the variationally best state of that MPS class (up to DMRG convergence), not a truncation.

Determinants are read with ``get_csf_coefficients(fci_conv=True)`` (PySCF sign convention); the energy of the
mapped CI vector is checked against the DMRG energy (``tests/test_dmrg.py``).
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


def _ket_to_ci(d, ket, s, perm: np.ndarray) -> np.ndarray:
    """block2 MPS -> normalised CI array in the original orbital basis (PySCF signs)."""
    from pyscf.fci import cistring

    dets, vals = d.get_csf_coefficients(ket, cutoff=0.0, fci_conv=True, iprint=0)
    dets = np.asarray(dets)
    vals = np.asarray(vals, dtype=float)
    # site k of the DMRG holds orbital perm[k]; local states 0 empty, 1 alpha, 2 beta, 3 double
    a_occ = np.isin(dets, (1, 3))
    b_occ = np.isin(dets, (2, 3))
    keep = (a_occ.sum(1) == s.nelec[0]) & (b_occ.sum(1) == s.nelec[1]) & (vals != 0)
    weights = (1 << perm).astype(np.int64)  # bit of the ORIGINAL orbital label
    astr = a_occ[keep].astype(np.int64) @ weights
    bstr = b_occ[keep].astype(np.int64) @ weights
    na = cistring.num_strings(s.norb, s.nelec[0])
    nb = cistring.num_strings(s.norb, s.nelec[1])
    ci = np.zeros((na, nb))
    ia = cistring.strs2addr(s.norb, s.nelec[0], astr)
    ib = cistring.strs2addr(s.norb, s.nelec[1], bstr)
    # reordering the orbitals changes the creation order inside each spin string: fix the sign per string
    sign = _string_sign(a_occ[keep], perm) * _string_sign(b_occ[keep], perm)
    ci[ia, ib] = sign * vals[keep]
    return ci / np.linalg.norm(ci)


def dmrg_state(s: MolSystem, spatial_order, bond_dim: int, n_sweeps: int = 20, threads: int = 1, seed: int = 0,
               warm_bond_dim: int = 256, min_warm_fidelity: float | None = 0.99, max_tries: int = 6) -> tuple[float, np.ndarray]:
    """(energy of the returned state, normalised CI array in the original orbital basis) at spatial bond ``bond_dim``.

    DMRG is first converged at ``warm_bond_dim`` (essentially exact for <= 10 orbitals). From a random initial MPS
    this occasionally converges to an excited state of another symmetry (observed for 13 of 158 tasks, e.g. LiH
    with an energy 2 Ha too high); the warm state is therefore checked against the exact ground state ``s.ci0``
    (fidelity >= ``min_warm_fidelity``) and the warm-up is repeated with a new random initial MPS if needed. The
    converged warm state is then the initial guess for the sweeps at ``bond_dim`` (the first sweep truncates it,
    later sweeps optimise variationally). The returned energy is that of the final, truncated state.
    """
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes

    from .fermion import SectorHamiltonian

    perm = np.asarray(spatial_order)
    h1 = s.h1[np.ix_(perm, perm)]
    eri = s.eri[np.ix_(perm, perm, perm, perm)]
    with tempfile.TemporaryDirectory() as tmp:
        d = DMRGDriver(scratch=tmp, symm_type=SymmetryTypes.SZ, n_threads=threads, stack_mem=1 << 30)
        d.initialize_system(n_sites=s.norb, n_elec=sum(s.nelec), spin=s.nelec[0] - s.nelec[1], orb_sym=[0] * s.norb)
        mpo = d.get_qc_mpo(h1e=h1, g2e=eri, ecore=s.ecore, iprint=0)
        wd = [min(warm_bond_dim, 64)] * 4 + [warm_bond_dim] * 12
        ket = None
        for attempt in range(max_tries):
            d.bw.b.Random.rand_seed(seed + 1 + 7919 * attempt)
            ket = d.get_random_mps(tag=f"KET{attempt}", bond_dim=min(warm_bond_dim, 64), nroots=1)
            d.dmrg(mpo, ket, n_sweeps=len(wd), bond_dims=wd, noises=[1e-5] * 6 + [0.0] * 10, thrds=[1e-12] * len(wd), iprint=0)
            if min_warm_fidelity is None:
                break
            warm = _ket_to_ci(d, ket, s, perm)
            if abs(np.vdot(warm, s.ci0 / np.linalg.norm(s.ci0))) ** 2 >= min_warm_fidelity:
                break
        else:
            raise RuntimeError(f"DMRG warm-up did not reach the ground state in {max_tries} attempts")
        d.dmrg(mpo, ket, n_sweeps=n_sweeps, bond_dims=[bond_dim] * n_sweeps, noises=[0.0] * n_sweeps, thrds=[1e-12] * n_sweeps, iprint=0)
        d.adjust_mps(ket, dot=1)
        ci = _ket_to_ci(d, ket, s, perm)
        d.finalize()
    if np.vdot(ci, s.ci0) < 0:
        ci = -ci
    hs = SectorHamiltonian(s.h1, s.eri, s.ecore, s.norb, s.nelec)
    v = np.ravel(ci)
    return float(v @ (hs @ v)), ci


def _string_sign(occ_sites: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Parity of sorting the occupied original orbital labels from site order into ascending order."""
    labels = np.where(occ_sites, perm[None, :], -1)
    n = perm.size
    inv = np.zeros(len(occ_sites), dtype=np.int64)
    for i in range(n):
        for j in range(i + 1, n):
            inv += ((labels[:, i] >= 0) & (labels[:, j] >= 0) & (labels[:, i] > labels[:, j])).astype(np.int64)
    return 1 - 2 * (inv % 2)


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


def spin_dmrg_reference(n: int, hz: float, bond_dim: int, threads: int = 1) -> tuple[float, np.ndarray]:
    """Variational (block2 DMRG) bond-``bond_dim`` ground state of the staggered Heisenberg chain as a qubit vector.

    The chain is mapped to n/2 spinless fermions (``spin.heisenberg_as_fermions``); with no beta electrons the
    spatial-orbital bond dimension equals the qubit bond dimension, as in the paper's DMRG at chi = N.
    """
    import types

    from pyscf.fci import cistring

    from .spin import heisenberg_as_fermions

    h1, eri, ecore = heisenberg_as_fermions(n, hz)
    na = cistring.num_strings(n, n // 2)
    dummy = types.SimpleNamespace(h1=h1, eri=eri, ecore=ecore, norb=n, nelec=(n // 2, 0), ci0=np.ones((na, 1)))
    e, ci = dmrg_state(dummy, np.arange(n), bond_dim, threads=threads, min_warm_fidelity=None)
    strs = np.asarray(cistring.make_strings(range(n), n // 2), dtype=np.int64)
    bits = (strs[:, None] >> np.arange(n)[None, :]) & 1
    idx = bits @ (1 << (n - 1 - np.arange(n))).astype(np.int64)
    vec = np.zeros(2**n)
    vec[idx] = ci[:, 0]
    return e, vec / np.linalg.norm(vec)
