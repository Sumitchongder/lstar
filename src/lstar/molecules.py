"""Molecular systems: integrals (PySCF), FCI ground and first excited state of the target sector.

Systems: equally spaced linear hydrogen chains H_n, LiH, and N2 in an active space, all in STO-3G with RHF
canonical orbitals (or CASCI active-space integrals). For stretched geometries RHF is followed from the
previous geometry when ``guess`` is given and stability-checked; the orbitals are part of the stored system so
every downstream result is reproducible from the saved integrals.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, gto, lo, mcscf, scf
from pyscf.fci import addons


@dataclass
class MolConfig:
    kind: str  # "hchain" | "lih" | "n2" | "h2o"
    n_atoms: int = 4  # hchain only
    bond: float = 1.0  # Angstrom
    basis: str = "sto-3g"
    ncas: int | None = None
    nelecas: int | None = None
    orbitals: str = "canonical"  # canonical (RHF) | lowdin (symmetrically orthogonalised AOs; no active space)
    name: str = ""

    @property
    def key(self) -> str:
        if self.name:
            return self.name
        cas = f"_cas{self.nelecas}e{self.ncas}o" if self.ncas else ""
        tag = f"h{self.n_atoms}" if self.kind == "hchain" else self.kind
        orb = "" if self.orbitals == "canonical" else f"_{self.orbitals}"
        bas = "" if self.basis.lower() == "sto-3g" else "_" + self.basis.lower().replace("*", "s").replace("-", "")
        return f"{tag}_R{self.bond:.3f}{cas}{orb}{bas}"

    @property
    def norb(self) -> int:
        """Number of spatial orbitals (active space if given), without running SCF."""
        if self.ncas:
            return self.ncas
        return gto.M(atom=geometry(self), basis=self.basis, unit="Angstrom", verbose=0).nao


@dataclass
class MolSystem:
    config: MolConfig
    norb: int
    nelec: tuple[int, int]
    h1: np.ndarray
    eri: np.ndarray  # (norb,)*4 chemist notation
    ecore: float
    e_hf: float
    e0: float
    e1: float  # lowest excited state of the same (n_alpha, n_beta) sector
    ci0: np.ndarray
    meta: dict = field(default_factory=dict)
    hf_ci: np.ndarray | None = None  # RHF determinant in this orbital basis (None: the first determinant)

    @property
    def nqubits(self) -> int:
        return 2 * self.norb

    @property
    def gap(self) -> float:
        return self.e1 - self.e0

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.hf_ci is None else {"hf_ci": self.hf_ci}
        np.savez_compressed(path, h1=self.h1, eri=self.eri, ci0=self.ci0, **extra)
        meta = {"config": asdict(self.config), "norb": self.norb, "nelec": list(self.nelec), "ecore": self.ecore,
                "e_hf": self.e_hf, "e0": self.e0, "e1": self.e1, "meta": self.meta}
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: Path) -> "MolSystem":
        path = Path(path)
        d = np.load(path if path.suffix == ".npz" else path.with_suffix(".npz"))
        m = json.loads(path.with_suffix(".json").read_text())
        return cls(config=MolConfig(**m["config"]), norb=m["norb"], nelec=tuple(m["nelec"]), h1=d["h1"], eri=d["eri"],
                   ecore=m["ecore"], e_hf=m["e_hf"], e0=m["e0"], e1=m["e1"], ci0=d["ci0"], meta=m["meta"],
                   hf_ci=d["hf_ci"] if "hf_ci" in d.files else None)

    def hf_vector(self) -> np.ndarray:
        """RHF determinant as a CI array of this orbital basis."""
        if self.hf_ci is not None:
            return self.hf_ci
        v = np.zeros_like(self.ci0)
        v[0, 0] = 1.0
        return v


def geometry(cfg: MolConfig) -> list[tuple[str, tuple[float, float, float]]]:
    if cfg.kind == "hchain":
        return [("H", (0.0, 0.0, i * cfg.bond)) for i in range(cfg.n_atoms)]
    if cfg.kind == "lih":
        return [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, cfg.bond))]
    if cfg.kind == "n2":
        return [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, cfg.bond))]
    if cfg.kind == "h2o":  # symmetric O-H stretch at a fixed H-O-H angle of 104.5 degrees
        half = np.deg2rad(104.5) / 2
        return [("O", (0.0, 0.0, 0.0)), ("H", (cfg.bond * np.sin(half), 0.0, cfg.bond * np.cos(half))),
                ("H", (-cfg.bond * np.sin(half), 0.0, cfg.bond * np.cos(half)))]
    raise ValueError(f"unknown molecule kind {cfg.kind!r}")


def _rhf(mol: gto.Mole, guess_dm: np.ndarray | None = None) -> scf.hf.RHF:
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    mf.max_cycle = 200
    mf.verbose = 0
    mf.kernel(dm0=guess_dm)
    for _ in range(5):  # follow internal instabilities to a stable RHF solution
        mo, _, stable, _ = mf.stability(return_status=True)
        if stable:
            break
        dm = mf.make_rdm1(mo, mf.mo_occ)
        mf.kernel(dm0=dm)
    if not mf.converged:
        mf = mf.newton()
        mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"RHF did not converge for {mol.atom}")
    return mf


def _fci_lowest(h1, eri, norb, nelec, ecore, nroots=2):
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-12
    solver.max_cycle = 500
    solver.max_space = 30
    solver.nroots = nroots
    e, c = solver.kernel(h1, eri, norb, nelec, ecore=ecore)
    e = np.atleast_1d(e)
    c = c if isinstance(c, list) else [c]
    return np.asarray(e), [np.asarray(x) for x in c]


def build(cfg: MolConfig, guess_dm: np.ndarray | None = None) -> tuple[MolSystem, np.ndarray]:
    mol = gto.M(atom=geometry(cfg), basis=cfg.basis, unit="Angstrom", spin=0, charge=0, verbose=0)
    mf = _rhf(mol, guess_dm)
    hf_ci = None
    if cfg.orbitals == "lowdin":
        if cfg.ncas:
            raise ValueError("lowdin orbitals are only supported without an active space")
        c = lo.orth_ao(mol, "lowdin")
        h1 = c.T @ mf.get_hcore() @ c
        eri = ao2mo.restore(1, ao2mo.kernel(mol, c), c.shape[1])
        ecore = mol.energy_nuc()
        norb = c.shape[1]
        nelec = (mol.nelectron // 2, mol.nelectron // 2)
        u = mf.mo_coeff.T @ mol.intor("int1e_ovlp") @ c  # <MO|OAO>
        ref = np.zeros((fci.cistring.num_strings(norb, nelec[0]), fci.cistring.num_strings(norb, nelec[1])))
        ref[0, 0] = 1.0
        hf_ci = addons.transform_ci(ref, nelec, u)
    elif cfg.ncas:
        cas = mcscf.CASCI(mf, cfg.ncas, cfg.nelecas)
        h1, ecore = cas.get_h1eff()
        eri = ao2mo.restore(1, cas.get_h2eff(), cfg.ncas)
        norb = cfg.ncas
        nelec = (cfg.nelecas // 2, cfg.nelecas // 2)
    else:
        c = mf.mo_coeff
        h1 = c.T @ mf.get_hcore() @ c
        eri = ao2mo.restore(1, ao2mo.kernel(mol, c), c.shape[1])
        ecore = mol.energy_nuc()
        norb = c.shape[1]
        nelec = (mol.nelectron // 2, mol.nelectron // 2)
    # nroots large enough that the second root is a singlet or triplet of the same sector (both are physical
    # states of the sector the circuits act in; the gap relevant to PITE is to the next eigenvalue of the sector)
    e, cs = _fci_lowest(h1, eri, norb, nelec, ecore, nroots=2)
    ci0 = cs[0]
    hf_vec = hf_ci if hf_ci is not None else np.eye(1, ci0.size).reshape(ci0.shape)
    ov = float(np.vdot(hf_vec, ci0))
    # fix the global sign so that <HF|psi_0> >= 0
    if ov < 0:
        ci0, ov = -ci0, -ov
    sysm = MolSystem(config=cfg, norb=norb, nelec=nelec, h1=np.asarray(h1), eri=np.asarray(eri), ecore=float(ecore),
                     e_hf=float(mf.e_tot), e0=float(e[0]), e1=float(e[1]), ci0=ci0, hf_ci=hf_ci,
                     meta={"hf_weight": ov**2})
    return sysm, mf.make_rdm1()


def build_series(cfgs: list[MolConfig]) -> list[MolSystem]:
    """Build a dissociation series in the given order, using each RHF density as the next guess."""
    out, dm = [], None
    for cfg in cfgs:
        s, dm = build(cfg, guess_dm=dm)
        out.append(s)
    return out
