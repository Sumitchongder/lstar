"""YAML study configurations and task enumeration (deterministic order, so array-job indices are stable)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .molecules import MolConfig
from .pipeline import MolTask, SpinTask


def _chi(spec, n: int):
    if spec in (None, "exact"):
        return None
    if isinstance(spec, str) and spec.endswith("N"):
        f = spec[:-1]
        return int(round((float(f) if f else 1.0) * n))
    return int(spec)


@dataclass
class Study:
    name: str
    out: Path
    raw: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Study":
        raw = yaml.safe_load(Path(path).read_text())
        return cls(name=raw["name"], out=Path(raw.get("out", f"results/{raw['name']}")), raw=raw)

    # ------------------------------------------------------------------ Heisenberg
    def spin_tasks(self) -> list[SpinTask]:
        h = self.raw.get("heisenberg")
        if not h:
            return []
        tasks = []
        for hz in h["hz"]:
            for n in h["n"]:
                for chi in h.get("chi_ref", ["N"]):
                    tasks.append(SpinTask(n=n, hz=float(hz), chi_ref=_chi(chi, n), n_layers=int(h.get("layers_per_site", 8) * n),
                                          pite_layers=h.get("pite_layers", "all")))
        return tasks

    # ------------------------------------------------------------------ molecules
    def series(self) -> list[list[MolConfig]]:
        out = []
        for m in self.raw.get("molecules", []):
            bonds = m["bonds"]
            cfgs = [MolConfig(kind=m["kind"], n_atoms=m.get("n_atoms", 4), bond=float(b), basis=m.get("basis", "sto-3g"),
                              ncas=m.get("ncas"), nelecas=m.get("nelecas"), orbitals=m.get("orbitals", "canonical")) for b in bonds]
            out.append(cfgs)
        return out

    def mol_tasks(self) -> list[MolTask]:
        tasks = []
        for m, cfgs in zip(self.raw.get("molecules", []), self.series()):
            for cfg in cfgs:
                n = 2 * (cfg.ncas or (cfg.n_atoms if cfg.kind == "hchain" else {"lih": 6, "n2": 10}[cfg.kind]))
                for ordering in m.get("orderings", self.raw.get("orderings", ["canonical"])):
                    for chi in m.get("chi_ref", self.raw.get("chi_ref", ["N"])):
                        tasks.append(MolTask(system=cfg.key, ordering=ordering, chi_ref=_chi(chi, n),
                                             n_layers=int(m.get("layers_per_qubit", self.raw.get("layers_per_qubit", 6)) * n),
                                             pite_layers=m.get("pite_layers", self.raw.get("pite_layers", "all")),
                                             pite=bool(m.get("pite", True)), reference=m.get("reference", "ttsvd"),
                                             dmrg_m=(int(round(float(m["dmrg_bond_factor"]) * n)) if m.get("dmrg_bond_factor") else None)))
        return tasks

    def tasks(self) -> list:
        return self.spin_tasks() + self.mol_tasks()

    @property
    def dense_max(self) -> int:
        return int(self.raw.get("dense_max", 6000))

    @property
    def chebyshev(self) -> bool:
        return bool(self.raw.get("chebyshev", True))

    @property
    def chebyshev_max_terms(self) -> int:
        return int(self.raw.get("chebyshev_max_terms", 20000))
