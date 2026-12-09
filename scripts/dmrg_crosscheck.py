"""DMRG cross-check of the reference MPS (optional; needs block2).

For every system of a config and the canonical and Fiedler orders: block2 DMRG energies at spatial-orbital bond
dimension M in {n/2, n} (n = qubits) and the energy of the TT-SVD qubit MPS at chi = n used as the encoding
reference. Writes <out>/tables/dmrg_crosscheck.csv.

    python scripts/dmrg_crosscheck.py configs/main.yaml [--threads 4] [--max-qubits 20]
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from lstar.config import Study
from lstar.dmrg import dmrg_energy, ttsvd_energy
from lstar.molecules import MolSystem
from lstar.pipeline import system_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--max-qubits", type=int, default=20)
    a = ap.parse_args()
    st = Study.load(a.config)
    rows = []
    keys = [c.key for cfgs in st.series() for c in cfgs]
    for key in keys:
        p = system_path(st.out, key)
        if not p.exists():
            continue
        s = MolSystem.load(p)
        n = s.nqubits
        if n > a.max_qubits:
            continue
        for ordering in ("canonical", "fiedler"):
            spatial = np.asarray(s.meta["orders"][ordering])
            e_tt, w_tt = ttsvd_energy(s, ordering, spatial, n)
            row = {"system": key, "ordering": ordering, "qubits": n, "e0": s.e0, "ttsvd_chi": n, "ttsvd_err": e_tt - s.e0,
                   "ttsvd_sector_weight": w_tt}
            for m in sorted({max(n // 2, 2), n}):
                row[f"dmrg_M{m}_err"] = dmrg_energy(s, spatial, m, threads=a.threads) - s.e0
            rows.append(row)
            print(row, flush=True)
    out = st.out / "tables" / "dmrg_crosscheck.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    keys_all = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys_all)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
