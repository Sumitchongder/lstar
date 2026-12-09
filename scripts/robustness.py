"""Robustness of the encoding to tiny perturbations of the target state (pre-specified check).

The bond-2 truncation used to build each MPD layer is not unique when the 2nd and 3rd Schmidt values of a bond
coincide (e.g. for symmetric molecules), and the kernel completion of each gate is arbitrary. Results can then
depend on round-off. For every canonical chi = N task of a config (up to --max-qubits), this script re-encodes the
state after adding a random perturbation of norm --eps (several seeds) and reports the spread of L* (primary
convention) and of F(l) at l = round(L*) and l = 2 round(L*). Writes <out>/tables/robustness.csv.

    python scripts/robustness.py configs/main.yaml [--eps 1e-8] [--seeds 5] [--max-qubits 16]
"""

from __future__ import annotations

import argparse
import csv

import numpy as np

from lstar.config import Study
from lstar.counting import PRIMARY
from lstar.encode import encode, reference_mps
from lstar.fermion import ci_to_qubit, sector_map
from lstar.fit import fit_logistic
from lstar.molecules import MolSystem
from lstar.orderings import mode_order
from lstar.pipeline import system_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--max-qubits", type=int, default=16)
    a = ap.parse_args()
    st = Study.load(a.config)
    rows = []
    for t in st.mol_tasks():
        if t.ordering != "canonical" or t.chi_ref is None:
            continue
        s = MolSystem.load(system_path(st.out, t.system))
        n = s.nqubits
        if n > a.max_qubits or t.chi_ref != n:
            continue
        order = mode_order("canonical", np.asarray(s.meta["orders"]["canonical"]))
        g = ci_to_qubit(s.ci0, sector_map(s.norb, s.nelec, order))
        g /= np.linalg.norm(g)
        for seed in range(a.seeds + 1):  # seed 0 = unperturbed
            v = g.copy()
            if seed:
                d = np.random.default_rng(seed).normal(size=g.size)
                v = v + a.eps * d / np.linalg.norm(d)
                v /= np.linalg.norm(v)
            tr = encode(reference_mps(v, n, t.chi_ref), g, n, t.n_layers, t.chi_ref)
            try:
                f = fit_logistic(tr.ratio(PRIMARY))
                ls = f.l_star
            except Exception:  # noqa: BLE001
                ls = float("nan")
            k = max(int(round(ls)), 1) if np.isfinite(ls) and ls > 0 else 1
            row = {"task": t.key, "seed": seed, "eps": a.eps if seed else 0.0, "l_star": ls,
                   "F_at_Lstar": tr.fid_exact[min(k, t.n_layers)], "F_at_2Lstar": tr.fid_exact[min(2 * k, t.n_layers)]}
            rows.append(row)
            print(row, flush=True)
    out = st.out / "tables" / "robustness.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
