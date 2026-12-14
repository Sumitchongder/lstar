"""Per-site diagnostics of a hardware run: measured vs noiseless occupation of every site, with the physical qubit
that carried it, and the most frequent sectors and bitstrings. No QPU access needed.

    python scripts/qpu_diagnostics.py results/qpu/<dir> [--export hardware/h4_R1.500_layers.npz]

Writes <dir>/site_diagnostics.csv and prints a summary. Bitstrings are site-ordered (character k = site k =
Qiskit virtual qubit n-1-k); 'layout' maps virtual qubit i to its physical qubit.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from lstar.encode import encoder_state
from lstar.hardware import load_export


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--export", default="hardware/h4_R1.500_layers.npz")
    a = ap.parse_args()
    layers, info, arrays = load_export(Path(a.export))
    n, norb = info["n"], info["norb"]
    order = np.asarray(arrays["mode_order"])
    raw = json.loads((Path(a.run_dir) / "raw.json").read_text())
    layout = {x["name"]: x.get("layout") for x in raw.get("resources", [])}
    rows = []
    idx = np.arange(2**n)
    for r in raw["rows"]:
        name = r["name"]
        if name == "hf":
            v = np.zeros(2**n)
            v[sum(1 << (n - 1 - int(k)) for k in arrays["hf_sites"])] = 1.0
        else:
            v = encoder_state(layers, n, int(name[2:]))
        p = np.abs(v) ** 2
        ideal = [float(np.sum(p * ((idx >> (n - 1 - k)) & 1))) for k in range(n)]
        tot = sum(r["counts"].values())
        occ = np.zeros(n)
        sectors = Counter()
        for b, c in r["counts"].items():
            o = np.array([int(x) for x in b])
            occ += c * o
            na = int(o[order < norb].sum())
            sectors[(na, int(o.sum()) - na)] += c
        occ /= tot
        lay = layout.get(name)
        for k in range(n):
            rows.append({"circuit": name, "site": k, "spin_orbital": int(order[k]),
                         "physical_qubit": lay[n - 1 - k] if lay else None,
                         "occupation_hw": float(occ[k]), "occupation_ideal": ideal[k], "excess": float(occ[k] - ideal[k])})
        worst = max(range(n), key=lambda k: abs(occ[k] - ideal[k]))
        top = sorted(r["counts"].items(), key=lambda x: -x[1])[:4]
        print(f"{name:4s} layout={lay}  worst site {worst} (qubit {lay[n - 1 - worst] if lay else '?'}): "
              f"{occ[worst]:.3f} vs {ideal[worst]:.3f};  sectors {[(k, round(c / tot, 3)) for k, c in sectors.most_common(3)]};  "
              f"top {[(b, round(c / tot, 3)) for b, c in top]}")
    out = Path(a.run_dir) / "site_diagnostics.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by_q = {}
    for x in rows:
        if x["physical_qubit"] is not None and x["circuit"] != "hf":
            by_q.setdefault(x["physical_qubit"], []).append(x["excess"])
    print("mean excess occupation per physical qubit (encoder circuits):",
          {q: round(float(np.mean(e)), 3) for q, e in sorted(by_q.items(), key=lambda kv: -abs(np.mean(kv[1])))})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
