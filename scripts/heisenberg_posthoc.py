"""Post-hoc checks of the Heisenberg reproduction (decided 14 Dec 2026 after the molecular results; see
docs/deviations.md). For N = 10..16 and h_z in {0, 0.01, 0.5, 1}:

1. reference construction: TT-SVD truncation of the exact state (as in the kill test) versus a variational
   block2 DMRG ground state with the same bond dimension chi = N (as in Watanabe et al.);
2. round-off sensitivity: the target is perturbed by a random vector of norm --eps before the reference is built
   (seeds 1..S; seed 0 = unperturbed), and the spread of L* is recorded;
3. the minimum relative gap at the chi = 2 truncations (near 0 = non-unique truncation).

    python scripts/heisenberg_posthoc.py [--seeds 5] [--eps 1e-8] [--workers 16] [--out results/heisenberg]
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh

from lstar.analysis import valid
from lstar.counting import CONVENTIONS, PRIMARY, label
from lstar.encode import encode, reference_mps
from lstar.fit import fit_logistic
from lstar.spin import heisenberg_staggered


def one(args: tuple) -> list[dict]:
    n, hz, seeds, eps = args
    H = heisenberg_staggered(n, hz)
    w, v = eigsh(H, k=1, which="SA", tol=1e-12)
    g = v[:, 0] / np.linalg.norm(v[:, 0])
    refs = []
    for seed in range(seeds + 1):
        t = g.copy()
        if seed:
            d = np.random.default_rng(seed).normal(size=g.size)
            t = t + eps * d / np.linalg.norm(d)
            t /= np.linalg.norm(t)
        refs.append(("ttsvd", seed, reference_mps(t, n, n)))
    try:
        from lstar.dmrg import spin_dmrg_reference

        refs.append(("dmrg", 0, spin_dmrg_reference(n, hz, n)[1]))
    except ImportError:
        pass
    rows = []
    for name, seed, ref in refs:
        if ref @ g < 0:
            ref = -ref
        tr = encode(ref, g, n, 8 * n, n)
        row = {"n": n, "hz": hz, "reference": name, "seed": seed, "eps": eps if seed else 0.0, "ref_fid": float((ref @ g) ** 2),
               "ref_energy_error": float(ref @ (H @ ref) - w[0]), "F_8N": tr.fid_exact[-1]}
        for conv in CONVENTIONS:
            r = tr.ratio(conv)
            try:
                f = fit_logistic(r)
                fd = {"l_star": f.l_star, "r2": f.r2, "r0": f.r0, "max_ratio": float(r.max())}
            except Exception:  # noqa: BLE001
                fd = {"max_ratio": float(r.max())}
            lab = label(conv)
            row[f"{lab}|L_star"] = fd.get("l_star")
            row[f"{lab}|valid"] = valid(fd)
            if conv == PRIMARY:
                row["r2"] = fd.get("r2")
                row["max_ratio"] = fd["max_ratio"]
                k = max(int(round(fd.get("l_star", 1) or 1)), 1)
                row["F_at_Lstar"] = tr.fid_exact[min(k, 8 * n)]
                row["min_trunc_gap_first_Lstar_layers"] = float(np.nanmin(tr.trunc_gap[: max(k, 1)]))
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/heisenberg")
    a = ap.parse_args()
    jobs = [(n, hz, a.seeds, a.eps) for hz in (0.0, 0.01, 0.5, 1.0) for n in (10, 12, 14, 16)]
    rows = []
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for rs in ex.map(one, jobs):
                rows += rs
                print(rs[0]["n"], rs[0]["hz"], "done", flush=True)
    else:
        for j in jobs:
            rows += one(j)
            print(j[:2], "done", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / "posthoc.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    lab = label(PRIMARY)
    summ = {}
    for hz in sorted({r["hz"] for r in rows}):
        e = {}
        for name in ("ttsvd", "dmrg"):
            rs = [r for r in rows if r["hz"] == hz and r["reference"] == name]
            if not rs:
                continue
            e[name] = {"fraction_valid": float(np.mean([r[f"{lab}|valid"] for r in rs])),
                       "L_star_by_N": {int(n): [r[f"{lab}|L_star"] for r in rs if r["n"] == n] for n in sorted({r["n"] for r in rs})}}
        tt = [r for r in rows if r["hz"] == hz and r["reference"] == "ttsvd" and r[f"{lab}|valid"]]
        spreads = []
        for n in sorted({r["n"] for r in tt}):
            ls = [r[f"{lab}|L_star"] for r in tt if r["n"] == n]
            if len(ls) > 1:
                spreads.append(max(ls) - min(ls))
        e["ttsvd_L_star_spread_max_over_N"] = float(max(spreads)) if spreads else None
        summ[f"hz={hz:g}"] = e
    (out / "posthoc_summary.json").write_text(json.dumps(summ, indent=1, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
