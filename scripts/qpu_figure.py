"""Hardware figure for the paper: energy and target-sector weight vs encoder depth on each device, with the
noiseless values and the noisy-simulation prediction made before the runs. Writes PDF + CSV.

    python scripts/qpu_figure.py --run ibm_marrakesh=results/qpu/20261214-142022_qpu \
        --run ibm_fez=results/qpu/20261214-143229_qpu --sim results/qpu/<..._simulate> --out results/qpu/fig_hardware.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAL = ["#257de0", "#f47230", "#00b894", "#888888"]
MK = ["o", "s", "^", "D"]


def load(d: Path) -> dict:
    return json.loads((d / "summary.json").read_text())


def series(s: dict):
    enc = [c for c in s["circuits"] if c["name"].startswith("l=")]
    hf = next(c for c in s["circuits"] if c["name"] == "hf")
    ls = [int(c["name"][2:]) for c in enc]
    return ls, enc, hf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="LABEL=DIR")
    ap.add_argument("--sim", default=None, help="noisy-simulation result dir (prediction)")
    ap.add_argument("--out", default="results/qpu/fig_hardware.pdf")
    a = ap.parse_args()
    plt.rcParams.update({"font.size": 8, "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "legend.frameon": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5))
    rows = []
    first = None
    for i, spec in enumerate(a.run):
        lab, d = spec.split("=", 1)
        s = load(Path(d))
        ls, enc, hf = series(s)
        first = first or (ls, enc)
        ax[0].errorbar(ls, [1e3 * c["error_vs_fci"] for c in enc], yerr=[1e3 * c["energy_std"] for c in enc], fmt=MK[i] + "-",
                       color=PAL[i], ms=3.5, capsize=2, label=lab)
        ax[0].axhline(1e3 * hf["error_vs_fci"], color=PAL[i], ls=":", lw=0.9)
        ax[1].plot(ls, [c["w_sector"] for c in enc], MK[i] + "-", color=PAL[i], ms=3.5, label=lab)
        rows += [[lab, c["name"], c["energy"], c["energy_std"], c["error_vs_fci"], c["w_sector"], c["w_number"]] for c in [hf] + enc]
    if a.sim:
        s = load(Path(a.sim))
        ls, enc, hf = series(s)
        ax[0].plot(ls, [1e3 * c["error_vs_fci"] for c in enc], "x--", color=PAL[2], ms=3.5, label="noisy simulation (prediction)")
        ax[1].plot(ls, [c["w_sector"] for c in enc], "x--", color=PAL[2], ms=3.5, label="noisy simulation (prediction)")
        rows += [["simulation", c["name"], c["energy"], c["energy_std"], c["error_vs_fci"], c["w_sector"], c["w_number"]] for c in [hf] + enc]
    ls, enc = first
    ax[0].plot(ls, [1e3 * (c["noiseless_energy"] - load(Path(a.run[0].split("=", 1)[1]))["e0"]) for c in enc], "k.--", lw=0.8,
               label="noiseless")
    ax[1].plot(ls, [c["noiseless_w_sector"] for c in enc], "k.--", lw=0.8, label="noiseless")
    ax[0].set_xlabel("encoder layers $l$ (dotted: HF on that device)")
    ax[0].set_ylabel(r"$E - E_{\rm FCI}$ (mHa)")
    ax[1].set_xlabel("encoder layers $l$")
    ax[1].set_ylabel(r"target-sector weight $w_{N_\alpha,N_\beta}$")
    ax[0].legend(loc="upper left", fontsize=6)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    with out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device", "circuit", "energy", "energy_std", "error_vs_fci", "w_sector", "w_number"])
        w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
