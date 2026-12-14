"""Figures (PDF) from the run files. Every figure also writes the numbers it plots to ``figures/*.csv``.

Colours: first slots of a categorical palette checked for colour-vision-deficiency separation (adjacent-pair
Delta E >= 8, OKLab x 100); each series also has its own marker, so identity never relies on colour alone.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .analysis import load_runs, valid
from .counting import CONVENTIONS, PRIMARY, label
from .fit import _logistic

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
TEXT, GRID = "#333333", "#e6e6e6"


def _style(plt) -> None:
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "lines.linewidth": 1.5, "lines.markersize": 4, "axes.edgecolor": "#888888", "axes.labelcolor": TEXT,
                         "xtick.color": TEXT, "ytick.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "legend.frameon": False})


def _csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def fig_heisenberg(runs, figdir: Path, plt) -> list[Path]:
    hs = [r for r in runs if r.get("kind") == "heisenberg" and r["chi_ref"] == r["n"]]
    if not hs:
        return []
    out = []
    lab = label(PRIMARY)
    hz_list = sorted({r["hz"] for r in hs})
    fig, axes = plt.subplots(1, len(hz_list), figsize=(1.75 * len(hz_list) + 0.4, 2.0), sharey=True)
    axes = np.atleast_1d(axes)
    rows = []
    for ax, hz in zip(axes, hz_list):
        sel = sorted([r for r in hs if r["hz"] == hz and r["n"] >= 10], key=lambda r: r["n"])
        for i, r in enumerate(sel):
            y = np.asarray(r["fits"][lab]["ratio"])
            x = np.arange(len(y))
            ax.plot(x / r["n"], y, MARKERS[i], color=PALETTE[i], ms=2.5, mfc="none", label=f"N={r['n']}")
            f = r["fits"][lab]
            if "r0" in f:
                xx = np.linspace(0, x[-1], 300)
                ax.plot(xx / r["n"], _logistic(xx, f["r0"], f["gamma"]), "-", color=PALETTE[i], lw=1)
            rows += [[hz, r["n"], int(l), float(v)] for l, v in zip(x, y)]
        ax.set_title(f"$h_z$ = {hz:g}", fontsize=8)
        ax.set_xlabel("layers / N")
        ax.set_xlim(0, 1.0)
    axes[0].set_ylabel(r"$\chi_{\rm cut}/\chi_{\max}$")
    if axes[-1].get_legend_handles_labels()[0]:
        axes[-1].legend(loc="lower right")
    p = figdir / "heisenberg_ratio.pdf"
    fig.savefig(p)
    plt.close(fig)
    _csv(figdir / "heisenberg_ratio.csv", ["hz", "N", "layer", "ratio_primary"], rows)
    out.append(p)

    # L* vs N for every counting convention (sensitivity)
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.0), sharey=False)
    rows = []
    for ax, hz in zip(axes, [0.0, 0.5]):
        for i, conv in enumerate(CONVENTIONS):
            lb = label(conv)
            pts = sorted([(r["n"], r["fits"][lb].get("l_star")) for r in hs if r["hz"] == hz and r["n"] >= 10 and valid(r["fits"][lb])])
            if len(pts) < 2:
                continue
            n, ls = np.array(pts).T
            ax.plot(n, ls, "-" + MARKERS[i], color=PALETTE[i], label=lb, lw=1)
            rows += [[hz, lb, int(a), float(b)] for a, b in pts]
        ax.set_title(f"$h_z$ = {hz:g}", fontsize=8)
        ax.set_xlabel("N")
    axes[0].set_ylabel(r"$L^*$")
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend(loc="upper left", fontsize=6, ncol=1, bbox_to_anchor=(1.0, 1.0))
    p = figdir / "heisenberg_lstar_conventions.pdf"
    fig.savefig(p)
    plt.close(fig)
    _csv(figdir / "heisenberg_lstar_conventions.csv", ["hz", "convention", "N", "L_star"], rows)
    out.append(p)
    return out


def fig_molecules(runs, figdir: Path, plt) -> list[Path]:
    ms = [r for r in runs if r.get("kind") == "molecule" and r["chi_ref"] == r["n"] and r.get("reference", "ttsvd") == "ttsvd"]
    if not ms:
        return []
    out = []
    lab = label(PRIMARY)
    # (a) ratio curves of the hydrogen chains (canonical) at all bond lengths, one panel per chain length
    chains = sorted({r["n"] for r in ms if r["config"]["kind"] == "hchain"})
    if chains:
        fig, axes = plt.subplots(1, len(chains), figsize=(1.7 * len(chains) + 0.4, 2.0), sharey=True)
        axes = np.atleast_1d(axes)
        rows = []
        for ax, n in zip(axes, chains):
            sel = [r for r in ms if r["config"]["kind"] == "hchain" and r["n"] == n and r["ordering"] == "canonical"]
            sel = sorted(sel, key=lambda r: r["config"]["bond"])
            for i, r in enumerate(sel):
                y = np.asarray(r["fits"][lab]["ratio"])
                ax.plot(np.arange(len(y)), y, "-", color=PALETTE[i % 7], lw=1, label=f"{r['config']['bond']:.2f} Å")
                rows += [[n, r["config"]["bond"], l, float(v)] for l, v in enumerate(y)]
            ax.set_title(f"H$_{{{n // 2}}}$ ({n} qubits)", fontsize=8)
            ax.set_xlabel("layers $l$")
        axes[0].set_ylabel(r"$\chi_{\rm cut}/\chi_{\max}$")
        axes[-1].legend(loc="lower right", fontsize=6)
        p = figdir / "hchain_ratio.pdf"
        fig.savefig(p)
        plt.close(fig)
        _csv(figdir / "hchain_ratio.csv", ["qubits", "bond_A", "layer", "ratio_primary"], rows)
        out.append(p)

    # (b) fidelity, sector weight and expected cost vs layers for each canonical run, L* marked
    sel = [r for r in ms if r["ordering"] == "canonical" and r.get("pite")]
    if sel:
        rows = []
        fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
        for i, r in enumerate(sorted(sel, key=lambda r: (r["n"], r["config"]["bond"]))[:7]):
            c = PALETTE[i % 7]
            name = f"{r['system']}"
            F = np.asarray(r["fid_exact"])
            axes[0].semilogy(np.arange(len(F)), 1 - F, "-", color=c, lw=1, label=name)
            lk = r.get("leakage", [])
            axes[1].semilogy([x["layers"] for x in lk], [max(1 - x["w_sector"], 1e-16) for x in lk], "-", color=c, lw=1)
            mp = [x for x in r["pite"] if x["start"] == "mpd" and x.get("cx_expected")]
            axes[2].semilogy([x["layers"] for x in mp], [x["cx_expected"] for x in mp], "-", color=c, lw=1)
            f = r["fits"][lab]
            if valid(f):
                for ax in axes:
                    ax.axvline(f["l_star"], color=c, ls=":", lw=0.8)
            rows += [[name, x["layers"], x["cx_expected"]] for x in mp]
        axes[0].set_ylabel("1 - F(l)")
        axes[1].set_ylabel("sector leakage")
        axes[2].set_ylabel("expected CNOTs to chem. acc.")
        for ax in axes:
            ax.set_xlabel("layers $l$")
        axes[0].legend(fontsize=5)
        p = figdir / "molecule_depth_tradeoff.pdf"
        fig.savefig(p)
        plt.close(fig)
        _csv(figdir / "molecule_depth_tradeoff.csv", ["system", "layer", "cx_expected"], rows)
        out.append(p)

    # (c) L* against S_mid, by molecule family
    pts = [(r["config"]["kind"], r["n"], r["indicators"]["S_mid"], r["fits"][lab]["l_star"]) for r in ms
           if r["ordering"] == "canonical" and valid(r["fits"][lab])]
    if pts:
        fig, ax = plt.subplots(figsize=(3.2, 2.2))
        fams = sorted({(k, n) for k, n, *_ in pts})
        for i, fam in enumerate(fams):
            xs = [(s, l) for k, n, s, l in pts if (k, n) == fam]
            x, y = np.array(xs).T
            ax.plot(x, y, MARKERS[i % 7], color=PALETTE[i % 7], label=f"{fam[0]} ({fam[1]} q)")
        ax.set_xlabel(r"$S_{\rm mid}$ of the exact state")
        ax.set_ylabel(r"$L^*$")
        ax.legend(fontsize=6)
        p = figdir / "lstar_vs_smid.pdf"
        fig.savefig(p)
        plt.close(fig)
        _csv(figdir / "lstar_vs_smid.csv", ["kind", "qubits", "S_mid", "L_star"], [list(x) for x in pts])
        out.append(p)
    return out


def make_figures(st) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    figdir = st.out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(st.out)
    return fig_heisenberg(runs, figdir, plt) + fig_molecules(runs, figdir, plt)
