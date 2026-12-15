"""Figures for the paper from the run files. Each figure also writes the plotted numbers to a CSV next to it.

    python scripts/paper_figures.py configs/main.yaml [--heis results/heisenberg]

Colours: categorical palette checked for colour-vision-deficiency separation (adjacent-pair Delta E >= 8, OKLab
x 100); every series also has its own marker, so colour never carries identity alone.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from lstar.analysis import load_runs, valid  # noqa: E402
from lstar.config import Study  # noqa: E402
from lstar.counting import PRIMARY, label  # noqa: E402
from lstar.fit import _logistic  # noqa: E402

LAB = label(PRIMARY)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#888888"]
MK = ["o", "s", "^", "D", "v", "P", "X", "*"]
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "lines.linewidth": 1.4, "lines.markersize": 4, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "legend.frameon": False,
                     "axes.edgecolor": "#888888", "pdf.fonttype": 42})


def family(r: dict) -> str:
    c = r["config"]
    basis = c.get("basis", "sto-3g").lower()
    tag = "" if basis == "sto-3g" else f"/{c['basis']}"
    if c["kind"] == "hchain":
        return f"H{c['n_atoms']}{tag}" + (" Löwdin" if c.get("orbitals", "canonical") == "lowdin" else "")
    if c["kind"] == "n2":
        return f"N$_2$({c['nelecas']},{c['ncas']})" + tag
    if c["kind"] == "h2o":
        return "H2O" + tag
    return c["kind"].replace("lih", "LiH") + tag


def save_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def base(runs, reference="ttsvd"):
    return [r for r in runs if r.get("kind") == "molecule" and r["n"] >= 10 and r["chi_ref"] == r["n"]
            and not r["ordering"].endswith("-blocked") and r.get("reference", "ttsvd") == reference]


def fig_rank_examples(runs, out: Path) -> Path | None:
    """Rank-ratio curves for systems where the law holds and where it fails (canonical order, chi = N)."""
    b = [r for r in base(runs) if r["ordering"] == "canonical"]
    picks = []
    for fam in sorted({family(r) for r in b}):
        rs = sorted([r for r in b if family(r) == fam], key=lambda r: r["config"]["bond"])
        if rs:
            picks.append(rs[len(rs) // 2])
    if not picks:
        return None
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    rows = []
    for i, r in enumerate(picks[:8]):
        f = r["fits"][LAB]
        y = np.asarray(f["ratio"])
        x = np.arange(len(y))
        lab = f"{family(r)} {r['config']['bond']:.2f} Å" + ("" if valid(f) else " (no fit)")
        ax.plot(x, y, MK[i], color=PAL[i], ms=2.2, mfc="none", label=lab, markevery=max(len(x) // 40, 1))
        if valid(f):
            xx = np.linspace(0, x[-1], 400)
            ax.plot(xx, _logistic(xx, f["r0"], f["gamma"]), "-", color=PAL[i], lw=0.9)
        rows += [[r["task"], int(l), float(v)] for l, v in zip(x, y)]
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("encoder layers $l$")
    ax.set_ylabel(r"$\chi_{\rm cut}(l)/\chi_{\max}$")
    ax.legend(loc="lower right", fontsize=5.5)
    p = out / "fig_rank_examples.pdf"
    fig.savefig(p)
    plt.close(fig)
    save_csv(out / "fig_rank_examples.csv", ["task", "layer", "ratio"], rows)
    return p


def fig_validity(runs, out: Path) -> Path | None:
    b = base(runs)
    if not b:
        return None
    fams = sorted({family(r) for r in b}, key=lambda f: (b[[family(r) for r in b].index(f)]["n"], f))
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), gridspec_kw={"width_ratios": [1.1, 1]})
    rows = []
    for i, f in enumerate(fams):
        rs = [r for r in b if family(r) == f]
        k, n = sum(valid(r["fits"][LAB]) for r in rs), len(rs)
        p = k / n
        z = 1.96
        den = 1 + z**2 / n
        c = (p + z**2 / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
        axes[0].errorbar([p], [i], xerr=[[p - (c - h)], [(c + h) - p]], fmt=MK[i % 8], color=PAL[i % 8], capsize=2)
        rows.append([f, n, k, p, c - h, c + h])
    axes[0].set_yticks(range(len(fams)))
    axes[0].set_yticklabels([f"{f} ({b[[family(r) for r in b].index(f)]['n']} q)" for f in fams])
    axes[0].axvline(0.8, color="#888888", ls=":", lw=0.8)
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_xlabel("fraction of valid logistic fits (95 % Wilson CI)")
    s_mid = np.array([r["indicators"]["S_mid"] for r in b])
    ok = np.array([valid(r["fits"][LAB]) for r in b])
    jit = np.random.default_rng(0).uniform(-0.12, 0.12, len(b))
    axes[1].plot(s_mid[ok], 1 + jit[ok], "o", color=PAL[0], ms=2.5, mfc="none", label="valid")
    axes[1].plot(s_mid[~ok], 0 + jit[~ok], "s", color=PAL[1], ms=2.5, mfc="none", label="not valid")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["no", "yes"])
    axes[1].set_xlabel(r"central-cut entropy $S_{\rm mid}$ of the exact state")
    axes[1].set_ylabel("logistic law holds")
    pth = out / "fig_validity.pdf"
    fig.savefig(pth)
    plt.close(fig)
    save_csv(out / "fig_validity.csv", ["family", "tasks", "valid", "fraction", "wilson_lo", "wilson_hi"], rows)
    return pth


def fig_lstar_vs_n(runs, out: Path, heis: Path | None) -> Path | None:
    v = [r for r in base(runs) if valid(r["fits"][LAB])]
    if not v:
        return None
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    rows = []
    fams = sorted({family(r) for r in v})
    for i, f in enumerate(fams):
        rs = [r for r in v if family(r) == f]
        n = np.array([r["n"] for r in rs], float) + (i - len(fams) / 2) * 0.12
        ls = np.array([r["fits"][LAB]["l_star"] for r in rs])
        ax.plot(n, ls, MK[i % 8], color=PAL[i % 8], ms=2.5, mfc="none", label=f, alpha=0.8)
        rows += [[f, r["n"], r["config"]["bond"], r["ordering"], r["fits"][LAB]["l_star"]] for r in rs]
    if heis and (heis / "summary.json").exists():
        sc = json.loads((heis / "summary.json").read_text()).get("heisenberg_scaling", {})
        e = sc.get(f"{LAB}|hz=0.5", {})
        if "l_star" in e:
            nn = np.array([int(k) for k in e["l_star"]])
            ax.plot(nn, list(e["l_star"].values()), "k--", lw=0.9, label="Heisenberg $h_z$=0.5")
            rows += [["Heisenberg hz=0.5", int(k), "", "", val] for k, val in e["l_star"].items()]
    ax.set_xlabel("qubits $N$")
    ax.set_ylabel(r"$L^*$ (valid fits)")
    ax.legend(fontsize=5.5, ncol=2)
    p = out / "fig_lstar_vs_n.pdf"
    fig.savefig(p)
    plt.close(fig)
    save_csv(out / "fig_lstar_vs_n.csv", ["family", "qubits", "bond_A", "ordering", "L_star"], rows)
    return p


def fig_cost(runs, out: Path) -> Path | None:
    """Expected CNOT cost vs depth (normalised to the minimum over evaluated depths), L* marked."""
    v = [r for r in base(runs) if valid(r["fits"][LAB]) and r.get("pite") and r["ordering"] == "canonical"]
    if not v:
        return None
    picks = []
    for fam in sorted({family(r) for r in v}):
        rs = sorted([r for r in v if family(r) == fam], key=lambda r: r["config"]["bond"])
        picks.append(rs[len(rs) // 2])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    rows = []
    ratios = []
    for r in v:
        mp = {x["layers"]: x["cx_expected"] for x in r["pite"] if x["start"] == "mpd" and x.get("cx_expected")}
        k = int(round(r["fits"][LAB]["l_star"]))
        if mp and k in mp:
            ratios.append(mp[k] / min(mp.values()))
    for i, r in enumerate(picks[:8]):
        mp = sorted((x["layers"], x["cx_expected"]) for x in r["pite"] if x["start"] == "mpd" and x.get("cx_expected"))
        if not mp:
            continue
        l, c = np.array(mp).T
        axes[0].plot(l, c / c.min(), "-", color=PAL[i], label=f"{family(r)} {r['config']['bond']:.2f} Å")
        axes[0].axvline(r["fits"][LAB]["l_star"], color=PAL[i], ls=":", lw=0.8)
        rows += [[r["task"], int(a), float(b / c.min())] for a, b in mp]
    axes[0].set_xscale("symlog", linthresh=5)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("encoder layers $l$ (dotted: $L^*$)")
    axes[0].set_ylabel("expected CNOTs / minimum")
    axes[0].legend(fontsize=5.5)
    if ratios:
        axes[1].hist(np.log10(ratios), bins=20, color=PAL[0], edgecolor="white")
        axes[1].set_xlabel(r"$\log_{10}$ [cost at $L^*$ / minimum cost]")
        axes[1].set_ylabel("tasks")
    p = out / "fig_cost.pdf"
    fig.savefig(p)
    plt.close(fig)
    save_csv(out / "fig_cost.csv", ["task", "layer", "cost_over_min"], rows)
    return p


def fig_leakage(runs, out: Path) -> Path | None:
    b = [r for r in base(runs) if r["ordering"] == "canonical" and r.get("leakage")]
    if not b:
        return None
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    rows = []
    for i, fam in enumerate(sorted({family(r) for r in b})):
        rs = [r for r in b if family(r) == fam]
        layers = sorted({x["layers"] for r in rs for x in r["leakage"]})
        med = [np.median([1 - x["w_sector"] for r in rs for x in r["leakage"] if x["layers"] == l]) for l in layers]
        ax.plot(layers, np.maximum(med, 1e-6), "-" + MK[i % 8], color=PAL[i % 8], ms=2, markevery=max(len(layers) // 10, 1), label=fam)
        rows += [[fam, l, m] for l, m in zip(layers, med)]
    ax.set_yscale("log")
    ax.set_xscale("symlog", linthresh=5)
    ax.set_xlabel("encoder layers $l$")
    ax.set_ylabel(r"leakage $1-w_{N_\alpha,N_\beta}$ (median)")
    ax.legend(fontsize=5.5, ncol=2)
    p = out / "fig_leakage.pdf"
    fig.savefig(p)
    plt.close(fig)
    save_csv(out / "fig_leakage.csv", ["family", "layer", "median_leakage"], rows)
    return p


def fig_reference(runs, out: Path) -> Path | None:
    tt = {(r["system"], r["ordering"]): r for r in base(runs)}
    dm = [r for r in runs if r.get("kind") == "molecule" and r.get("reference") == "dmrg"]
    pairs = [(tt[(r["system"], r["ordering"])], r) for r in dm if (r["system"], r["ordering"]) in tt]
    if not pairs:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4))
    rows = []
    ms = sorted({r.get("dmrg_m") for _, r in pairs if r.get("dmrg_m")})
    for t, d in pairs:
        i = ms.index(d.get("dmrg_m")) if d.get("dmrg_m") in ms else 0
        rel = "M = N/2" if d.get("dmrg_m") == d["n"] // 2 else "M = N"
        axes[0].plot(t["ref_fid"], d["ref_fid"], MK[i], color=PAL[i], ms=2.5, mfc="none")
        if valid(t["fits"][LAB]) and valid(d["fits"][LAB]):
            axes[1].plot(t["fits"][LAB]["l_star"], d["fits"][LAB]["l_star"], MK[i], color=PAL[i], ms=2.5, mfc="none")
        rows.append([d["task"], rel, t["ref_fid"], d["ref_fid"], valid(t["fits"][LAB]), valid(d["fits"][LAB]),
                     t["fits"][LAB].get("l_star"), d["fits"][LAB].get("l_star")])
    for ax in axes:
        lim = ax.get_xlim()
        ax.plot(lim, lim, color="#888888", lw=0.7, ls=":")
    axes[0].set_xlabel("reference fidelity, TT-SVD ($\\chi=N$)")
    axes[0].set_ylabel("reference fidelity, DMRG")
    axes[1].set_xlabel("$L^*$, TT-SVD reference")
    axes[1].set_ylabel("$L^*$, DMRG reference")
    p = out / "fig_reference.pdf"
    fig.savefig(p)
    plt.close(fig)
    save_csv(out / "fig_reference.csv", ["task", "dmrg_bond", "ttsvd_ref_fid", "dmrg_ref_fid", "ttsvd_valid", "dmrg_valid",
                                          "ttsvd_L_star", "dmrg_L_star"], rows)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--heis", default="results/heisenberg")
    a = ap.parse_args()
    st = Study.load(a.config)
    runs = load_runs(st.out)
    out = st.out / "paper"
    out.mkdir(parents=True, exist_ok=True)
    heis = Path(a.heis) if a.heis else None
    for fn in (fig_rank_examples, fig_validity, fig_cost, fig_leakage, fig_reference):
        p = fn(runs, out)
        if p:
            print(p)
    p = fig_lstar_vs_n(runs, out, heis)
    if p:
        print(p)


if __name__ == "__main__":
    main()
