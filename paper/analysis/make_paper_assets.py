"""Figures, tables and numbers of the paper, from the final result bundle (no recomputation).

    python paper/analysis/make_paper_assets.py --results results --qpu results/qpu --out paper

Inputs: results/<study>/{summary.json, tables/, paper/} written by hpc/13_final.sbatch, and the two hardware runs.
Outputs: paper/figures/*.pdf, paper/tables/*.tex, paper/numbers.json. Every plotted number is also in the CSV files
of the bundle.

Colours: categorical palette checked for colour-vision-deficiency separation (adjacent-pair Delta E >= 8, OKLab x 100);
every series also has a distinct marker, so identity never relies on colour alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAL = {
    "blue": "#257de0",
    "orange": "#f47230",
    "aqua": "#00b894",
    "yellow": "#f2a600",
    "magenta": "#ee7fac",
    "green": "#008a17",
    "purple": "#6a4ce2",
    "grey": "#888888",
}
CONV_ORDER = ["weight:1e-06", "weight:1e-08", "weight:1e-10", "rel:1e-03", "rel:1e-04", "rel:1e-06", "rel:1e-10"]
CONV_TEX = {
    "weight:1e-06": r"$w\leq10^{-6}$",
    "weight:1e-08": r"$w\leq10^{-8}$",
    "weight:1e-10": r"$w\leq10^{-10}$ (primary)",
    "rel:1e-03": r"$s_i/s_0>10^{-3}$",
    "rel:1e-04": r"$s_i/s_0>10^{-4}$",
    "rel:1e-06": r"$s_i/s_0>10^{-6}$",
    "rel:1e-10": r"$s_i/s_0>10^{-10}$",
}
PRIMARY = "weight:1e-10"

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 6.3,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "lines.linewidth": 1.3,
        "lines.markersize": 3.5,
        "axes.grid": True,
        "grid.color": "#e8e8e8",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.edgecolor": "#888888",
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "mathtext.fontset": "cm",
    }
)


def fam_of(row) -> str:
    sysk = row["system"]
    if row["kind"] == "hchain":
        n_atoms = int(sysk.split("_")[0][1:])
        tag = f"H$_{{{n_atoms}}}$" if n_atoms >= 10 else f"H$_{n_atoms}$"
        if "631g" in sysk:
            tag += "/6-31G"
        if "lowdin" in sysk:
            tag += " (Löwdin)"
        return tag
    if row["kind"] == "n2":
        return "N$_2$ CAS(6,6)" if "cas6e6o" in sysk else "N$_2$ CAS(10,8)"
    if row["kind"] == "h2o":
        return "H$_2$O"
    return "LiH"


STYLE = {
    "H$_6$": (PAL["blue"], "o"),
    "H$_8$": (PAL["blue"], "s"),
    "H$_{10}$": (PAL["blue"], "^"),
    "H$_{12}$": (PAL["blue"], "D"),
    "H$_6$ (Löwdin)": (PAL["aqua"], "o"),
    "H$_8$ (Löwdin)": (PAL["aqua"], "s"),
    "H$_{10}$ (Löwdin)": (PAL["aqua"], "^"),
    "H$_{12}$ (Löwdin)": (PAL["aqua"], "D"),
    "LiH": (PAL["orange"], "v"),
    "N$_2$ CAS(6,6)": (PAL["yellow"], "P"),
    "N$_2$ CAS(10,8)": (PAL["magenta"], "X"),
    "H$_2$O": (PAL["green"], "*"),
    "H$_4$/6-31G": (PAL["purple"], "h"),
    "H$_6$/6-31G": (PAL["purple"], "H"),
}


def style(f):
    return STYLE.get(f, (PAL["grey"], "."))


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return max(c - h, 0.0), min(c + h, 1.0)


def logistic(l, r0, g):
    return 1.0 / (1.0 + (1.0 / r0 - 1.0) * np.exp(-g * l))


def load_mol(res: Path, study: str) -> pd.DataFrame:
    p = res / study / "tables" / "molecules_weight_1e-10.csv"
    if not p.exists():
        return pd.DataFrame()
    d = pd.read_csv(p)
    if "reference" not in d:
        d["reference"] = "ttsvd"
    d["reference"] = d["reference"].fillna("ttsvd")
    d["family"] = d.apply(fam_of, axis=1)
    d["study"] = study
    return d


def base(d: pd.DataFrame) -> pd.DataFrame:
    return d[(d.n >= 10) & (d.chi_ref == d.n) & (~d.ordering.str.endswith("blocked")) & (d.reference == "ttsvd")]


# ---------------------------------------------------------------------------------------------------- figures
def fig1(res: Path, figdir: Path, num: dict) -> None:
    ratio = pd.read_csv(res / "heisenberg/figures/heisenberg_ratio.csv")
    fits = pd.read_csv(res / "heisenberg/tables/heisenberg_fits.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.05), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    cols = [PAL["blue"], PAL["orange"], PAL["aqua"], PAL["magenta"]]
    mks = ["o", "s", "^", "D"]
    for i, n in enumerate([10, 12, 14, 16]):
        r = ratio[(ratio.hz == 0.5) & (ratio.N == n)]
        f = fits[(fits.hz == 0.5) & (fits.n == n) & (fits.convention == PRIMARY)].iloc[0]
        ax[0].plot(r.layer / n, r.ratio_primary, mks[i], color=cols[i], mfc="none", ms=2.6, label=f"$N={n}$")
        x = np.linspace(0, r.layer.max(), 400)
        ax[0].plot(x / n, logistic(x, f.r0, f.gamma), "-", color=cols[i], lw=0.9)
    ax[0].set_xlim(0, 1.0)
    ax[0].set_xlabel("layers $l/N$")
    ax[0].set_ylabel(r"$\chi_{\rm cut}(l)/\chi_{\max}$")
    ax[0].legend(loc="lower right")
    ax[0].set_title("(a) $h_z=0.5$, primary count", fontsize=7.5, loc="left")
    for i, hz in enumerate([0.0, 0.01, 0.5, 1.0]):
        s = fits[(fits.hz == hz) & (fits.convention == PRIMARY) & (fits.n >= 10) & fits.valid].sort_values("n")
        ax[1].plot(s.n, s.l_star, "-" + mks[i], color=cols[i], label=f"$h_z={hz:g}$")
    ax[1].set_xlabel("$N$")
    ax[1].set_ylabel("$L^*$")
    ax[1].legend(loc="upper left")
    ax[1].set_title("(b) $L^*$ grows with $N$", fontsize=7.5, loc="left")
    cc = [PAL["purple"], PAL["blue"], PAL["green"], PAL["orange"], PAL["yellow"], PAL["magenta"], PAL["grey"]]
    mm = ["o", "s", "^", "v", "D", "P", "X"]
    for i, conv in enumerate(CONV_ORDER):
        s = fits[(fits.hz == 0.5) & (fits.convention == conv) & (fits.n >= 10) & fits.valid].sort_values("n")
        if len(s) >= 2:
            ax[2].plot(s.n, s.l_star, "-" + mm[i], color=cc[i], lw=1.0, label=CONV_TEX[conv])
    ax[2].set_xlabel("$N$")
    ax[2].set_ylabel("$L^*$")
    ax[2].legend(loc="upper left", fontsize=5.6)
    ax[2].set_title("(c) depends on the count, $h_z=0.5$", fontsize=7.5, loc="left")
    fig.savefig(figdir / "fig1_heisenberg.pdf")
    plt.close(fig)
    piv = fits[(fits.n >= 10) & fits.valid].pivot_table(index=["hz", "n"], columns="convention", values="l_star")
    num["heis_lstar_primary"] = {f"{hz:g}|{n}": float(v) for (hz, n), v in piv[PRIMARY].items()}
    allvalid = [c for c in CONV_ORDER if fits[(fits.n >= 10) & (fits.convention == c)].valid.all()]
    num["heis_conventions_all_valid"] = allvalid
    num["heis_valid_fraction_by_convention"] = fits[fits.n >= 10].groupby("convention").valid.mean().to_dict()
    row = piv.loc[(0.5, 14)]
    num["heis_N14_hz05_range_allvalid"] = [float(row[allvalid].min()), float(row[allvalid].max())]
    num["heis_N14_hz05_range_anyvalid"] = [float(row.min()), float(row.max())]


def fig2(res: Path, figdir: Path, mol: pd.DataFrame, num: dict) -> None:
    ex = pd.read_csv(res / "main/paper/fig_rank_examples.csv")
    b = base(mol)
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.0, 0.9, 0.8], "wspace": 0.95})
    avail = set(ex.task)
    want = [("H$_8$", "h8_R"), ("N$_2$ CAS(10,8)", "n2_R1.600_cas10e8o"), ("LiH", "lih_R")]
    picks = {}
    for lab, prefix in want:
        cand = sorted(t_ for t_ in avail if t_.startswith(prefix) and "_canonical_" in t_)
        if cand:
            picks[lab] = cand[len(cand) // 2]
    for lab, task in picks.items():
        r = ex[ex.task == task]
        if r.empty:
            continue
        c, m = style(lab)
        row = mol[mol.task == task].iloc[0]
        ax[0].plot(
            r.layer,
            r.ratio,
            m,
            color=c,
            ms=2.4,
            mfc="none",
            markevery=max(len(r) // 45, 1),
            label=f"{lab}, {row.bond:.2f} Å" + ("" if row.valid else " (no valid fit)"),
        )
        if row.valid:
            x = np.linspace(0, r.layer.max(), 500)
            ax[0].plot(x, logistic(x, row.r0, row.gamma), "-", color=c, lw=0.9)
    ax[0].set_xscale("symlog", linthresh=10)
    ax[0].set_xlabel("encoder layers $l$")
    ax[0].set_ylabel(r"$\chi_{\rm cut}(l)/\chi_{\max}$")
    ax[0].legend(loc="center right", fontsize=5.4)
    ax[0].set_title("(a) law holds / fails", fontsize=7.5, loc="left")
    allb = pd.concat([b, base(load_mol(res, "extra")), base(load_mol(res, "large")), base(load_mol(res, "extra_large"))])
    order = [
        "H$_6$",
        "H$_8$",
        "H$_{10}$",
        "H$_{12}$",
        "H$_6$ (Löwdin)",
        "H$_8$ (Löwdin)",
        "H$_{10}$ (Löwdin)",
        "H$_{12}$ (Löwdin)",
        "H$_4$/6-31G",
        "H$_6$/6-31G",
        "N$_2$ CAS(10,8)",
        "N$_2$ CAS(6,6)",
        "LiH",
        "H$_2$O",
    ]
    rows = []
    y = 0
    labels = []
    for f in order:
        s = allb[allb.family == f]
        if s.empty:
            continue
        k, n = int(s.valid.sum()), len(s)
        lo, hi = wilson(k, n)
        c, m = style(f)
        main_study = f in set(b.family)
        ax[1].errorbar(
            [k / n],
            [y],
            xerr=[[k / n - lo], [hi - k / n]],
            fmt=m,
            color=c,
            ms=4 if main_study else 3.5,
            mfc=c if main_study else "white",
            capsize=1.8,
            lw=0.9,
        )
        mark = "" if main_study else r"$^\dagger$"
        labels.append(f"{f} ({int(s.n.iloc[0])} q){mark}")
        rows.append({"family": f, "qubits": int(s.n.iloc[0]), "valid": k, "tasks": n, "lo": lo, "hi": hi, "main": main_study})
        y += 1
    ax[1].set_yticks(range(len(labels)))
    ax[1].set_yticklabels(labels, fontsize=6)
    ax[1].invert_yaxis()
    ax[1].axvline(0.8, color=PAL["grey"], ls=":", lw=0.8)
    ax[1].set_xlim(-0.03, 1.03)
    ax[1].set_xlabel("fraction of valid logistic fits")
    ax[1].set_title("(b) by system (95% Wilson CI)", fontsize=7.5, loc="left")
    jit = np.random.default_rng(1).uniform(-0.13, 0.13, len(b))
    ok = b.valid.values
    ax[2].plot(b.ind_S_mid[ok], 1 + jit[ok], "o", color=PAL["blue"], ms=2.2, mfc="none")
    ax[2].plot(b.ind_S_mid[~ok], 0 + jit[~ok], "s", color=PAL["orange"], ms=2.2, mfc="none")
    ax[2].set_yticks([0, 1])
    ax[2].set_yticklabels(["no", "yes"])
    ax[2].set_ylim(-0.5, 1.5)
    ax[2].set_xlabel(r"$S_{\rm mid}$ of the exact state")
    ax[2].set_ylabel("valid fit")
    ax[2].set_title("(c) entanglement", fontsize=7.5, loc="left")
    fig.savefig(figdir / "fig2_validity.pdf")
    plt.close(fig)
    num["validity_by_family"] = rows


def fig3(res: Path, figdir: Path, mol: pd.DataFrame, num: dict) -> None:
    b = base(mol)
    lg = pd.concat([base(load_mol(res, "large")), base(load_mol(res, "extra_large")), base(load_mol(res, "extra"))])
    v = pd.concat([b, lg])
    v = v[v.valid]
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    fams = [f for f in STYLE if f in set(v.family)]
    off = {f: (i - len(fams) / 2) * 0.09 for i, f in enumerate(fams)}
    for f in fams:
        s = v[v.family == f]
        c, m = style(f)
        ax.plot(s.n + off[f], s.l_star, m, color=c, ms=2.8, mfc="none" if "Löwdin" in f else c, alpha=0.85, label=f)
    fits = pd.read_csv(res / "heisenberg/tables/heisenberg_fits.csv")
    h = fits[(fits.hz == 0.5) & (fits.convention == PRIMARY) & (fits.n >= 10) & fits.valid].sort_values("n")
    ax.plot(h.n, h.l_star, "k--", lw=0.9, label="Heisenberg, $h_z=0.5$")
    ax.set_xlabel("qubits $N$")
    ax.set_ylabel("$L^*$ (valid fits)")
    ax.legend(fontsize=5.2, ncol=2, loc="upper left")
    fig.savefig(figdir / "fig3_lstar_vs_n.pdf")
    plt.close(fig)


def fig4(res: Path, figdir: Path, num: dict) -> None:
    p = res / "main/paper/dmrg_vs_ttsvd.csv"
    d = pd.read_csv(p)
    # v0.3.2: low-fidelity DMRG references are genuine lowest-energy bond-M states (docs/deviations.md), so all
    # pairs are shown; the subset with reference fidelity >= 0.05 is reported as a robustness check
    d["low_fid"] = d.dmrg_ref_fid < 0.05
    num["dmrg_low_fidelity_refs"] = int(d.low_fid.sum())
    hi = d[~d.low_fid]
    ok = d.copy()
    ok["family"] = ok.family.str.replace("N2", "N$_2$").str.replace("H10", "H$_{10}$").str.replace("H6", "H$_6$").str.replace("H8", "H$_8$")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.25})
    fig.subplots_adjust(right=0.84)
    fams = [f for f in STYLE if f in set(ok.family)]
    x = np.arange(len(fams))
    tt = [ok[ok.family == f].ttsvd_valid.mean() for f in fams]
    dm = [ok[ok.family == f].dmrg_valid.mean() for f in fams]
    ax[0].bar(x - 0.2, tt, 0.38, color=PAL["blue"], label="TT-SVD reference ($\\chi=N$)")
    ax[0].bar(x + 0.2, dm, 0.38, color=PAL["orange"], label="DMRG reference ($M=N/2$, $N$)", hatch="////", edgecolor="white", lw=0)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(fams, rotation=30, ha="right", fontsize=6)
    ax[0].set_ylabel("fraction of valid fits")
    ax[0].set_ylim(0, 1.05)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.08, 1.06), ncol=2, fontsize=6.3)
    ax[0].set_title("(a) same targets, different references", fontsize=7.5, loc="left")
    both = ok[ok.ttsvd_valid & ok.dmrg_valid]
    for f in fams:
        s = both[both.family == f]
        if s.empty:
            continue
        c, m = style(f)
        ax[1].plot(s.ttsvd_L_star, s.dmrg_L_star, m, color=c, ms=3, mfc="none", label=f)
    lim = [0, max(both.ttsvd_L_star.max(), both.dmrg_L_star.max()) * 1.05] if len(both) else [0, 1]
    ax[1].plot(lim, lim, ":", color=PAL["grey"], lw=0.8)
    ax[1].set_xlabel("$L^*$, TT-SVD reference")
    ax[1].set_ylabel("$L^*$, DMRG reference")
    ax[1].legend(fontsize=5.3, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    ax[1].set_title("(b) where both fits are valid", fontsize=7.5, loc="left")
    fig.savefig(figdir / "fig4_reference.pdf")
    plt.close(fig)
    num["dmrg_check"] = {
        "pairs_all": len(d),
        "pairs_highfid": len(hi),
        "valid_ttsvd_highfid": float(hi.ttsvd_valid.mean()),
        "valid_dmrg_highfid": float(hi.dmrg_valid.mean()),
        "valid_ttsvd_all": float(d.ttsvd_valid.mean()),
        "valid_dmrg_all": float(d.dmrg_valid.mean()),
        "both_valid": len(both),
        "spearman_both": float(both[["ttsvd_L_star", "dmrg_L_star"]].corr(method="spearman").iloc[0, 1]) if len(both) > 3 else None,
        "median_dmrg_minus_ttsvd": float((both.dmrg_L_star - both.ttsvd_L_star).median()) if len(both) else None,
        "by_family": {f: [float(a), float(b_)] for f, a, b_ in zip(fams, tt, dm)},
    }


def fig5(res: Path, figdir: Path, num: dict) -> None:
    cm = pd.read_csv(res / "main/paper/h3_cost_models.csv")
    leak = pd.read_csv(res / "main/paper/fig_leakage.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.42})
    fig.subplots_adjust(right=0.86)
    for i, (model, lab) in enumerate([("pauli", "Pauli-gadget model"), ("df", "double-factorized model")]):
        s = cm[(cm.model == model) & (cm.dt == 0.5)].cost_Lstar_over_min.dropna()
        ax[0].hist(
            np.log10(s),
            bins=np.linspace(0, 1.4, 22),
            histtype="step" if i else "stepfilled",
            lw=1.2,
            color=[PAL["blue"], PAL["orange"]][i],
            alpha=0.75 if not i else 1,
            label=lab,
        )
    ax[0].set_xlabel(r"$\log_{10}[C(L^*)/C_{\min}]$")
    ax[0].set_ylabel("tasks")
    ax[0].legend(fontsize=5.8)
    ax[0].set_title("(a) cost of stopping at $L^*$", fontsize=7.5, loc="left")
    s = cm[(cm.model == "pauli") & (cm.dt == 0.5)]
    ax[1].plot(s.L_star + np.random.default_rng(2).uniform(-0.2, 0.2, len(s)), s.l_opt, "o", color=PAL["blue"], ms=2.2, mfc="none")
    ax[1].plot([1, 10], [1, 10], ":", color=PAL["grey"], lw=0.8)
    ax[1].set_yscale("log")
    ax[1].set_ylim(0.8, 200)
    ax[1].set_xlabel("round($L^*$)")
    ax[1].set_ylabel(r"cheapest depth $l_{\rm opt}$")
    ax[1].set_title("(b) $l_{\\rm opt}$ vs $L^*$", fontsize=7.5, loc="left")
    leak = leak.copy()
    leak["family"] = leak.family.str.replace("N$_2$", "N2", regex=False).str.replace("N2", "N$_2$ CAS").str.replace(" CAS(", " CAS(", regex=False)
    fam_map = {
        "H6": "H$_6$",
        "H8": "H$_8$",
        "H10": "H$_{10}$",
        "H6 Löwdin": "H$_6$ (Löwdin)",
        "H8 Löwdin": "H$_8$ (Löwdin)",
        "H10 Löwdin": "H$_{10}$ (Löwdin)",
        "LiH": "LiH",
        "N$_2$ CAS(6,6)": "N$_2$ CAS(6,6)",
        "N$_2$ CAS(10,8)": "N$_2$ CAS(10,8)",
    }
    for raw in leak.family.unique():
        f = fam_map.get(raw, raw)
        s = leak[leak.family == raw].sort_values("layer")
        c, m = style(f)
        ax[2].plot(
            s.layer,
            np.maximum(s.median_leakage, 1e-7),
            "-" + m,
            color=c,
            ms=2,
            markevery=max(len(s) // 8, 1),
            mfc="none" if "Löwdin" in f else c,
            lw=0.9,
            label=f,
        )
    ax[2].set_yscale("log")
    ax[2].set_xscale("log")
    ax[2].set_xlim(1, None)
    ax[2].set_ylim(1e-5, 0.3)
    ax[2].set_xlabel("encoder layers $l$")
    ax[2].set_ylabel(r"$1-w_{N_\alpha N_\beta}$ (median)")
    ax[2].legend(fontsize=5.0, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1.0), handlelength=1.4)
    ax[2].set_title("(c) symmetry leakage", fontsize=7.5, loc="left")
    fig.savefig(figdir / "fig5_cost_leakage.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------- tables
def tex_frac(k, n):
    return f"{k}/{n}"


def tables(res: Path, tabdir: Path, mol: pd.DataFrame, num: dict) -> None:
    main = json.loads((res / "main/summary.json").read_text())
    pn = json.loads((res / "main/paper/paper_numbers.json").read_text())
    num["paper_numbers_main"] = pn
    num["paper_numbers_extra"] = json.loads((res / "extra/paper/paper_numbers.json").read_text())
    num["paper_numbers_extended"] = json.loads((res / "extended/paper/paper_numbers.json").read_text())
    num["hypotheses"] = main["hypotheses"]
    num["sensitivity"] = main["sensitivity"]
    num["dmrg_reference_check_summary"] = main.get("dmrg_reference_check")
    # Table: pre-specified outcomes
    h = main["hypotheses"]
    h1 = pn["H1_fraction_valid"]
    h4 = pn["H4_effect_sizes"]
    lines = [
        r"\begin{tabular}{lp{0.28\textwidth}p{0.40\textwidth}p{0.16\textwidth}}",
        r"\toprule",
        r"& Decision rule (fixed in advance) & Result & Verdict\\",
        r"\midrule",
        rf"H1 & $\ge80\%$ of fits valid & {100 * h['H1']['fraction_valid']:.1f}\% ({round(h['H1']['fraction_valid'] * h['H1']['n'])}/{h['H1']['n']}; system-bootstrap 95\% CI {100 * h1[1]:.0f}--{100 * h1[2]:.0f}\%) & not supported\\",
        rf"H2 & one indicator adds $\ge0.10$ to adjusted $R^2$ of $L^*\sim N$ & $N$ alone: {h['H2']['adj_r2_n_only']:.2f}; best gain {max(v['adj_r2_gain'] for v in h['H2']['indicators'].values()):+.2f} & not supported\\",
        rf"H3 & round$(L^*)$ within one layer of $l_{{\rm opt}}$ in $\ge70\%$ & {100 * h['H3']['fraction_within_1']:.1f}\%; median $C(L^*)/C_{{\min}}={h['H3']['median_cost_ratio']:.2f}$ & not supported\\",
        rf"H4 & Fiedler or GA order lowers $L^*$ (one-sided Wilcoxon, $p<0.01$) & Fiedler: $p={h4['fiedler']['wilcoxon_p_one_sided']:.4f}$ (Holm ${h4['fiedler']['holm_p']:.4f}$), median $\Delta L^*={h4['fiedler']['median_diff_layers']:+.2f}$, HL ${h4['fiedler']['hodges_lehmann']:+.2f}$ (95\% CI ${h4['fiedler']['median_diff_CI95'][0]:+.2f}$ to ${h4['fiedler']['median_diff_CI95'][1]:+.2f}$). GA: $p={h4['ga']['wilcoxon_p_one_sided']:.3f}$ (Holm ${h4['ga']['holm_p']:.3f}$) & Fiedler: significant, negligible size; GA: not supported\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (tabdir / "outcomes.tex").write_text("\n".join(lines) + "\n")
    # Table: sensitivity across conventions
    rows = [r"\begin{tabular}{lccc}", r"\toprule", r"Counting convention & H1 valid fraction & H3 within one layer & H4 Fiedler $p$\\", r"\midrule"]
    for c in CONV_ORDER:
        v = main["sensitivity"][c]
        p = v.get("H4", {}).get("fiedler", {}).get("p")
        rows.append(
            rf"{CONV_TEX[c]} & {v['H1']['fraction_valid']:.2f} & {v.get('H3', {}).get('fraction_within_1', float('nan')):.2f} & {p:.3g}\\"
            if p is not None
            else rf"{CONV_TEX[c]} & {v['H1']['fraction_valid']:.2f} & {v.get('H3', {}).get('fraction_within_1', float('nan')):.2f} & --\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}"]
    (tabdir / "conventions.tex").write_text("\n".join(rows) + "\n")
    # Table: cost models
    cmn = pn["exploratory_H3_cost_models"]
    rows = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Model, slice length (Ha$^{-1}$) & CNOTs per slice (median) & within one layer & $C(L^*)/C_{\min}$ & $C_{\rm HF}/C(L^*)$\\",
        r"\midrule",
    ]
    for k, v in cmn.items():
        model, dt = k.split("|dt=")
        rows.append(
            rf"{'Pauli' if model == 'pauli' else 'double-factorized'}, {dt} & {v['median_slice_cx']:.0f} & {v['fraction_within_1']:.2f} & {v['median_cost_Lstar_over_min']:.2f} & {v['median_cost_HF_over_Lstar']:.2f}\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}"]
    (tabdir / "cost_models.tex").write_text("\n".join(rows) + "\n")
    # Table: systems
    allm = pd.concat([mol, load_mol(res, "large"), load_mol(res, "extra"), load_mol(res, "extra_large"), load_mol(res, "extended")])
    rows = [r"\begin{tabular}{llcccc}", r"\toprule", r"System & Orbitals & Qubits & Bond lengths (\AA) & Tasks & Study\\", r"\midrule"]
    spec = [
        ("H$_4$, H$_6$, H$_8$, H$_{10}$", "RHF; Löwdin", "8--20", "0.75--3.0 (6)", "main"),
        ("LiH", "RHF", "12", "1.0--4.0 (5)", "main"),
        ("N$_2$ CAS(6e,6o), CAS(10e,8o)", "RHF/CASCI", "12, 16", "0.9--2.4 (6)", "main"),
        ("H$_{12}$", "RHF; Löwdin", "24", "1.0, 2.0", "large"),
        ("H$_4$/6-31G, H$_2$O", "RHF", "16, 14", "0.75--3.0; 0.8--2.2 (6)", "extra"),
        ("H$_6$/6-31G", "RHF", "24", "1.0, 2.0", "extra"),
        ("Heisenberg chain", "--", "8--16", "$h_z\\in\\{0,0.01,0.5,1\\}$", "kill test"),
    ]
    counts = allm.groupby("study").size().to_dict()
    for s, o, q, b_, st in spec:
        rows.append(
            rf"{s} & {o} & {q} & {b_} & {counts.get(st, '' if st != 'kill test' else 20) if st not in ('extra',) else counts.get('extra', 0) + (counts.get('extra_large', 0) if 'H$_6$' in s else 0)} & {st}\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}"]
    # systems table is hand-written in main.tex
    # (tabdir / "systems.tex").write_text("\n".join(rows) + "\n")
    num["task_counts"] = counts


def hardware(qpu_dirs: list[Path], tabdir: Path, num: dict) -> None:
    rows = [r"\begin{tabular}{lccccccc}", r"\toprule", r"& HF & $l=1$ & $l=2$ & $l=3$ & $l=4$ & $l=5$ & $l=6$\\", r"\midrule"]
    hw = {}
    for d in qpu_dirs:
        s = json.loads((d / "summary.json").read_text())
        dev = s["meta"]["backend"]
        circ = {c["name"]: c for c in s["circuits"]}
        names = ["hf"] + [f"l={i}" for i in range(1, 7)]
        res_ = json.loads((d / "raw.json").read_text())["resources"]
        tq = {r["name"]: r["two_qubit"] for r in res_}
        if not hw:
            rows.append("two-qubit gates & " + " & ".join(str(tq[n]) for n in names) + r"\\")
            rows.append("noiseless $E-E_{\\rm FCI}$ & " + " & ".join(f"{1e3 * (circ[n]['noiseless_energy'] - s['e0']):.0f}" for n in names) + r"\\")
        rows.append(
            f"{dev.replace('_', chr(92) + '_')}: $E-E_{{\\rm FCI}}$ & "
            + " & ".join(f"{1e3 * circ[n]['error_vs_fci']:.0f}({1e3 * circ[n]['energy_std']:.0f})" for n in names)
            + r"\\"
        )
        rows.append(
            f"{dev.replace('_', chr(92) + '_')}: $w_{{N_\\alpha N_\\beta}}$ & " + " & ".join(f"{circ[n]['w_sector']:.2f}" for n in names) + r"\\"
        )
        hw[dev] = {
            n: {
                "err_mHa": 1e3 * circ[n]["error_vs_fci"],
                "std_mHa": 1e3 * circ[n]["energy_std"],
                "w_sector": circ[n]["w_sector"],
                "w_number": circ[n]["w_number"],
            }
            for n in names
        }
    rows += [r"\bottomrule", r"\end{tabular}"]
    (tabdir / "hardware.tex").write_text("\n".join(rows) + "\n")
    num["hardware"] = hw


def _sci(x: float) -> str:
    if x >= 0.01:
        return f"{x:.2f}"
    m, e = f"{x:.0e}".split("e")
    return rf"$10^{{{int(e)}}}$" if m == "1" else rf"${m}\times10^{{{int(e)}}}$"


def _mha(x: float) -> str:
    v = 1e3 * x
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def table_dmrg_quality(res: Path, tabdir: Path, num: dict) -> None:
    """Appendix table: quality of the DMRG references (post-hoc check) per system and bond dimension."""
    t = pd.read_csv(res / "main/tables/molecules_weight_1e-10.csv")
    dm = t[t.reference == "dmrg"].copy()
    tt = t[(t.reference == "ttsvd") & (t.chi_ref == t.n) & ~t.ordering.str.endswith("-blocked")]
    ttv = {(r.system, r.ordering): bool(r.valid) for r in tt.itertuples()}
    dm["tt_valid"] = [ttv.get((r.system, r.ordering), np.nan) for r in dm.itertuples()]

    def fam(sys_: str) -> str:
        k = sys_.split("_")[0]
        base = {"h6": "H$_6$", "h8": "H$_8$", "h10": "H$_{10}$", "lih": "LiH"}.get(k)
        if k == "n2":
            base = "N$_2$ CAS(6,6)" if "cas6e6o" in sys_ else "N$_2$ CAS(10,8)"
        return base + (' (L\\"owdin)' if "lowdin" in sys_ else "")

    dm["fam"] = dm.system.map(fam)
    order = [
        "H$_6$",
        "H$_8$",
        "H$_{10}$",
        'H$_6$ (L\\"owdin)',
        'H$_8$ (L\\"owdin)',
        'H$_{10}$ (L\\"owdin)',
        "LiH",
        "N$_2$ CAS(6,6)",
        "N$_2$ CAS(10,8)",
    ]
    rows = [
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"System & $M$ & Tasks & Fidelity, median (min) & $E-E_0$ median (max), mHa & Valid, DMRG & Valid, TT-SVD\\",
        r"\midrule",
    ]
    for f in order:
        for m, g in dm[dm.fam == f].groupby("dmrg_m"):
            rows.append(
                rf"{f} & {int(m)} & {len(g)} & {g.ref_fid.median():.2f} ({_sci(g.ref_fid.min())}) & "
                rf"{1e3 * g.ref_energy_error.median():.1f} ({_mha(g.ref_energy_error.max())}) & {int(g.valid.sum())}/{len(g)} & {int(g.tt_valid.sum())}/{len(g)}\\"
            )
    rows += [r"\bottomrule", r"\end{tabular}"]
    (tabdir / "dmrg_quality.tex").write_text("\n".join(rows) + "\n")
    low = dm[dm.ref_fid < 0.05]
    num["dmrg_low_fid_detail"] = {
        "n": len(low),
        "n_valid": int(low.valid.sum()),
        "min_bond": float(low.bond.min()),
        "max_gap": float(low.ind_gap.max()),
        "dE_range_mHa": [1e3 * float(low.ref_energy_error.min()), 1e3 * float(low.ref_energy_error.max())],
        "systems": sorted(set(low.system)),
    }
    lih = dm[dm.fam == "LiH"]
    num["dmrg_lih"] = {"n": len(lih), "valid": int(lih.valid.sum()), "min_fid": float(lih.ref_fid.min()), "max_dE": float(lih.ref_energy_error.max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--qpu", nargs="*", default=["results/qpu/20261214-142022_qpu", "results/qpu/20261214-143229_qpu"])
    ap.add_argument("--out", default="paper")
    a = ap.parse_args()
    res, out = Path(a.results), Path(a.out)
    figdir, tabdir = out / "figures", out / "tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir.mkdir(parents=True, exist_ok=True)
    num: dict = {}
    mol = load_mol(res, "main")
    fig1(res, figdir, num)
    fig2(res, figdir, mol, num)
    fig3(res, figdir, mol, num)
    fig4(res, figdir, num)
    fig5(res, figdir, num)
    tables(res, tabdir, mol, num)
    table_dmrg_quality(res, tabdir, num)
    hardware([Path(p) for p in a.qpu], tabdir, num)
    (out / "numbers.json").write_text(json.dumps(num, indent=1, default=float))
    print("wrote", sorted(p.name for p in figdir.iterdir()), sorted(p.name for p in tabdir.iterdir()))


if __name__ == "__main__":
    main()
