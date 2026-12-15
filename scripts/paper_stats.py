"""Statistics for the paper, computed from the run files (results/<study>/runs/*.json).

Everything here is either a pre-specified quantity reported with uncertainty, or is labelled *exploratory*
(decided after the results; docs/deviations.md). Writes results/<study>/paper/paper_numbers.json and CSV tables.

    python scripts/paper_stats.py configs/main.yaml [--boot 2000]

Uncertainty: tasks of the same geometry share the exact state and are not independent, so bootstrap intervals
resample geometries (systems), not tasks.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from lstar.analysis import load_runs, valid
from lstar.config import Study
from lstar.costs import df_rank, df_slice_cx, pite_cx
from lstar.counting import PRIMARY, label
from lstar.molecules import MolSystem
from lstar.pipeline import system_path
from lstar.pite import DE_CHEM

LAB = label(PRIMARY)
RNG = np.random.default_rng(20261214)


def family(r: dict) -> str:
    c = r["config"]
    basis = c.get("basis", "sto-3g").lower()
    tag = "" if basis == "sto-3g" else f"/{c['basis']}"
    if c["kind"] == "hchain":
        return f"H{c['n_atoms']}{tag}" + (" (Löwdin)" if c.get("orbitals", "canonical") == "lowdin" else "")
    if c["kind"] == "n2":
        return f"N2 CAS({c['nelecas']},{c['ncas']})" + tag
    if c["kind"] == "h2o":
        return "H2O" + tag
    return c["kind"].replace("lih", "LiH") + tag


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(c - h), float(c + h)


def cluster_boot(rows: list[dict], stat, n_boot: int) -> tuple[float, float, float]:
    """(estimate, 2.5 %, 97.5 %) resampling systems (geometries) with replacement."""
    by = defaultdict(list)
    for r in rows:
        by[r["system"]].append(r)
    keys = list(by)
    est = stat(rows)
    vals = []
    for _ in range(n_boot):
        pick = RNG.choice(len(keys), size=len(keys), replace=True)
        sample = [r for i in pick for r in by[keys[i]]]
        try:
            v = stat(sample)
        except Exception:  # noqa: BLE001
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan))
    return float(est), float(lo), float(hi)


def base_set(runs: list[dict], reference: str = "ttsvd") -> list[dict]:
    """Pre-specified analysis set: >= 10 qubits, chi_ref = N, interleaved orders."""
    out = []
    for r in runs:
        if r.get("kind") != "molecule" or r["n"] < 10 or r["chi_ref"] != r["n"] or r["ordering"].endswith("-blocked"):
            continue
        if r.get("reference", "ttsvd") != reference:
            continue
        out.append(r)
    return out


def pite_rows(r: dict) -> tuple[dict | None, dict]:
    hf = None
    mpd = {}
    for x in r.get("pite", []):
        if x["start"] == "hf":
            hf = x
        elif x.get("cx_expected") is not None:
            mpd[x["layers"]] = x
    return hf, mpd


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    st = Study.load(a.config)
    runs = load_runs(st.out)
    outdir = st.out / "paper"
    outdir.mkdir(parents=True, exist_ok=True)
    base = base_set(runs)
    num: dict = {"convention": LAB, "n_tasks_base": len(base), "n_systems_base": len({r["system"] for r in base})}

    # ---------------------------------------------------------------- H1 with uncertainty, stratified
    def frac_valid(rows):
        return float(np.mean([valid(r["fits"][LAB]) for r in rows]))

    num["H1_fraction_valid"] = cluster_boot(base, frac_valid, a.boot)
    fam_rows = []
    for fam in sorted({family(r) for r in base}):
        rs = [r for r in base if family(r) == fam]
        k = sum(valid(r["fits"][LAB]) for r in rs)
        lo, hi = wilson(k, len(rs))
        fam_rows.append({"family": fam, "qubits": rs[0]["n"], "tasks": len(rs), "valid": k, "fraction": k / len(rs), "wilson_lo": lo, "wilson_hi": hi,
                         "median_S_mid": float(np.median([r["indicators"]["S_mid"] for r in rs])),
                         "median_ref_fid": float(np.median([r["ref_fid"] for r in rs]))})
    write_csv(outdir / "h1_by_family.csv", fam_rows)
    num["H1_by_family"] = fam_rows

    # exploratory: does the entanglement of the exact state predict whether the law holds?
    y = np.array([valid(r["fits"][LAB]) for r in base], dtype=int)
    x = np.array([r["indicators"]["S_mid"] for r in base])
    if 0 < y.sum() < len(y):
        u = stats.mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided")
        num["exploratory_validity_vs_S_mid"] = {"AUC": float(u.statistic / (y.sum() * (len(y) - y.sum()))), "p": float(u.pvalue),
                                                "median_S_mid_valid": float(np.median(x[y == 1])),
                                                "median_S_mid_invalid": float(np.median(x[y == 0]))}

    # ---------------------------------------------------------------- L* vs N
    v = [r for r in base if valid(r["fits"][LAB])]
    lrows = []
    for fam in sorted({family(r) for r in v}):
        rs = [r for r in v if family(r) == fam]
        ls = np.array([r["fits"][LAB]["l_star"] for r in rs])
        lrows.append({"family": fam, "qubits": rs[0]["n"], "valid_tasks": len(rs), "L_star_median": float(np.median(ls)),
                      "L_star_q1": float(np.percentile(ls, 25)), "L_star_q3": float(np.percentile(ls, 75)),
                      "L_star_per_qubit": float(np.median(ls) / rs[0]["n"])})
    write_csv(outdir / "lstar_by_family.csv", lrows)
    num["L_star_by_family"] = lrows
    hc = [r for r in v if r["config"]["kind"] == "hchain" and r["config"].get("orbitals", "canonical") == "canonical"]
    if len({r["n"] for r in hc}) >= 2:
        def slope(rows):
            return stats.linregress([r["n"] for r in rows], [r["fits"][LAB]["l_star"] for r in rows]).slope
        num["L_star_slope_hchain_canonical_per_qubit"] = cluster_boot(hc, slope, a.boot)

    # ---------------------------------------------------------------- H3 details (exploratory parts labelled)
    h3 = []
    for r in v:
        hf, mpd = pite_rows(r)
        if not mpd:
            continue
        ls = int(round(r["fits"][LAB]["l_star"]))
        costs = {l: x["cx_expected"] for l, x in mpd.items()}
        cmin = min(costs.values())
        lopt = min(costs, key=costs.get)
        near = [l for l, c in costs.items() if c <= 1.1 * cmin]
        lmax_eval = max(costs)
        row = {"task": r["task"], "family": family(r), "bond": r["config"]["bond"], "ordering": r["ordering"],
               "L_star": r["fits"][LAB]["l_star"],
               "l_opt": lopt, "l_opt_at_grid_edge": lopt == lmax_eval, "Lstar_in_10pct_set": ls in near,
               "cost_Lstar_over_min": costs.get(ls, np.nan) / cmin if ls in costs else None,
               "cost_HF_over_min": (hf["cx_expected"] / cmin) if hf and hf.get("cx_expected") else None,
               "cost_HF_over_Lstar": (hf["cx_expected"] / costs[ls]) if hf and hf.get("cx_expected") and ls in costs else None,
               "gap": r["gap"], "gap_below_chem_acc": r["gap"] < DE_CHEM}
        if ls in mpd:
            p = mpd[ls]["pite"]
            row.update(k_chem_Lstar=p["k_chem"], k_fid_Lstar=p["k_fid"], P_Lstar=mpd[ls].get("p_success"), w0_Lstar=p["w0"])
        if hf:
            row.update(k_chem_HF=hf["pite"]["k_chem"], k_fid_HF=hf["pite"]["k_fid"], P_HF=hf.get("p_success"), w0_HF=hf["pite"]["w0"])
        h3.append(row)
    write_csv(outdir / "h3_details.csv", h3)
    if h3:
        def m(key):
            vals = [x[key] for x in h3 if x.get(key) is not None and np.isfinite(x[key])]
            return float(np.median(vals)) if vals else None
        num["H3_details"] = {
            "n": len(h3),
            "fraction_l_opt_at_grid_edge": float(np.mean([x["l_opt_at_grid_edge"] for x in h3])),
            "exploratory_fraction_Lstar_within_10pct_of_min_cost": float(np.mean([x["Lstar_in_10pct_set"] for x in h3])),
            "median_cost_Lstar_over_min": m("cost_Lstar_over_min"),
            "median_cost_HF_over_Lstar": m("cost_HF_over_Lstar"),
            "median_cost_HF_over_min": m("cost_HF_over_min"),
            "median_w0_HF": m("w0_HF"), "median_w0_Lstar": m("w0_Lstar"),
            "median_P_HF": m("P_HF"), "median_P_Lstar": m("P_Lstar"),
            "fraction_gap_below_chem_acc": float(np.mean([x["gap_below_chem_acc"] for x in h3])),
        }

    # ---------------------------------------------------------------- H4 effect sizes with uncertainty
    by = {(r["system"], r["ordering"]): r for r in base}
    h4 = {}
    for alt in ("fiedler", "ga"):
        pairs = [(r, by[(s, alt)]) for (s, o), r in by.items() if o == "canonical" and (s, alt) in by
                 and valid(r["fits"][LAB]) and valid(by[(s, alt)]["fits"][LAB])]
        if len(pairs) < 6:
            continue
        diff = np.array([b["fits"][LAB]["l_star"] - c["fits"][LAB]["l_star"] for c, b in pairs])
        walsh = [(diff[i] + diff[j]) / 2 for i in range(len(diff)) for j in range(i, len(diff))]
        boots = [np.median(RNG.choice(diff, size=len(diff))) for _ in range(a.boot)]
        h4[alt] = {"n_pairs": len(pairs), "median_diff_layers": float(np.median(diff)), "hodges_lehmann": float(np.median(walsh)),
                   "median_diff_CI95": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
                   "median_relative_diff": float(np.median(diff / np.array([c["fits"][LAB]["l_star"] for c, _ in pairs]))),
                   "wilcoxon_p_one_sided": float(stats.wilcoxon(diff, alternative="less").pvalue)}
    if h4:  # Holm correction over the two pre-specified H4 tests (reported in addition to the raw p-values)
        alts = sorted(h4, key=lambda k: h4[k]["wilcoxon_p_one_sided"])
        m = len(alts)
        running = 0.0
        for i, k in enumerate(alts):
            running = max(running, min(1.0, (m - i) * h4[k]["wilcoxon_p_one_sided"]))
            h4[k]["holm_p"] = running
    num["H4_effect_sizes"] = h4

    # ---------------------------------------------------------------- cost-model sensitivity for H3 (exploratory)
    dts = (0.1, 0.25, 0.5, 1.0)
    rank_cache: dict = {}
    cm_rows = []
    for r in v:
        hf, mpd = pite_rows(r)
        if not mpd:
            continue
        if r["system"] not in rank_cache:
            s = MolSystem.load(system_path(st.out, r["system"]))
            rank_cache[r["system"]] = (s.norb, df_rank(s.eri))
        norb, L = rank_cache[r["system"]]
        slices = {"pauli": r["cx_trotter_step"], "df": df_slice_cx(norb, L)}
        ls = int(round(r["fits"][LAB]["l_star"]))
        for model, sc in slices.items():
            for dt in dts:
                def cost(x, sc=sc, dt=dt):
                    p = x.get("p_success") or (x["pite"]["p_cum_chem"] * x.get("w_sector", 1.0) if x["pite"]["p_cum_chem"] else None)
                    if x["pite"]["k_chem"] is None or not p:
                        return None
                    return (x["cx_prep"] + pite_cx(x["pite"]["x"], x["pite"]["k_chem"], sc, dt)) / p
                costs = {l: cost(x) for l, x in mpd.items()}
                costs = {l: c for l, c in costs.items() if c is not None}
                if not costs:
                    continue
                cmin = min(costs.values())
                lopt = min(costs, key=costs.get)
                chf = cost(dict(hf, cx_prep=hf.get("cx_prep", 0))) if hf else None
                cm_rows.append({"task": r["task"], "model": model, "dt": dt, "slice_cx": sc, "df_leaves": L, "L_star": ls, "l_opt": lopt,
                                "within_1": abs(lopt - ls) <= 1, "at_grid_edge": lopt == max(costs),
                                "cost_Lstar_over_min": costs[ls] / cmin if ls in costs else None,
                                "cost_HF_over_Lstar": (chf / costs[ls]) if chf and ls in costs else None})
    write_csv(outdir / "h3_cost_models.csv", cm_rows)
    cm = {}
    for model in ("pauli", "df"):
        for dt in dts:
            rs = [x for x in cm_rows if x["model"] == model and x["dt"] == dt]
            if not rs:
                continue
            def med(key, rs=rs):
                vals = [x[key] for x in rs if x[key] is not None]
                return float(np.median(vals)) if vals else None
            cm[f"{model}|dt={dt}"] = {"n": len(rs), "fraction_within_1": float(np.mean([x["within_1"] for x in rs])),
                                      "fraction_at_grid_edge": float(np.mean([x["at_grid_edge"] for x in rs])),
                                      "median_cost_Lstar_over_min": med("cost_Lstar_over_min"),
                                      "median_cost_HF_over_Lstar": med("cost_HF_over_Lstar"),
                                      "median_slice_cx": med("slice_cx")}
    num["exploratory_H3_cost_models"] = cm

    # ---------------------------------------------------------------- reference quality and leakage (descriptive)
    ref = []
    for r in base:
        leak = r.get("leakage", [])
        ls = r["fits"][LAB].get("l_star")
        at = None
        if valid(r["fits"][LAB]) and leak:
            k = int(round(ls))
            near = min(leak, key=lambda z: abs(z["layers"] - k))
            at = 1 - near["w_sector"]
        ref.append({"task": r["task"], "family": family(r), "bond": r["config"]["bond"], "ordering": r["ordering"], "ref_fid": r["ref_fid"],
                    "ref_energy_error": r.get("ref_energy_error"), "max_leak": max((1 - z["w_sector"] for z in leak), default=None),
                    "leak_at_Lstar": at, "F_Lmax": r["fid_exact"][-1]})
    write_csv(outdir / "reference_and_leakage.csv", ref)
    fams = sorted({x["family"] for x in ref})
    num["reference_and_leakage_by_family"] = [{
        "family": f,
        "median_ref_fid": float(np.median([x["ref_fid"] for x in ref if x["family"] == f])),
        "min_ref_fid": float(np.min([x["ref_fid"] for x in ref if x["family"] == f])),
        "median_max_leak": float(np.median([x["max_leak"] for x in ref if x["family"] == f and x["max_leak"] is not None] or [np.nan])),
        "median_F_Lmax": float(np.median([x["F_Lmax"] for x in ref if x["family"] == f])),
    } for f in fams]

    # ---------------------------------------------------------------- post-hoc DMRG-reference comparison
    dm = base_set(runs, "dmrg")
    if dm:
        tt = {(r["system"], r["ordering"]): r for r in base}
        pairs = []
        for r in dm:
            t = tt.get((r["system"], r["ordering"]))
            if not t:
                continue
            pairs.append({"system": r["system"], "family": family(r), "ordering": r["ordering"], "bond": r["config"]["bond"],
                          "ttsvd_valid": valid(t["fits"][LAB]), "dmrg_valid": valid(r["fits"][LAB]),
                          "ttsvd_L_star": t["fits"][LAB].get("l_star"), "dmrg_L_star": r["fits"][LAB].get("l_star"),
                          "ttsvd_ref_fid": t["ref_fid"], "dmrg_ref_fid": r["ref_fid"],
                          "ttsvd_ref_energy_error": t.get("ref_energy_error"), "dmrg_ref_energy_error": r.get("ref_energy_error"),
                          "ttsvd_F_Lmax": t["fid_exact"][-1], "dmrg_F_Lmax": r["fid_exact"][-1]})
        write_csv(outdir / "dmrg_vs_ttsvd.csv", pairs)
        both = [p for p in pairs if p["ttsvd_valid"] and p["dmrg_valid"]]
        num["posthoc_dmrg_reference"] = {
            "pairs": len(pairs), "fraction_valid_ttsvd": float(np.mean([p["ttsvd_valid"] for p in pairs])),
            "fraction_valid_dmrg": float(np.mean([p["dmrg_valid"] for p in pairs])),
            "agreement_of_validity": float(np.mean([p["ttsvd_valid"] == p["dmrg_valid"] for p in pairs])),
            "median_abs_L_star_diff_both_valid": float(np.median([abs(p["dmrg_L_star"] - p["ttsvd_L_star"]) for p in both])) if both else None,
            "spearman_L_star_both_valid": (float(stats.spearmanr([p["ttsvd_L_star"] for p in both], [p["dmrg_L_star"] for p in both]).statistic)
                                           if len(both) > 3 else None),
        }

    # ---------------------------------------------------------------- robustness (valid fits only)
    rob = st.out / "tables" / "robustness.csv"
    if rob.exists():
        rr = list(csv.DictReader(rob.open()))
        vt = {r["task"] for r in v}
        groups = defaultdict(list)
        for x in rr:
            if x["task"] in vt:
                groups[x["task"]].append(float(x["l_star"]))
        spreads = [max(g) - min(g) for g in groups.values() if len(g) > 1]
        num["robustness_valid_fits"] = {"tasks": len(spreads), "median_L_star_spread": float(np.median(spreads)) if spreads else None,
                                        "fraction_spread_gt_1_layer": float(np.mean(np.array(spreads) > 1)) if spreads else None,
                                        "max_spread": float(np.max(spreads)) if spreads else None}

    (outdir / "paper_numbers.json").write_text(json.dumps(num, indent=1, default=float))
    short = {k: num[k] for k in num if k not in ("H1_by_family", "L_star_by_family", "reference_and_leakage_by_family")}
    print(json.dumps(short, indent=1, default=float))
    print(f"wrote {outdir}")


if __name__ == "__main__":
    main()
