"""Aggregation and the pre-specified hypothesis tests (see docs/research_plan.md).

A fit is *valid* when R^2 >= 0.95, the ratio reaches at least 0.95 chi_max (PLATEAU_MIN) and r0 < 0.5 (so L* > 0).
The plateau threshold was 0.999 in the first version of the plan; docs/deviations.md records why it was relaxed
and reports the kill test under both thresholds.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .counting import CONVENTIONS, PRIMARY, label
from .pite import DE_CHEM

R2_MIN = 0.95
PLATEAU_MIN = 0.95


def load_runs(out: Path) -> list[dict]:
    runs = []
    for p in sorted((out / "runs").glob("*.json")):
        runs.append(json.loads(p.read_text()))
    return runs


def valid(fit: dict, plateau_min: float = PLATEAU_MIN) -> bool:
    top = fit.get("max_ratio", max(fit.get("ratio", [0.0])))
    return "l_star" in fit and fit.get("r2", 0) >= R2_MIN and top >= plateau_min and fit.get("r0", 1) < 0.5


def _first(seq, pred):
    for i, x in enumerate(seq):
        if pred(x):
            return i
    return None


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


# ---------------------------------------------------------------------------
def heisenberg_tables(runs: list[dict], strict: bool = False) -> tuple[list[dict], dict]:
    rows = []
    for r in runs:
        if r.get("kind") != "heisenberg":
            continue
        for lab, f in r["fits"].items():
            rows.append({"hz": r["hz"], "n": r["n"], "chi_ref": r["chi_ref"], "convention": lab, "l_star": f.get("l_star"),
                         "r2": f.get("r2"), "r0": f.get("r0"), "gamma": f.get("gamma"), "saturates": f.get("saturates"), "valid": valid(f),
                         "valid_strict": valid(f, 0.999), "F_at_Lmax": r["fid_exact"][-1]})
    scaling = {}
    for lab in [label(c) for c in CONVENTIONS]:
        for hz in sorted({r["hz"] for r in rows}):
            sel = [x for x in rows if x["convention"] == lab and x["hz"] == hz and x["n"] >= 10 and x["chi_ref"] == x["n"]]
            ok = [x for x in sel if x["valid_strict" if strict else "valid"]]
            entry = {"n_valid": len(ok), "n_total": len(sel)}
            if len(ok) >= 3:
                ns = np.array([x["n"] for x in ok], float)
                ls = np.array([x["l_star"] for x in ok], float)
                lr = stats.linregress(ns, ls)
                entry.update(slope=lr.slope, intercept=lr.intercept, r2_linear=lr.rvalue**2,
                             monotone=bool(np.all(np.diff(ls[np.argsort(ns)]) > 0)), l_star={int(a): b for a, b in zip(ns, ls)})
            scaling[f"{lab}|hz={hz:g}"] = entry
    return rows, scaling


def killtest_verdict(scaling: dict, conv=PRIMARY, hz_main=(0.0, 0.01, 0.5, 1.0)) -> dict:
    """Pre-specified kill-test criterion (docs/research_plan.md, Sec. 3)."""
    lab = label(conv)
    per = {}
    for hz in hz_main:
        e = scaling.get(f"{lab}|hz={hz:g}")
        if e is None:
            continue
        per[hz] = bool(e.get("n_valid", 0) == e.get("n_total", -1) and e.get("monotone", False) and e.get("r2_linear", 0) >= 0.9)
    return {"convention": lab, "per_hz": per, "pass": bool(per) and all(per.values())}


# ---------------------------------------------------------------------------
def molecule_tables(runs: list[dict], conv=PRIMARY) -> list[dict]:
    lab = label(conv)
    rows = []
    for r in runs:
        if r.get("kind") != "molecule":
            continue
        f = r["fits"][lab]
        ind = r["indicators"]
        row = {"task": r["task"], "system": r["system"], "kind": r["config"]["kind"], "bond": r["config"]["bond"], "n": r["n"],
               "basis": r["config"].get("orbitals", "canonical"), "reference": r.get("reference", "ttsvd"),
               "ref_energy_error": r.get("ref_energy_error"), "dmrg_m": r.get("dmrg_m"),
               "ordering": r["ordering"], "chi_ref": r["chi_ref"], "ref_fid": r["ref_fid"], "l_star": f.get("l_star"), "r2": f.get("r2"),
               "r0": f.get("r0"), "gamma": f.get("gamma"), "saturates": f.get("saturates"), "valid": valid(f),
               **{f"ind_{k}": v for k, v in ind.items()}}
        fid = r["fid_exact"]
        row["l_F99"] = _first(fid, lambda x: x >= 0.99)
        row["l_F999"] = _first(fid, lambda x: x >= 0.999)
        if row["valid"]:
            ls = int(round(f["l_star"]))
            row["F_at_Lstar"] = fid[min(ls, len(fid) - 1)]
        leak = {x["layers"]: x for x in r.get("leakage", [])}
        if leak:
            row["max_leak"] = max(1 - x["w_sector"] for x in leak.values())
            ep = [(l, x.get("energy_projected")) for l, x in sorted(leak.items()) if x.get("energy_projected") is not None]
            row["l_chem_encoder"] = next((l for l, e in ep if e - r["e0"] <= DE_CHEM), None)
        if r.get("pite"):
            mpd = [x for x in r["pite"] if x["start"] == "mpd" and x.get("cx_expected") is not None]
            hf = next(x for x in r["pite"] if x["start"] == "hf")
            row["hf_k_chem"] = hf["pite"]["k_chem"]
            row["hf_cx_expected"] = hf.get("cx_expected")
            if mpd:
                best = min(mpd, key=lambda x: x["cx_expected"])
                row["l_opt"] = best["layers"]
                row["cx_expected_opt"] = best["cx_expected"]
                if row["valid"]:
                    at = {x["layers"]: x for x in mpd}
                    ls = int(round(f["l_star"]))
                    if ls in at:
                        row["cx_expected_Lstar"] = at[ls]["cx_expected"]
                        row["cost_ratio_Lstar_opt"] = at[ls]["cx_expected"] / best["cx_expected"]
            row["cx_trotter_step"] = r["cx_trotter_step"]
            # cost-model robustness: PITE step cost scaled by 0 (encoder only) and 0.5
            for tag, scale in (("step0", 0.0), ("step_half", 0.5), ("dt_half", 2.0)):
                alt = [(x["layers"], (x["cx_prep"] + x["trotter_slices"] * scale * r["cx_trotter_step"]) / x["p_success"])
                       for x in mpd if x.get("p_success")]
                if alt:
                    row[f"l_opt_{tag}"] = min(alt, key=lambda z: z[1])[0]
        rows.append(row)
    return rows


def hypotheses(mrows: list[dict]) -> dict:
    out: dict = {}
    # pre-specified: n >= 10 qubits (at 8 qubits chi = N gives r0 = 1/2 and a degenerate L*), chi = N, interleaved
    base = [r for r in mrows if r["n"] >= 10 and r["chi_ref"] == r["n"] and not r["ordering"].endswith("-blocked")
            and r.get("reference", "ttsvd") == "ttsvd"]
    # H1: logistic law holds
    if base:
        frac = float(np.mean([r["valid"] for r in base]))
        out["H1"] = {"fraction_valid": frac, "n": len(base), "supported": frac >= 0.8}
    # H2: correlation indicators explain L* beyond n
    v = [r for r in base if r["valid"] and r["ordering"] == "canonical"]
    if len(v) >= 8:
        y = np.array([r["l_star"] for r in v])
        n = np.array([r["n"] for r in v], float)

        def adj_r2(X):
            X = np.column_stack([np.ones(len(y)), X])
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            res = y - X @ beta
            r2 = 1 - res @ res / np.sum((y - y.mean()) ** 2)
            k = X.shape[1] - 1
            return 1 - (1 - r2) * (len(y) - 1) / (len(y) - k - 1)

        r2n = adj_r2(n[:, None])
        gains = {}
        for ind in ("S_mid", "sum_s", "max_s", "one_minus_hf", "idist"):
            x = np.array([r[f"ind_{ind}"] for r in v])
            rho = stats.spearmanr(x, y)
            gains[ind] = {"adj_r2_gain": adj_r2(np.column_stack([n, x])) - r2n, "spearman": rho.statistic, "p": rho.pvalue}
        out["H2"] = {"adj_r2_n_only": r2n, "indicators": gains, "n": len(v),
                     "supported": any(g["adj_r2_gain"] >= 0.1 for g in gains.values())}
    # H3: round(L*) is within one layer of the cost-optimal depth
    w = [r for r in base if r["valid"] and r.get("l_opt") is not None]
    if w:
        d = np.array([abs(r["l_opt"] - round(r["l_star"])) for r in w])
        ratio = [r["cost_ratio_Lstar_opt"] for r in w if r.get("cost_ratio_Lstar_opt") is not None]
        out["H3"] = {"fraction_within_1": float(np.mean(d <= 1)), "median_abs_diff": float(np.median(d)), "n": len(w),
                     "median_cost_ratio": float(np.median(ratio)) if ratio else None, "supported": float(np.mean(d <= 1)) >= 0.7}
        for tag in ("step0", "step_half", "dt_half"):
            dd = np.array([abs(r[f"l_opt_{tag}"] - round(r["l_star"])) for r in w if r.get(f"l_opt_{tag}") is not None])
            if dd.size:
                out["H3"][f"fraction_within_1_{tag}"] = float(np.mean(dd <= 1))
    # H4: entanglement-aware orderings lower L*
    h4 = {}
    for alt in ("fiedler", "ga"):
        pairs = []
        by = {(r["system"], r["ordering"]): r for r in base}
        for (sysk, o), r in by.items():
            if o != "canonical":
                continue
            a = by.get((sysk, alt))
            if a and r["valid"] and a["valid"]:
                pairs.append((r["l_star"], a["l_star"]))
        if len(pairs) >= 6:
            c, a = np.array(pairs).T
            wt = stats.wilcoxon(a, c, alternative="less")
            h4[alt] = {"n_pairs": len(pairs), "median_diff": float(np.median(a - c)), "p": float(wt.pvalue), "supported": bool(wt.pvalue < 0.01)}
    if h4:
        out["H4"] = h4
    return out


def analyze(st) -> dict:
    out = st.out
    runs = load_runs(out)
    hrows, scaling = heisenberg_tables(runs)
    res: dict = {}
    tables = out / "tables"
    if hrows:
        _write_csv(tables / "heisenberg_fits.csv", hrows)
        res["heisenberg_scaling"] = scaling
        res["killtest"] = killtest_verdict(scaling)
        res["killtest_strict_plateau"] = killtest_verdict(heisenberg_tables(runs, strict=True)[1])
    mrows_all = {}
    for conv in CONVENTIONS:
        m = molecule_tables(runs, conv)
        if m:
            _write_csv(tables / f"molecules_{label(conv).replace(':', '_')}.csv", m)
            mrows_all[label(conv)] = m
    if mrows_all:
        res["hypotheses"] = hypotheses(mrows_all[label(PRIMARY)])
        dm = [r for r in mrows_all[label(PRIMARY)] if r.get("reference") == "dmrg"]
        if dm:  # post-hoc check: the same tests on DMRG references (docs/deviations.md), per bond dimension
            res["dmrg_reference_check"] = {}
            for tag, sel in (("M=N/2", lambda r: 2 * r["dmrg_m"] == r["n"]), ("M=N", lambda r: r["dmrg_m"] == r["n"])):
                rows = [dict(r, reference="ttsvd") for r in dm if r.get("dmrg_m") and sel(r)]
                if rows:
                    res["dmrg_reference_check"][tag] = hypotheses(rows)
        res["sensitivity"] = {lab: hypotheses(m) for lab, m in mrows_all.items()}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    return res
