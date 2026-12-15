"""End-to-end runs: Heisenberg reproduction and molecular encoding + PITE.

One *task* = (system, orbital ordering, reference bond dimension). Each task writes
``<out>/runs/<task>.npz`` (singular values per layer, fidelities, gates) and ``<out>/runs/<task>.json``
(summary, PITE per layer, gate counts). ``lstar.analysis`` turns these into tables and figures.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh

from . import __version__
from .circuits import controlled_trotter2_cx, layer_cx_counts
from .counting import CONVENTIONS, PRIMARY, label, rank_curve
from .encode import EncodingTrace, encode, encoder_state, reference_mps
from .fermion import SectorHamiltonian, ci_to_qubit, jw_pauli_terms, pauli_weights, qubit_to_ci, sector_map, sector_weights
from .fit import fit_logistic, fit_logistic3
from .molecules import MolConfig, MolSystem, build_series
from .mps import entanglement_entropy, schmidt_values
from .orderings import idist, mode_order, orbital_entropies, spatial_orders
from .pite import DE_CHEM, Chebyshev, Dense, run_pite
from .spin import heisenberg_staggered, neel_state


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x


def save_run(path: Path, trace: EncodingTrace, summary: dict) -> None:
    """Writes ``<path>.npz`` and ``<path>.json`` (keys contain dots, so ``with_suffix`` must not be used)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    npz, js = Path(f"{path}.npz"), Path(f"{path}.json")
    L = len(trace.layers)
    g2 = np.array([np.stack(lay.gates2) for lay in trace.layers]) if L else np.zeros((0, trace.n - 1, 4, 4))
    g1 = np.array([lay.gate1 for lay in trace.layers]) if L else np.zeros((0, 2, 2))
    np.savez_compressed(npz, svals=trace.svals_array(), entropy=np.array(trace.entropy),
                        fid_exact=np.array(trace.fid_exact), fid_ref=np.array(trace.fid_ref), trunc_fid=np.array(trace.trunc_fid),
                        gates2=g2, gate1=g1)
    js.write_text(json.dumps(_jsonable(summary), indent=1))


def load_layers(npz_path: Path):
    from .mps import MPDLayer

    d = np.load(npz_path)
    return [MPDLayer(n=d["gates2"].shape[1] + 1, gate1=d["gate1"][i], gates2=list(d["gates2"][i])) for i in range(d["gates2"].shape[0])]


def fits_all(trace: EncodingTrace) -> dict:
    out = {}
    for conv in CONVENTIONS:
        r = trace.ratio(conv)
        entry = {"ratio": r, "max_ratio": float(r.max()), "saturates": bool(r.max() >= 0.999)}
        try:
            f2 = fit_logistic(r)
            entry.update(r0=f2.r0, gamma=f2.gamma, l_star=f2.l_star, r2=f2.r2, rmse=f2.rmse)
        except Exception as exc:  # noqa: BLE001
            entry.update(error=f"fit2: {exc}")
        try:
            f3 = fit_logistic3(r)
            entry.update(plateau3=f3.plateau, l_star3=f3.l_star, r2_3=f3.r2)
        except Exception as exc:  # noqa: BLE001
            entry.update(error3=f"fit3: {exc}")
        out[label(conv)] = entry
    return out


def _pite_layers(n_layers: int, spec) -> list[int]:
    """Layers at which leakage and PITE are evaluated.

    ``"all"``; an int stride; an explicit list; or ``{"every_upto": a, "stride": b}`` = all l <= a, then every b-th.
    """
    if spec in (None, "all"):
        return list(range(0, n_layers + 1))
    if isinstance(spec, int):
        return list(range(0, n_layers + 1, spec))
    if isinstance(spec, dict):
        a, b = int(spec["every_upto"]), int(spec["stride"])
        return sorted(set(range(0, min(a, n_layers) + 1)) | set(range(0, n_layers + 1, b)))
    return [int(x) for x in spec if int(x) <= n_layers]


TROTTER_DT = 0.5  # hartree^-1: real-time length of one second-order Trotter slice in the cost model


def cost_table(pite_rows: list[dict], enc_cx_cum: list[int], c_step: int, start_cx: int = 0, dt: float = TROTTER_DT) -> None:
    """Adds total and expected CNOT costs to each row (in place).

    PITE step k needs a controlled real-time evolution of length x_k = s dtau_k; with slices of length ``dt`` the
    PITE part costs C_step * sum_k ceil(x_k / dt) up to chemical accuracy. total = CNOT(state preparation) + that;
    expected = total / P_success, with P_success the probability that every PITE step succeeds and the final state
    is in the target sector. ``dt`` is a modelling constant common to all starts (sensitivity in the analysis).
    """
    for row in pite_rows:
        l = row["layers"]
        prep = start_cx if l is None else enc_cx_cum[l]
        row["cx_prep"] = int(prep)
        k = row["pite"]["k_chem"]
        if k is None:
            row["cx_total"] = row["cx_expected"] = None
            continue
        slices = int(sum(np.ceil(np.asarray(row["pite"]["x"][:k]) / dt))) if k else 0
        row["trotter_slices"] = slices
        row["cx_total"] = int(prep + slices * c_step)
        p = row["pite"]["p_cum_chem"] * row.get("w_sector", 1.0)
        row["p_success"] = p
        row["cx_expected"] = float(row["cx_total"] / p) if p > 0 else None


# ---------------------------------------------------------------------------
# Heisenberg chain (kill test)
# ---------------------------------------------------------------------------
@dataclass
class SpinTask:
    n: int
    hz: float
    chi_ref: int | None
    n_layers: int
    pite_layers: object = None

    @property
    def key(self) -> str:
        chi = "exact" if self.chi_ref is None else f"chi{self.chi_ref}"
        return f"heis_N{self.n}_hz{self.hz:g}_{chi}"


def run_spin(task: SpinTask, out: Path, pite: bool = True) -> dict:
    t0 = time.time()
    n = task.n
    H = heisenberg_staggered(n, task.hz)
    w, v = eigsh(H, k=4, which="SA", tol=1e-12)
    o = np.argsort(w)
    w, v = w[o], v[:, o]
    g = np.real(v[:, 0])
    g = g / np.linalg.norm(g)
    e0 = float(w[0])
    gap = float(w[1] - w[0])
    ref = reference_mps(g, n, task.chi_ref)
    tr = encode(ref, g, n, task.n_layers, task.chi_ref)
    summary: dict = {"task": task.key, "kind": "heisenberg", "n": n, "hz": task.hz, "chi_ref": task.chi_ref, "n_layers": task.n_layers,
                     "e0": e0, "gap": gap, "chi_max": tr.chi_max, "fid_exact": tr.fid_exact, "trunc_fid": tr.trunc_fid, "trunc_gap": tr.trunc_gap,
                     "entropy": tr.entropy, "fits": fits_all(tr), "primary": label(PRIMARY), "version": __version__}
    if pite:
        backend = Dense(H.toarray()) if 2**n <= 4096 else Chebyshev(H, 2**n, e_min=e0)
        rows = []
        neel = neel_state(n)
        rows.append({"start": "neel", "layers": None, "pite": run_pite(backend, neel, g, e0, gap).to_dict()})
        for l in _pite_layers(task.n_layers, task.pite_layers):
            if l == 0:
                continue
            v0 = encoder_state(tr.layers, n, l)
            rows.append({"start": "mpd", "layers": l, "pite": run_pite(backend, v0, g, e0, gap).to_dict()})
        summary["pite"] = rows
    summary["seconds"] = time.time() - t0
    save_run(out / "runs" / task.key, tr, summary)
    return summary


# ---------------------------------------------------------------------------
# molecules
# ---------------------------------------------------------------------------
def system_path(out: Path, key: str) -> Path:
    return out / "systems" / f"{key}.npz"


def prepare_systems(series: list[list[MolConfig]], out: Path, seed: int = 0) -> list[str]:
    """Build integrals, FCI, orbital entropies and orderings for every geometry; returns the system keys."""
    keys = []
    for cfgs in series:
        todo = [c for c in cfgs if not system_path(out, c.key).with_suffix(".json").exists()]
        if todo:
            for s in build_series(cfgs):
                if system_path(out, s.config.key).with_suffix(".json").exists():
                    continue
                t0 = time.time()
                si, mi = orbital_entropies(s.ci0, s.norb, s.nelec)
                orders = spatial_orders(mi, seed=seed)
                s.meta.update(orbital_entropy=si, mutual_information=mi, orders={k: v.tolist() for k, v in orders.items()},
                              idist={k: idist(mi, v) for k, v in orders.items()}, seconds_entropy=time.time() - t0)
                s.meta = _jsonable(s.meta)
                s.save(system_path(out, s.config.key))
        keys += [c.key for c in cfgs]
    return keys


@dataclass
class MolTask:
    system: str
    ordering: str  # canonical | fiedler | ga, optional suffix -blocked
    chi_ref: int | None
    n_layers: int
    pite_layers: object = None
    pite: bool = True
    reference: str = "ttsvd"  # ttsvd (truncated FCI state, primary) | dmrg (block2 ground state, bond dmrg_m)
    dmrg_m: int | None = None  # spatial bond dimension for reference = dmrg (default N/2)

    @property
    def m(self) -> int:
        return self.dmrg_m if self.dmrg_m else self.chi_ref // 2

    @property
    def key(self) -> str:
        if self.reference == "dmrg":
            return f"{self.system}_{self.ordering}_dmrgM{self.m}"
        chi = "exact" if self.chi_ref is None else f"chi{self.chi_ref}"
        return f"{self.system}_{self.ordering}_{chi}"


def _indicators(s: MolSystem, order: np.ndarray, g: np.ndarray, spatial: np.ndarray) -> dict:
    n = s.nqubits
    si = np.asarray(s.meta["orbital_entropy"])
    mi = np.asarray(s.meta["mutual_information"])
    return {"S_mid": entanglement_entropy(schmidt_values(g, n)), "sum_s": float(si.sum()), "max_s": float(si.max()),
            "one_minus_hf": float(1.0 - s.meta["hf_weight"]), "idist": idist(mi, spatial),
            "corr_energy": s.e0 - s.e_hf, "gap": s.gap, "n": n}


def run_molecule(task: MolTask, out: Path, dense_max: int = 6000, chebyshev: bool = True, chebyshev_max_terms: int = 20000) -> dict:
    t0 = time.time()
    s = MolSystem.load(system_path(out, task.system))
    n = s.nqubits
    base = task.ordering.replace("-blocked", "")
    spatial = np.asarray(s.meta["orders"][base])
    order = mode_order(task.ordering, spatial)
    smap = sector_map(s.norb, s.nelec, order)
    g = ci_to_qubit(s.ci0, smap)
    g = g / np.linalg.norm(g)
    hs_ref = SectorHamiltonian(s.h1, s.eri, s.ecore, s.norb, s.nelec)
    dmrg_info = None
    if task.reference == "dmrg":
        if task.ordering.endswith("-blocked") or task.chi_ref is None:
            raise ValueError("DMRG references need an interleaved order and chi_ref = N")
        from .dmrg import dmrg_state

        e_ref, ci_ref, dmrg_info = dmrg_state(s, spatial, task.m, return_info=True)
        ref = ci_to_qubit(ci_ref, smap)
        ref = ref / np.linalg.norm(ref)
    else:
        ref = reference_mps(g, n, task.chi_ref)
        cr = np.ravel(qubit_to_ci(ref, smap))
        e_ref = float(cr @ (hs_ref @ cr) / (cr @ cr))
    tr = encode(ref, g, n, task.n_layers, task.chi_ref)
    cx_layers = layer_cx_counts(tr.layers)
    enc_cx_cum = [0] + list(np.cumsum(cx_layers))
    terms = jw_pauli_terms(s.h1, s.eri, s.ecore, s.norb, order)
    weights = pauli_weights(terms)
    c_step = controlled_trotter2_cx(weights)
    summary: dict = {"task": task.key, "kind": "molecule", "system": task.system, "config": s.config.__dict__, "ordering": task.ordering,
                     "mode_order": order, "chi_ref": task.chi_ref, "n_layers": task.n_layers, "n": n, "norb": s.norb, "nelec": s.nelec,
                     "e0": s.e0, "e1": s.e1, "e_hf": s.e_hf, "gap": s.gap, "chi_max": tr.chi_max,
                     "indicators": _indicators(s, order, g, spatial), "fid_exact": tr.fid_exact, "trunc_fid": tr.trunc_fid, "trunc_gap": tr.trunc_gap,
                     "entropy": tr.entropy, "ref_fid": float(abs(np.vdot(ref, g)) ** 2), "reference": task.reference,
                     "dmrg_m": task.m if task.reference == "dmrg" else None, "ref_rank_mid": int(np.sum(tr.svals[0] > 1e-10 * tr.svals[0][0])),
                     "ref_energy_error": e_ref - s.e0, "fits": fits_all(tr), "primary": label(PRIMARY),
                     "cx_per_layer": cx_layers, "pauli_terms": int(len(weights)), "cx_trotter_step": c_step, "version": __version__,
                     "dmrg_info": dmrg_info}
    # backend for PITE in the target sector
    backend = None
    if task.pite:
        dim = smap.index.size
        hs = SectorHamiltonian(s.h1, s.eri, s.ecore, s.norb, s.nelec)
        if dim <= dense_max:
            hmat = np.array([hs @ e for e in np.eye(dim)])
            backend = Dense(0.5 * (hmat + hmat.T))
            summary["pite_backend"] = "dense"
        elif chebyshev:
            backend = Chebyshev(hs.linear_operator(), dim, e_min=s.e0)
            summary["pite_backend"] = "chebyshev"
            x_max = 0.62 * np.pi / s.gap
            if backend.n_terms(x_max) > chebyshev_max_terms:
                summary["pite_skipped"] = f"Chebyshev terms per step {backend.n_terms(x_max)} > {chebyshev_max_terms} (gap {s.gap:.2e} Ha)"
                backend = None
    ground = np.ravel(s.ci0)
    rows = []
    if backend is not None:
        hf = np.ravel(s.hf_vector())
        rows.append({"start": "hf", "layers": None, "w_sector": 1.0, "pite": run_pite(backend, hf, ground, s.e0, s.gap).to_dict()})
    # symmetry leakage of the encoder output and PITE from it (states are rebuilt per l to bound memory)
    leak = []
    for l in _pite_layers(task.n_layers, task.pite_layers):
        if l == 0:
            continue
        v = encoder_state(tr.layers, n, l)
        sw = sector_weights(v, s.norb, order)
        n_tot: dict[int, float] = {}
        for (a, b), w in sw.items():
            n_tot[a + b] = n_tot.get(a + b, 0.0) + w
        ci = np.ravel(qubit_to_ci(v, smap))
        w_t = float(ci @ ci)
        leak.append({"layers": l, "w_sector": w_t, "w_number": n_tot.get(sum(s.nelec), 0.0),
                     "energy_projected": float(ci @ (hs @ ci) / w_t) if task.pite else None})
        if backend is not None:
            rows.append({"start": "mpd", "layers": l, "w_sector": w_t, "pite": run_pite(backend, ci / np.sqrt(w_t), ground, s.e0, s.gap).to_dict()})
    summary["leakage"] = leak
    if rows:
        # HF in canonical orbitals: X gates only. In a rotated basis (Lowdin): a Givens network of
        # n_occ * n_virt rotations per spin, counted as 2 CNOTs each (estimate).
        nocc = s.nelec[0]
        start_cx = 0 if s.hf_ci is None else 2 * 2 * nocc * (s.norb - nocc)
        summary["hf_prep_cx"] = start_cx
        cost_table(rows, enc_cx_cum, c_step, start_cx=start_cx)
        summary["pite"] = rows
    summary["seconds"] = time.time() - t0
    save_run(out / "runs" / task.key, tr, summary)
    return summary


def rank_curve_from_npz(npz: Path, chi_max: int, conv=PRIMARY) -> np.ndarray:
    d = np.load(npz)
    return rank_curve([row[row > 0] for row in d["svals"]], chi_max, conv)


__all__ = ["SpinTask", "MolTask", "run_spin", "run_molecule", "prepare_systems", "load_layers", "DE_CHEM", "sp"]
