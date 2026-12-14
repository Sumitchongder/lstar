"""Hardware experiment helpers: export encoder layers and evaluate measured data.

The experiment (notebooks/qpu_h4_lstar.ipynb) prepares the MPD encoder state of a small molecule at
L*-1, L*, L*+1 layers (and the HF determinant as a baseline) and measures

* the energy <H> of the raw (not post-selected) encoder state with EstimatorV2, and
* the weight of the target (n_alpha, n_beta) sector and of the target particle number from Z-basis counts
  with SamplerV2.

Noiseless reference values for every circuit are stored in the export file.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .counting import PRIMARY, label
from .encode import encoder_state
from .fermion import ci_to_qubit, jw_pauli_terms, sector_map, sector_weights, to_sparse_pauli_op
from .molecules import MolSystem
from .mps import MPDLayer
from .pipeline import load_layers, system_path


def export_layers(st, task_key: str, layers: list[int] | None, out: Path) -> dict:
    run = json.loads((st.out / "runs" / f"{task_key}.json").read_text())
    s = MolSystem.load(system_path(st.out, run["system"]))
    if s.hf_ci is not None:
        raise ValueError("the hardware export supports canonical-orbital systems (HF = X gates) only")
    order = np.asarray(run["mode_order"])
    fit = run["fits"][label(PRIMARY)]
    l_star = fit.get("l_star")
    if layers is None:
        if l_star is None or not np.isfinite(l_star) or l_star <= 0:
            raise ValueError("no valid L* for this task; pass --layers explicitly")
        c = int(round(l_star))
        layers = [max(c - 1, 1), c, c + 1]
    all_layers = load_layers(st.out / "runs" / f"{task_key}.npz")
    lmax = max(layers)
    n = s.nqubits
    smap = sector_map(s.norb, s.nelec, order)
    g = ci_to_qubit(s.ci0, smap)
    terms = jw_pauli_terms(s.h1, s.eri, s.ecore, s.norb, order)
    op = to_sparse_pauli_op(terms, n)
    mat = op.to_matrix(sparse=True)
    ref = {}
    for l in layers:
        v = encoder_state(all_layers, n, l)
        sw = sector_weights(v, s.norb, order)
        ref[l] = {"energy": float(np.real(np.vdot(v, mat @ v))), "fidelity": float(abs(np.vdot(g, v)) ** 2),
                  "w_sector": sw.get(tuple(s.nelec), 0.0), "w_number": sum(w for (a, b), w in sw.items() if a + b == sum(s.nelec))}
    hf_sites = [int(k) for k in range(n) if (order[k] % s.norb) < s.nelec[0]]  # alpha_p and beta_p with p < n_occ
    hf_v = np.zeros(2**n)
    hf_v[sum(1 << (n - 1 - k) for k in hf_sites)] = 1.0
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, gates2=np.array([np.stack(x.gates2) for x in all_layers[:lmax]]), gate1=np.array([x.gate1 for x in all_layers[:lmax]]),
                        layers=np.array(layers), mode_order=order, pauli_labels=np.array(op.paulis.to_labels()), pauli_coeffs=op.coeffs.real,
                        hf_sites=np.array(hf_sites))
    info = {"task": task_key, "system": run["system"], "n": n, "norb": s.norb, "nelec": list(s.nelec), "e0": s.e0, "e_hf": s.e_hf,
            "hf_energy_check": float(np.real(np.vdot(hf_v, mat @ hf_v))), "l_star": l_star, "convention": label(PRIMARY),
            "layers": layers, "noiseless": ref, "pauli_terms": len(op)}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    return info


def load_export(path: Path) -> tuple[list[MPDLayer], dict, dict]:
    path = Path(path)
    d = np.load(path)
    layers = [MPDLayer(n=d["gates2"].shape[1] + 1, gate1=d["gate1"][i], gates2=list(d["gates2"][i])) for i in range(d["gates2"].shape[0])]
    info = json.loads(path.with_suffix(".json").read_text())
    arrays = {k: d[k] for k in d.files}
    return layers, info, arrays


def hamiltonian(arrays: dict):
    from qiskit.quantum_info import SparsePauliOp

    return SparsePauliOp(list(arrays["pauli_labels"]), arrays["pauli_coeffs"])


def sector_from_counts(counts: dict[str, int], n: int, mode_order, norb: int, nelec: tuple[int, int]) -> dict:
    """Sector and particle-number weights from Qiskit bitstrings (qubit n-1 leftmost = site 0 leftmost)."""
    order = np.asarray(mode_order)
    tot = sum(counts.values())
    w_sec = w_num = 0
    for bits, c in counts.items():
        occ = np.array([int(b) for b in bits])  # character k = qubit n-1-k = site k
        na = int(np.sum(occ[order < norb]))
        nb = int(occ.sum()) - na
        if na == nelec[0] and nb == nelec[1]:
            w_sec += c
        if na + nb == nelec[0] + nelec[1]:
            w_num += c
    return {"w_sector": w_sec / tot, "w_number": w_num / tot, "shots": tot}


# ---------------------------------------------------------------------------
# running the experiment
# ---------------------------------------------------------------------------
log = logging.getLogger("lstar.hardware")


@dataclass
class HWConfig:
    export: str = "hardware/h4_R1.500_layers.npz"
    mode: str = "qpu"  # qpu | simulate (Aer with the noise model of a fake backend) | ideal
    backend: str | None = None  # QPU name, None = least busy; for simulate: fake backend class name
    shots: int = 4000  # SamplerV2 shots per circuit (sector weights)
    estimator_shots: int = 1000  # EstimatorV2 shots per measurement basis (H4: 68 qubit-wise commuting bases)
    precision: float | None = None  # alternatively a target precision (sets shots ~ 1/precision^2 per basis); None = use shots
    resilience_level: int = 1  # measurement-error mitigation (TREX); no ZNE/PEC
    max_execution_time: int = 300  # QPU-second cap per job
    optimization_level: int = 3
    seed: int = 7
    out_root: str = "results/qpu"


def build_circuits(layers: list[MPDLayer], arrays: dict) -> list[tuple[str, object]]:
    from .circuits import encoder_circuit, hf_circuit

    n = layers[0].n
    out = [("hf", hf_circuit(n, [int(k) for k in arrays["hf_sites"]]))]
    for l in arrays["layers"]:
        out.append((f"l={int(l)}", encoder_circuit(layers, int(l))))
    return out


def _backend(cfg: HWConfig):
    if cfg.mode == "qpu":
        from qiskit_ibm_runtime import QiskitRuntimeService

        service = QiskitRuntimeService()  # saved account; never put credentials in code or notebooks
        return service.backend(cfg.backend) if cfg.backend else service.least_busy(operational=True, simulator=False)
    from qiskit_ibm_runtime import fake_provider

    return getattr(fake_provider, cfg.backend or "FakeFez")()


SECONDS_PER_SHOT = 2.8e-4  # empirical on IBM Heron (P1: 600k shots of small circuits in 164-172 s QPU time)


def estimate_qpu_seconds(cfg: HWConfig) -> dict:
    """Rough QPU-time estimate before submitting (shots x empirical rate + fixed overheads)."""
    layers, info, arrays = load_export(Path(cfg.export))
    H = hamiltonian(arrays)
    labels = H.paulis.to_labels()
    nonid = H[[i for i, lab in enumerate(labels) if set(lab) != {"I"}]]
    n_bases = len(nonid.group_commuting(qubit_wise=True))
    n_circ = 1 + len(arrays["layers"])
    per_basis = cfg.estimator_shots if not cfg.precision else int(np.ceil(cfg.precision ** -2))
    est_shots = n_circ * n_bases * per_basis
    smp_shots = n_circ * cfg.shots
    sec = (est_shots + smp_shots) * SECONDS_PER_SHOT + 30.0 + 2.0 * n_circ  # TREX calibration + per-circuit overhead
    return {"circuits": n_circ, "bases": n_bases, "estimator_shots": est_shots, "sampler_shots": smp_shots, "estimated_qpu_seconds": round(sec)}


def run(cfg: HWConfig, resume: str | None = None) -> Path:
    """Transpile, submit (or simulate), save raw data and analyse. ``resume`` re-attaches to saved job IDs."""
    from qiskit.transpiler import generate_preset_pass_manager

    layers, info, arrays = load_export(Path(cfg.export))
    items = build_circuits(layers, arrays)
    H = hamiltonian(arrays)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(resume) if resume else Path(cfg.out_root) / f"{stamp}_{cfg.mode}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    if cfg.mode == "ideal":
        from qiskit.quantum_info import Statevector

        rows = []
        for name, qc in items:
            sv = Statevector(qc)
            counts = sv.probabilities_dict()
            rows.append({"name": name, "energy": float(np.real(sv.expectation_value(H))), "energy_std": 0.0,
                         "counts": {k: float(v) for k, v in counts.items()}})
        meta = {"backend": "statevector", "job_ids": None}
        resources = []
    else:
        backend = _backend(cfg)
        pm = generate_preset_pass_manager(optimization_level=cfg.optimization_level, backend=backend, seed_transpiler=cfg.seed)
        isa = pm.run([qc for _, qc in items])
        resources = []
        for (name, _), c in zip(items, isa):
            ops = c.count_ops()
            resources.append({"name": name, "two_qubit": int(sum(v for k, v in ops.items() if k in ("cz", "ecr", "cx"))), "depth": c.depth(),
                              "layout": list(c.layout.final_index_layout()) if c.layout else None})
        log.info("two-qubit gates per circuit: %s", [r["two_qubit"] for r in resources])
        obs = [H.apply_layout(c.layout) for c in isa]
        meas = []
        for c in isa:  # measure only the n active qubits: classical bit i = virtual qubit i (= site n-1-i)
            from qiskit import ClassicalRegister

            m = c.copy()
            creg = ClassicalRegister(len(layers[0].gates2) + 1, "meas")
            m.add_register(creg)
            phys = c.layout.final_index_layout()
            m.barrier()
            for i, q in enumerate(phys):
                m.measure(q, creg[i])
            meas.append(m)
        if cfg.mode == "qpu":
            from qiskit_ibm_runtime import EstimatorV2, QiskitRuntimeService, SamplerV2

            job_file = out / "jobs.json"
            if resume and job_file.exists():
                ids = json.loads(job_file.read_text())
                service = QiskitRuntimeService()
                ejob, sjob = service.job(ids["estimator"]), service.job(ids["sampler"])
            else:
                est = EstimatorV2(mode=backend)
                if cfg.precision:
                    est.options.default_precision = cfg.precision
                else:
                    est.options.default_shots = cfg.estimator_shots
                est.options.resilience_level = cfg.resilience_level
                est.options.max_execution_time = cfg.max_execution_time
                est.options.seed_estimator = cfg.seed
                ejob = est.run(list(zip(isa, obs)))
                job_file.write_text(json.dumps({"estimator": ejob.job_id(), "backend": backend.name, "submitted": stamp}))
                smp = SamplerV2(mode=backend)
                smp.options.default_shots = cfg.shots
                smp.options.max_execution_time = cfg.max_execution_time
                sjob = smp.run(meas)
                job_file.write_text(json.dumps({"estimator": ejob.job_id(), "sampler": sjob.job_id(), "backend": backend.name, "submitted": stamp}))
                log.info("submitted estimator %s and sampler %s on %s", ejob.job_id(), sjob.job_id(), backend.name)
            eres, sres = ejob.result(), sjob.result()
            meta = {"backend": backend.name, "job_ids": {"estimator": ejob.job_id(), "sampler": sjob.job_id()}}
            for key, job in (("usage_estimator", ejob), ("usage_sampler", sjob)):
                try:
                    meta[key] = job.usage()
                except Exception:  # noqa: BLE001
                    meta[key] = None
        else:  # simulate
            from qiskit_aer.primitives import EstimatorV2 as AerEstimator
            from qiskit_aer.primitives import SamplerV2 as AerSampler

            est = AerEstimator.from_backend(backend)
            est.options.default_precision = cfg.precision or cfg.estimator_shots ** -0.5
            eres = est.run(list(zip(isa, obs))).result()
            smp = AerSampler.from_backend(backend, seed=cfg.seed)
            sres = smp.run(meas, shots=cfg.shots).result()
            meta = {"backend": f"aer:{backend.name}", "job_ids": None}
        rows = []
        for (name, _), e, s in zip(items, eres, sres):
            rows.append({"name": name, "energy": float(e.data.evs), "energy_std": float(e.data.stds), "counts": s.data.meas.get_counts()})
    (out / "raw.json").write_text(json.dumps({"meta": meta, "resources": resources, "rows": rows, "info": info}, default=float))
    summary = analyse(rows, info, arrays)
    summary.update(meta=meta, resources=resources)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_report(out, summary)
    return out


def analyse(rows: list[dict], info: dict, arrays: dict) -> dict:
    n, norb, nelec = info["n"], info["norb"], tuple(info["nelec"])
    order = arrays["mode_order"]
    res = {"e0": info["e0"], "e_hf": info["e_hf"], "l_star": info.get("l_star"), "circuits": []}
    for r in rows:
        sec = sector_from_counts(r["counts"], n, order, norb, nelec)
        if r["name"].startswith("l="):
            ref = info["noiseless"].get(r["name"][2:])
        else:
            ref = {"energy": info["hf_energy_check"], "w_sector": 1.0, "w_number": 1.0}
        res["circuits"].append({"name": r["name"], "energy": r["energy"], "energy_std": r["energy_std"], "error_vs_fci": r["energy"] - info["e0"],
                                "noiseless_energy": ref["energy"] if ref else None, **sec,
                                "noiseless_w_sector": ref["w_sector"] if ref else None})
    enc = [c for c in res["circuits"] if c["name"].startswith("l=")]
    if enc:
        best = min(enc, key=lambda c: c["energy"])
        res["lowest_energy_depth"] = best["name"]
    return res


def write_report(out: Path, s: dict) -> None:
    ls = s.get("l_star")
    ls_txt = f"{ls:.2f}" if ls is not None and ls > 0 else "not defined (degenerate fit; see docs/research_plan.md)"
    lines = [f"# Hardware run ({s['meta']['backend']})", "",
             f"E_FCI = {s['e0']:.6f} Ha, E_HF = {s['e_hf']:.6f} Ha, L* (primary) = {ls_txt}", "",
             "| circuit | 2q gates | E (Ha) | std | E - E_FCI (mHa) | noiseless E - E_FCI (mHa) | sector weight | noiseless |",
             "|---|---|---|---|---|---|---|---|"]
    rq = {r["name"]: r for r in s.get("resources", [])}
    for c in s["circuits"]:
        ne = (c["noiseless_energy"] - s["e0"]) * 1e3 if c["noiseless_energy"] is not None else float("nan")
        lines.append(f"| {c['name']} | {rq.get(c['name'], {}).get('two_qubit', '-')} | {c['energy']:.5f} | {c['energy_std']:.5f} | "
                     f"{c['error_vs_fci'] * 1e3:.1f} | {ne:.1f} | {c['w_sector']:.3f} | {c['noiseless_w_sector']:.3f} |")
    lines += ["", f"Lowest measured energy at {s.get('lowest_energy_depth')}.", "",
              "Energies are of the raw (not post-selected) encoder states; sector weights come from Z-basis counts."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
