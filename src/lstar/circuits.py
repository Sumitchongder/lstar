"""Qiskit circuits for MPD encoders and gate-cost models.

Site k of ``lstar.mps`` is Qiskit qubit ``n-1-k``; with this map the Qiskit statevector of a circuit equals our
site-ordered vector (no reversal needed). The two-qubit gate ``gates2[k]`` (basis |site_k site_{k+1}>, site k
more significant) acts on Qiskit qubits ``[n-2-k, n-1-k]`` (first listed = least significant).
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate

from .mps import MPDLayer

BASIS = ["cx", "rz", "sx", "x"]


def qubit_of(site: int, n: int) -> int:
    return n - 1 - site


def append_layer(qc: QuantumCircuit, layer: MPDLayer, label: str = "") -> None:
    """Append P = G_0 G_{0,1} ... G_{n-2,n-1} (G_{n-2,n-1} first)."""
    n = layer.n
    for k in range(n - 2, -1, -1):
        qc.append(UnitaryGate(layer.gates2[k], label=f"{label}G{k},{k + 1}", check_input=False), [qubit_of(k + 1, n), qubit_of(k, n)])
    qc.append(UnitaryGate(layer.gate1, label=f"{label}G0", check_input=False), [qubit_of(0, n)])


def encoder_circuit(layers: list[MPDLayer], n_layers: int, name: str | None = None) -> QuantumCircuit:
    """Circuit preparing P_1 ... P_l |0> (P_l applied first)."""
    n = layers[0].n
    qc = QuantumCircuit(n, name=name or f"mpd_l{n_layers}")
    for i in reversed(range(n_layers)):
        append_layer(qc, layers[i], label=f"L{i + 1}:")
    return qc


def hf_circuit(n: int, occupied_sites: list[int]) -> QuantumCircuit:
    qc = QuantumCircuit(n, name="hf")
    for k in occupied_sites:
        qc.x(qubit_of(k, n))
    return qc


def cx_count(qc: QuantumCircuit, coupling_map=None, optimization_level: int = 2, seed: int = 0) -> tuple[int, int]:
    """(CNOT count, two-qubit depth) after transpiling to {cx, rz, sx, x} (all-to-all unless a map is given)."""
    t = transpile(qc, basis_gates=BASIS, coupling_map=coupling_map, optimization_level=optimization_level, seed_transpiler=seed)
    ops = t.count_ops()
    depth = t.depth(lambda inst: inst.operation.num_qubits == 2)
    return int(ops.get("cx", 0)), int(depth)


def layer_cx_counts(layers: list[MPDLayer], line: bool = True) -> list[int]:
    """CNOT count of each layer transpiled on a line (nearest-neighbour chain, as on a heavy-hex path)."""
    out = []
    for layer in layers:
        n = layer.n
        qc = QuantumCircuit(n)
        append_layer(qc, layer)
        cmap = [[i, i + 1] for i in range(n - 1)] + [[i + 1, i] for i in range(n - 1)] if line else None
        out.append(cx_count(qc, coupling_map=cmap)[0])
    return out


def controlled_trotter2_cx(weights: np.ndarray) -> int:
    """CNOTs of one controlled second-order Trotter step, Pauli-gadget model.

    Each controlled exp(-i theta P) for a Pauli string of weight w is compiled as a CNOT ladder over the w
    support qubits and the ancilla (2w CNOTs) around one Rz. A second-order step sweeps the terms twice. The
    model ignores cancellations between consecutive gadgets and connectivity (SWAPs), so it is a common upper
    bound used only to compare initial states at fixed Hamiltonian.
    """
    return int(2 * np.sum(2 * np.asarray(weights)))
