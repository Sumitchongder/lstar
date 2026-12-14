"""Matrix product states of qubit chains and Ran-type matrix-product-disentangler (MPD) layers.

Conventions
-----------
* A state of ``n`` qubits is a complex (or real) vector of length ``2**n``. Site ``k`` (``k = 0..n-1``)
  is axis ``k`` of ``psi.reshape((2,) * n)``, i.e. site 0 is the most significant bit. Qiskit uses the
  opposite (little-endian) order; :func:`lstar.circuits.to_qiskit_order` converts.
* MPS tensors are lists ``A[k]`` of shape ``(chi_left, 2, chi_right)`` with ``chi_left(0) = chi_right(n-1) = 1``.

Encoding (Ran, Phys. Rev. A 101, 032310 (2020); Watanabe et al., arXiv:2605.30141)
--------------------------------------------------------------------------------------
One MPD layer is built from the bond-dimension-2 truncation of the current state in left-canonical form.
The bond-2 state is exactly ``P |0...0>`` with the sequential circuit

    P = G_0 G_{0,1} G_{1,2} ... G_{n-2,n-1}

(rightmost gate acts first): ``G_{n-2,n-1}`` prepares the last tensor on qubits (n-2, n-1),
``G_{k,k+1}`` maps the bond carried by qubit k+1 to (bond on qubit k, physical on qubit k+1), and the
single-qubit gate ``G_0`` maps the last bond to the physical state of qubit 0. Each gate is the
completion of a left-canonical tensor (an isometry) to a unitary (kernel completion, no optimisation).
The layer is ``U = P^dagger``; it is applied to the untruncated state.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
# MPS from a state vector
# ---------------------------------------------------------------------------
def tt_svd(psi: np.ndarray, n: int, chi: int | None = None, cutoff: float = 0.0, gaps: list | None = None) -> list[np.ndarray]:
    """Left-canonical MPS of ``psi`` by successive SVDs, keeping at most ``chi`` singular values per bond.

    With ``chi=None`` the decomposition is exact (up to ``cutoff``). The returned MPS is normalised. Truncating
    left to right in canonical form gives the standard quasi-optimal bond-``chi`` approximation.
    """
    psi = np.asarray(psi)
    rest = psi.reshape(1, -1) / np.linalg.norm(psi)
    tensors = []
    for _ in range(n - 1):
        cl = rest.shape[0]
        mat = rest.reshape(cl * 2, -1)
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        keep = int(np.sum(s > cutoff * s[0])) if cutoff > 0 else len(s)
        if chi is not None:
            keep = min(keep, chi)
        keep = max(keep, 1)
        if gaps is not None and keep < len(s) and s[keep - 1] > 0:
            # relative gap between the last kept and the first discarded singular value: ~0 means the
            # truncation is not unique (degenerate Schmidt values) and the result depends on round-off
            gaps.append(float((s[keep - 1] - s[keep]) / s[keep - 1]))
        u, s, vh = u[:, :keep], s[:keep], vh[:keep]
        tensors.append(u.reshape(cl, 2, keep))
        rest = (s[:, None] * vh)
    last = rest.reshape(rest.shape[0], 2, 1)
    tensors.append(last / np.linalg.norm(last))
    return tensors


def mps_to_vector(tensors: list[np.ndarray]) -> np.ndarray:
    v = tensors[0]
    for t in tensors[1:]:
        v = np.tensordot(v, t, axes=([v.ndim - 1], [0]))
    return v.reshape(-1)


def schmidt_values(psi: np.ndarray, n: int, cut: int | None = None) -> np.ndarray:
    """Schmidt coefficients across the bond between sites ``cut-1`` and ``cut`` (default: central bond)."""
    cut = n // 2 if cut is None else cut
    return np.linalg.svd(np.asarray(psi).reshape(2**cut, -1), compute_uv=False)


def schmidt_rank(s: np.ndarray, tol: float = 1e-10) -> int:
    """Number of Schmidt coefficients above ``tol * s_max`` (the paper does not state its tolerance; see docs)."""
    return int(np.sum(s > tol * s[0]))


def entanglement_entropy(s: np.ndarray) -> float:
    p = np.asarray(s) ** 2
    p = p[p > 1e-300] / p.sum()
    return float(-np.sum(p * np.log(p)))


# ---------------------------------------------------------------------------
# MPD layer
# ---------------------------------------------------------------------------
def _complete_unitary(cols: np.ndarray) -> np.ndarray:
    """Unitary whose first columns are the orthonormal columns ``cols`` (shape (d, m))."""
    d, m = cols.shape
    q, _ = np.linalg.qr(np.hstack([cols, np.eye(d, dtype=cols.dtype)]))
    # make the first m columns exactly equal to ``cols`` (QR may flip signs)
    phases = np.sum(q[:, :m].conj() * cols, axis=0)
    q[:, :m] = q[:, :m] * (phases / np.abs(phases))
    return q[:, :d]


def _pad_tensor(t: np.ndarray) -> np.ndarray:
    """Embed a tensor of shape (cl, 2, cr) with cl, cr <= 2 into shape (2, 2, 2)."""
    out = np.zeros((2, 2, 2), dtype=t.dtype)
    out[: t.shape[0], :, : t.shape[2]] = t
    return out


@dataclass
class MPDLayer:
    """Gates of one preparation layer ``P``; ``gates2[k]`` acts on qubits (k, k+1), ``gate1`` on qubit 0.

    Two-qubit gate matrices use the basis ``|q_k q_{k+1}>`` with q_k the more significant bit.
    """

    n: int
    gate1: np.ndarray  # (2, 2)
    gates2: list[np.ndarray]  # n-1 matrices (4, 4)
    trunc_gap: float = float("nan")  # min over bonds of the relative gap at the chi = 2 truncation

    @property
    def two_qubit_gates(self) -> int:
        return len(self.gates2)


def mpd_layer(psi: np.ndarray, n: int) -> tuple[MPDLayer, float]:
    """MPD preparation layer from the bond-2 truncation of ``psi``; returns (layer, fidelity of the truncation)."""
    gaps: list[float] = []
    A = tt_svd(psi, n, chi=2, gaps=gaps)
    trunc = mps_to_vector(A)
    fid = float(abs(np.vdot(trunc, psi / np.linalg.norm(psi))) ** 2)
    dtype = np.result_type(*[a.dtype for a in A])
    gates2: list[np.ndarray] = [None] * (n - 1)  # type: ignore[list-item]
    # last tensor A[n-1]: (cl, 2, 1) -> normalised vector on (qubit n-2 = bond, qubit n-1 = phys)
    last = _pad_tensor(A[n - 1])[:, :, 0].reshape(4)
    last = last / np.linalg.norm(last)
    gates2[n - 2] = _complete_unitary(last.reshape(4, 1).astype(dtype))
    # middle tensors k = n-2 .. 1: isometry bond_r (qubit k+1) -> (bond_l on qubit k, phys on qubit k+1)
    for k in range(n - 2, 0, -1):
        t = _pad_tensor(A[k])  # (l, s, r)
        cols = t.reshape(4, 2)  # rows (l, s) -> index l*2 + s; columns r
        # ensure orthonormal columns (padding can leave a zero column when chi_r < 2)
        cols = _orthonormal_completion(cols)
        # gate on (q_k, q_{k+1}): input |0>_k |r>_{k+1} -> sum A[l, s, r] |l>_k |s>_{k+1}
        u = np.zeros((4, 4), dtype=dtype)
        # columns for input states |0 r>: index 0*2 + r = r
        u_full = _complete_unitary(cols.astype(dtype))
        u[:, [0, 1]] = u_full[:, [0, 1]]
        u[:, [2, 3]] = u_full[:, [2, 3]]
        gates2[k - 1] = u
    # first tensor A[0]: (1, 2, r): isometry r (qubit 0 holds bond after G_{0,1}) -> phys on qubit 0
    t0 = _pad_tensor(A[0])[0]  # (s, r)
    gate1 = _complete_unitary(_orthonormal_completion(t0).astype(dtype))
    return MPDLayer(n=n, gate1=gate1, gates2=gates2, trunc_gap=min(gaps) if gaps else float("nan")), fid


def _orthonormal_completion(cols: np.ndarray) -> np.ndarray:
    """Replace zero/linearly dependent columns so that the column set is orthonormal (keeps nonzero columns)."""
    d, m = cols.shape
    out = cols.astype(np.result_type(cols.dtype, np.float64)).copy()
    good = [j for j in range(m) if np.linalg.norm(out[:, j]) > 1e-12]
    basis = [out[:, j] / np.linalg.norm(out[:, j]) for j in good]
    for j in range(m):
        if j in good:
            continue
        for e in np.eye(d):
            v = e - sum(np.vdot(b, e) * b for b in basis)
            if np.linalg.norm(v) > 1e-8:
                v = v / np.linalg.norm(v)
                out[:, j] = v
                basis.append(v)
                break
    return out


# ---------------------------------------------------------------------------
# applying gates to state vectors
# ---------------------------------------------------------------------------
def apply_1q(psi: np.ndarray, n: int, gate: np.ndarray, q: int) -> np.ndarray:
    t = psi.reshape((2,) * n)
    t = np.moveaxis(np.tensordot(gate, t, axes=([1], [q])), 0, q)
    return t.reshape(-1)


def apply_2q(psi: np.ndarray, n: int, gate: np.ndarray, q: int) -> np.ndarray:
    """Apply a 4x4 gate on adjacent qubits (q, q+1); basis |q q+1> with q the more significant bit."""
    t = psi.reshape(2**q, 4, 2 ** (n - q - 2))
    return np.einsum("ab,ibj->iaj", gate, t, optimize=True).reshape(-1)


def apply_layer(psi: np.ndarray, layer: MPDLayer, dagger: bool = False) -> np.ndarray:
    """Apply ``P`` (dagger=False) or ``P^dagger`` (dagger=True) of an MPD layer to ``psi``."""
    n = layer.n
    psi = np.asarray(psi, dtype=np.result_type(psi.dtype, layer.gate1.dtype))
    if not dagger:  # P = G_0 G_{0,1} ... G_{n-2,n-1}: apply G_{n-2,n-1} first
        for k in range(n - 2, -1, -1):
            psi = apply_2q(psi, n, layer.gates2[k], k)
        return apply_1q(psi, n, layer.gate1, 0)
    psi = apply_1q(psi, n, layer.gate1.conj().T, 0)
    for k in range(n - 1):
        psi = apply_2q(psi, n, layer.gates2[k].conj().T, k)
    return psi


def zero_state(n: int, dtype=np.float64) -> np.ndarray:
    v = np.zeros(2**n, dtype=dtype)
    v[0] = 1.0
    return v
