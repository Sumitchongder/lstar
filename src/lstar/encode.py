"""Layer-by-layer MPD encoding of a reference MPS and the quantities of Watanabe et al. (arXiv:2605.30141).

For layer l = 1, 2, ... the disentangler U_l is built from the bond-2 truncation of the current state
psi_l = U_l ... U_1 |psi_ref> (Ran, PRA 101, 032310 (2020)), and we record

* the central-bond singular values of psi_l (rank counted afterwards with ``counting``),
* F(l) = |<psi_exact | U_1^dag ... U_l^dag |0>|^2, the fidelity of the l-layer encoder with the exact state,
* the fidelity of each bond-2 truncation.

The encoder output P_1 ... P_l |0> is obtained with ``encoder_state``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .counting import PRIMARY, rank_curve
from .mps import MPDLayer, apply_layer, entanglement_entropy, mpd_layer, mps_to_vector, schmidt_values, tt_svd, zero_state


@dataclass
class EncodingTrace:
    n: int
    chi_ref: int | None
    chi_max: int
    layers: list[MPDLayer] = field(default_factory=list)
    svals: list[np.ndarray] = field(default_factory=list)  # central bond, index l = 0..L
    entropy: list[float] = field(default_factory=list)
    fid_exact: list[float] = field(default_factory=list)  # F(l); l = 0 is |<psi_exact|0>|^2
    fid_ref: list[float] = field(default_factory=list)
    trunc_fid: list[float] = field(default_factory=list)
    trunc_gap: list[float] = field(default_factory=list)  # per layer, see mps.MPDLayer.trunc_gap

    def ratio(self, conv: tuple[str, float] = PRIMARY) -> np.ndarray:
        return rank_curve(self.svals, self.chi_max, conv)

    def svals_array(self) -> np.ndarray:
        """Singular values padded with zeros to shape (L+1, chi_max)."""
        out = np.zeros((len(self.svals), self.chi_max))
        for i, s in enumerate(self.svals):
            out[i, : len(s)] = s[: self.chi_max]
        return out


def reference_mps(psi_exact: np.ndarray, n: int, chi: int | None) -> np.ndarray:
    """Bond-``chi`` MPS of the exact state by TT-SVD (``chi=None``: exact), as a normalised vector."""
    if chi is None:
        return psi_exact / np.linalg.norm(psi_exact)
    v = mps_to_vector(tt_svd(psi_exact, n, chi=chi))
    return v / np.linalg.norm(v)


def encode(psi_ref: np.ndarray, psi_exact: np.ndarray, n: int, n_layers: int, chi_ref: int | None = None) -> EncodingTrace:
    """Encode ``psi_ref`` layer by layer; fidelities are measured against ``psi_exact``."""
    tr = EncodingTrace(n=n, chi_ref=chi_ref, chi_max=2 ** (n // 2))
    cur = psi_ref / np.linalg.norm(psi_ref)
    ex = psi_exact / np.linalg.norm(psi_exact)

    def record(cur: np.ndarray, ex: np.ndarray) -> None:
        s = schmidt_values(cur, n)
        tr.svals.append(s)
        tr.entropy.append(entanglement_entropy(s))
        tr.fid_exact.append(float(abs(ex[0]) ** 2))
        tr.fid_ref.append(float(abs(cur[0]) ** 2))

    record(cur, ex)
    for _ in range(n_layers):
        layer, f = mpd_layer(cur, n)
        tr.layers.append(layer)
        tr.trunc_fid.append(f)
        tr.trunc_gap.append(layer.trunc_gap)
        cur = apply_layer(cur, layer, dagger=True)
        ex = apply_layer(ex, layer, dagger=True)
        record(cur, ex)
    return tr


def encoder_state(layers: list[MPDLayer], n: int, n_layers: int, dtype=np.float64, initial: np.ndarray | None = None) -> np.ndarray:
    """P_1 ... P_l |init> (default |0...0>) for the first ``n_layers`` layers."""
    v = zero_state(n, dtype) if initial is None else initial.astype(dtype, copy=True)
    for layer in reversed(layers[:n_layers]):
        v = apply_layer(v, layer)
    return v
