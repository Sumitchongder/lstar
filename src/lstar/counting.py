"""Conventions for counting the central-bond Schmidt rank chi_cut(l).

Watanabe et al. (arXiv:2605.30141) do not state the numerical threshold used to count chi_cut. In exact
arithmetic every disentangling layer applied to a bond-chi MPS creates new, very small singular values, so the
count depends on the threshold (see docs/conventions.md). We therefore fix one primary convention before any
molecular result and report every quantity under several alternatives.

* ``("weight", eps)``: smallest k with discarded weight sum_{i>k} s_i^2 <= eps (s normalised). This is the
  standard DMRG truncation criterion and is scale free. PRIMARY = ("weight", 1e-10), fixed on the Heisenberg
  reproduction (docs/conventions.md) before any molecular calculation.
* ``("rel", tol)``: number of s_i > tol * s_0.
"""

from __future__ import annotations

import numpy as np

PRIMARY: tuple[str, float] = ("weight", 1e-10)
CONVENTIONS: tuple[tuple[str, float], ...] = (
    ("weight", 1e-6),
    ("weight", 1e-8),
    ("weight", 1e-10),
    ("rel", 1e-3),
    ("rel", 1e-4),
    ("rel", 1e-6),
    ("rel", 1e-10),
)


def label(conv: tuple[str, float]) -> str:
    return f"{conv[0]}:{conv[1]:.0e}"


def parse(text: str) -> tuple[str, float]:
    mode, tol = text.split(":")
    if mode not in ("weight", "rel"):
        raise ValueError(f"unknown counting mode {mode!r}")
    return mode, float(tol)


def count_rank(s: np.ndarray, conv: tuple[str, float] = PRIMARY) -> int:
    s = np.sort(np.abs(np.asarray(s, dtype=float)))[::-1]
    if s.size == 0 or s[0] == 0.0:
        return 0
    mode, tol = conv
    if mode == "rel":
        return int(np.count_nonzero(s > tol * s[0]))
    if mode == "weight":
        w = s**2 / np.sum(s**2)
        tail = np.cumsum(w[::-1])[::-1]  # tail[k] = sum_{i >= k} w_i
        # keep k values: discarded = tail[k] (0 if k == len)
        keep = int(np.count_nonzero(tail > tol))
        return max(keep, 1)
    raise ValueError(f"unknown counting mode {mode!r}")


def rank_curve(svals: list[np.ndarray], chi_max: int, conv: tuple[str, float] = PRIMARY) -> np.ndarray:
    """r(l) = chi_cut(l) / chi_max for a list of central-bond singular-value vectors."""
    return np.array([count_rank(s, conv) for s in svals], dtype=float) / chi_max
