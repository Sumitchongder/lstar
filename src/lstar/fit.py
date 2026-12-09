"""Logistic law for the central-bond Schmidt rank (Watanabe et al., arXiv:2605.30141, Eqs. 16-17).

    r(l) = chi_cut(l) / chi_max = 1 / (1 + (1/r0 - 1) exp(-gamma l)),   L* = ln(1/r0 - 1) / gamma.

``fit_logistic`` fits (r0, gamma) by least squares; ``fit_logistic3`` frees the plateau A (r -> A at large l),
used to test whether the plateau is chi_max (A = 1) as the two-parameter law assumes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit


@dataclass
class LogisticFit:
    r0: float
    gamma: float
    plateau: float
    l_star: float
    r2: float
    rmse: float
    n_points: int


def _logistic(l, r0, gamma):
    return 1.0 / (1.0 + (1.0 / r0 - 1.0) * np.exp(-gamma * l))


def _logistic3(l, r0, gamma, A):
    return A / (1.0 + (A / r0 - 1.0) * np.exp(-gamma * l))


def _quality(y, yhat):
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return (1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")), float(np.sqrt(ss_res / len(y)))


def fit_logistic(ratio: np.ndarray) -> LogisticFit:
    y = np.asarray(ratio, dtype=float)
    l = np.arange(len(y), dtype=float)
    r0_guess = min(max(y[0], 1e-6), 0.99)
    k_half = int(np.argmax(y >= 0.5)) if np.any(y >= 0.5) else len(y)
    g_guess = max(np.log(1 / r0_guess - 1) / max(k_half, 1), 1e-3)
    (r0, g), _ = curve_fit(_logistic, l, y, p0=[r0_guess, g_guess], bounds=([1e-12, 1e-6], [1 - 1e-9, 50.0]), maxfev=20000)
    r2, rmse = _quality(y, _logistic(l, r0, g))
    return LogisticFit(r0=float(r0), gamma=float(g), plateau=1.0, l_star=float(np.log(1 / r0 - 1) / g), r2=r2, rmse=rmse, n_points=len(y))


def fit_logistic3(ratio: np.ndarray) -> LogisticFit:
    y = np.asarray(ratio, dtype=float)
    l = np.arange(len(y), dtype=float)
    base = fit_logistic(y)
    (r0, g, A), _ = curve_fit(_logistic3, l, y, p0=[base.r0, base.gamma, 1.0], bounds=([1e-12, 1e-6, 1e-6], [1.0, 50.0, 1.0]), maxfev=20000)
    r2, rmse = _quality(y, _logistic3(l, r0, g, A))
    l_star = float(np.log(A / r0 - 1) / g) if A > r0 else float("nan")  # half of the plateau
    return LogisticFit(r0=float(r0), gamma=float(g), plateau=float(A), l_star=l_star, r2=r2, rmse=rmse, n_points=len(y))
