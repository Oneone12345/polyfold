"""Confidence calibration: pull an over-confident sigma back to nominal coverage.

Split-conformal style: on a held-out calibration set, take the quantile of the
standardised residual r = |y - mu| / sigma. The resulting scale factor q makes
``mu +/- q * sigma`` cover the nominal fraction in finite samples.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def conformal_quantile(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, level: float) -> float:
    r = np.abs(y - mu) / np.clip(sigma, 1e-8, None)
    n = len(r)
    if n == 0:
        return 1.0
    # finite-sample correction: ceil((n + 1) * level) / n, capped at 1
    q_level = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(r, q_level, method="higher"))


def coverage(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, q: float, level: float) -> float:
    return float(np.mean(np.abs(y - mu) <= q * sigma))


def calibrate_all(
    y: Dict[str, np.ndarray],
    mu: Dict[str, np.ndarray],
    sigma: Dict[str, np.ndarray],
    levels: tuple = (0.68, 0.95),
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for task in y:
        out[task] = {
            f"q{int(round(l * 100))}": conformal_quantile(y[task], mu[task], sigma[task], l)
            for l in levels
        }
    return out
