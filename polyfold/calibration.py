"""置信度校准：把过度自信的 σ 拉回名义覆盖率。

用分裂 conformal 的思路：在留出的校准集上统计标准化残差 r=|y-μ|/σ 的分位数，
得到缩放因子 q，使 μ±q·σ 的覆盖率在统计上等于名义水平。
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def conformal_quantile(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray, level: float) -> float:
    r = np.abs(y - mu) / np.clip(sigma, 1e-8, None)
    n = len(r)
    if n == 0:
        return 1.0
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
        out[task] = {f"q{int(round(l * 100))}": conformal_quantile(y[task], mu[task], sigma[task], l) for l in levels}
    return out
