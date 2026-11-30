"""Baselines (Section III-G). Each returns scores (B, N), higher = more likely."""
from __future__ import annotations

import numpy as np

from .features import Residuals
from .network import DMA
from .zones import StepTest


def excess_drops(q: np.ndarray, q_nom: np.ndarray) -> np.ndarray:
    """(B, K-1) observed flow drop at each closure minus the drop expected without a leak."""
    return (q[:, :-1] - q[:, 1:]) - (q_nom[:-1] - q_nom[1:])[None]


def step_test(q: np.ndarray, q_nom: np.ndarray, st: StepTest, tau: float) -> np.ndarray:
    B = q.shape[0]
    if st.K == 1:
        return np.zeros((B, len(st.zone)))
    e = excess_drops(q, q_nom)
    zone = np.where(e.max(1) > tau, e.argmax(1), st.K - 1)
    return (st.zone[None, :] == zone[:, None]).astype(float)


def fit_tau(q: np.ndarray, q_nom: np.ndarray, st: StepTest, true_zone: np.ndarray) -> float:
    if st.K == 1:
        return 0.0
    e = excess_drops(q, q_nom)
    best, best_acc = 0.0, -1.0
    for tau in np.quantile(e.max(1), np.linspace(0, 1, 201)):
        zone = np.where(e.max(1) > tau, e.argmax(1), st.K - 1)
        acc = (zone == true_zone).mean()
        if acc > best_acc:
            best, best_acc = float(tau), acc
    return best


def pressure_drop(r: Residuals, dma: DMA, dist: np.ndarray) -> np.ndarray:
    """Junctions ranked by distance to the sensor with the largest drop at t=0."""
    s = r.p[:, 0, :].argmin(1)
    return -dist[dma.sensor_idx[s]]


def _vec(rp, rq, w_p, w_q, active):
    B = rp.shape[0]
    return np.concatenate([(rp * w_p)[:, active], rq * w_q], axis=1).reshape(B, -1)


def correlation(r: Residuals, sig_p: np.ndarray, sig_q: np.ndarray, nominal: dict,
                w_p: float, w_q: float) -> np.ndarray:
    """Correlation between the measured residuals and the residuals simulated for a
    leak at each junction. ``w_p`` and ``w_q`` put pressures (m) and flows (L/s)
    on a comparable scale (inverse of their noise levels)."""
    active = r.active
    sp = np.where(active[None], sig_p - nominal["p"][None], 0.0)
    sq = sig_q - nominal["q"][None]
    S = _vec(sp, sq, w_p, w_q, active)
    X = _vec(r.p, r.q, w_p, w_q, active)
    S = S - S.mean(1, keepdims=True)
    X = X - X.mean(1, keepdims=True)
    S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-12
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X @ S.T
