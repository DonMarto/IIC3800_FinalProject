"""Multivariate autoregressive (MVAR) model fitting.

The model is

    x(t) = sum_{k=1..p} A_k x(t-k) + e(t),      cov(e) = Sigma

where ``A_k[i, j]`` is the influence of channel ``j`` (source) on channel ``i`` (target)
at lag ``k``. Coefficients are estimated by (ridge-regularised) least squares, pooling
all trials ("ensemble" estimation, as in the short-time DTF of Ding et al., 2000), so a
short window can be used as long as there are enough trials.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg


def lagged_design(segment: np.ndarray, order: int):
    """Build the regression problem ``Y ~ Z @ B`` for a segment.

    Parameters
    ----------
    segment : array, shape (n_trials, n_channels, n_times)
    order : int
        Model order ``p``.

    Returns
    -------
    Z : array, shape (n_trials * (n_times - p), p * n_channels)
        Lagged regressors; column ``(k - 1) * n_channels + j`` holds ``x_j(t - k)``.
    Y : array, shape (n_trials * (n_times - p), n_channels)
        Targets ``x(t)``.
    """
    n_tr, n_ch, n_t = segment.shape
    if n_t <= order:
        raise ValueError(f"Segment of {n_t} samples is too short for order {order}.")
    T = n_t - order
    sw = sliding_window_view(segment, order + 1, axis=2)  # (n_tr, n_ch, T, p + 1)
    Y = sw[..., order].transpose(0, 2, 1).reshape(n_tr * T, n_ch)
    Z = sw[..., order - 1::-1]  # lags 1..p -> (n_tr, n_ch, T, p)
    Z = Z.transpose(0, 2, 3, 1).reshape(n_tr * T, order * n_ch)
    return Z, Y


def fit_mvar(segment: np.ndarray, order: int, ridge: float = 1e-6):
    """Fit an MVAR model to a (multi-trial) segment.

    Parameters
    ----------
    segment : array, shape (n_trials, n_channels, n_times)
        Data (float64 recommended). Trials are pooled: they share the same coefficients.
    order : int
        Model order ``p``.
    ridge : float
        Relative ridge (Tikhonov) regularisation: ``lambda = ridge * trace(Z'Z) / n_params``.
        A small value keeps the problem solvable when the data are rank deficient
        (average reference, ICA-cleaned data) or when there are few samples per parameter.

    Returns
    -------
    A : array, shape (order, n_channels, n_channels)
        ``A[k - 1, i, j]`` = effect of ``x_j(t - k)`` on ``x_i(t)``.
    Sigma : array, shape (n_channels, n_channels)
        Residual (innovation) covariance (maximum-likelihood normalisation).
    """
    segment = np.asarray(segment, dtype=np.float64)
    n_ch = segment.shape[1]
    Z, Y = lagged_design(segment, order)
    N, K = Z.shape

    G = Z.T @ Z
    C = Z.T @ Y
    if ridge > 0:
        lam = ridge * np.trace(G) / K
        G[np.diag_indices_from(G)] += lam
    try:
        B = linalg.cho_solve(linalg.cho_factor(G, check_finite=False), C, check_finite=False)
    except linalg.LinAlgError:
        B = linalg.lstsq(G, C, check_finite=False)[0]

    E = Y - Z @ B
    Sigma = (E.T @ E) / N
    A = B.reshape(order, n_ch, n_ch).transpose(0, 2, 1)
    return A, Sigma


def is_stable(A: np.ndarray) -> bool:
    """Check stationarity: all eigenvalues of the companion matrix inside the unit circle."""
    return spectral_radius(A) < 1.0


def spectral_radius(A: np.ndarray) -> float:
    """Largest eigenvalue modulus of the companion matrix of ``A`` (shape (p, n, n))."""
    p, n, _ = A.shape
    comp = np.zeros((n * p, n * p))
    comp[:n, :] = np.concatenate(list(A), axis=1)
    if p > 1:
        comp[n:, :-n] = np.eye(n * (p - 1))
    return float(np.max(np.abs(np.linalg.eigvals(comp))))


def information_criteria(segment: np.ndarray, orders, ridge: float = 1e-6):
    """AIC / BIC of pooled MVAR fits for several orders.

    Returns a dict ``{"order": [...], "aic": [...], "bic": [...]}``. The log-determinant
    of Sigma is ``-inf`` if the data are rank deficient; in that case use a channel
    subset to select the order.
    """
    segment = np.asarray(segment, dtype=np.float64)
    n_tr, n_ch, n_t = segment.shape
    out = {"order": [], "aic": [], "bic": []}
    for p in orders:
        _, Sigma = fit_mvar(segment, p, ridge)
        N = n_tr * (n_t - p)
        sign, logdet = np.linalg.slogdet(Sigma)
        logdet = logdet if sign > 0 else -np.inf
        k = p * n_ch ** 2
        out["order"].append(p)
        out["aic"].append(logdet + 2 * k / N)
        out["bic"].append(logdet + np.log(N) * k / N)
    return out
