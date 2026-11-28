"""Frequency-domain directed connectivity measures derived from an MVAR model.

Conventions: arrays returned by :func:`directed_measure` have shape
``(n_freqs, n_targets, n_sources)``, i.e. element ``[f, i, j]`` is the flow ``j -> i``
(the natural layout of the transfer matrix ``H``).

Measures
--------
- ``"dtf"``   : normalised DTF (Kaminski & Blinowska, 1991)
                ``|H_ij(f)|^2 / sum_m |H_im(f)|^2``; inflows to each target sum to 1 at
                every frequency.
- ``"ffdtf"`` : full-frequency DTF (Korzeniewska et al., 2003)
                ``|H_ij(f)|^2 / sum_f sum_m |H_im(f)|^2`` (normalised over the computed
                frequency grid, so values are comparable across frequencies).
- ``"ddtf"``  : direct DTF (Korzeniewska et al., 2003) ``ffDTF_ij(f) * PC_ij(f)``,
                where PC is the partial coherence; suppresses indirect (cascade) flows.

With ``squared=False`` (default, as in ``example/utils.py``) the square root of the
measures above is returned.
"""

from __future__ import annotations

import numpy as np

MEASURES = ("dtf", "ffdtf", "ddtf")

# Matrices larger than this are inverted by 2x2 block (Schur complement) recursion.
# Some OpenBLAS builds (e.g. 0.3.28 on AMD Zen, Windows) have a ~100x slowdown in LU
# factorisation above ~64x64, while matrix products stay fast; block inversion only
# factorises small blocks and does the rest with products.
_BLOCK_INV_SIZE = 64


def _block_inv(M):
    n = M.shape[-1]
    if n <= _BLOCK_INV_SIZE:
        return np.linalg.inv(M)
    k = n // 2
    P, Q = M[..., :k, :k], M[..., :k, k:]
    R, S = M[..., k:, :k], M[..., k:, k:]
    Pi = _block_inv(P)
    PiQ = Pi @ Q
    RPi = R @ Pi
    Ti = _block_inv(S - R @ PiQ)
    out = np.empty_like(M)
    out[..., k:, k:] = Ti
    out[..., :k, k:] = -PiQ @ Ti
    out[..., k:, :k] = -Ti @ RPi
    out[..., :k, :k] = Pi - out[..., :k, k:] @ RPi
    return out


def batched_inv(M, rtol=1e-8):
    """Inverse of a stack of square matrices, robust to slow LAPACK builds.

    Uses block inversion and verifies the residual ``|M X - I|``; falls back to
    ``np.linalg.inv`` (LU with pivoting) for any matrix where it is not accurate.
    """
    n = M.shape[-1]
    if n <= _BLOCK_INV_SIZE:
        return np.linalg.inv(M)
    with np.errstate(all="ignore"):
        try:
            X = _block_inv(M)
        except np.linalg.LinAlgError:
            return np.linalg.inv(M)
        resid = np.abs(M @ X - np.eye(n)).max(axis=(-2, -1))
    bad = ~(resid < rtol)
    if np.any(bad):
        X[bad] = np.linalg.inv(M[bad])
    return X


def transfer_function(A: np.ndarray, freqs, sfreq: float):
    """Spectral matrices of an MVAR model.

    Parameters
    ----------
    A : array, shape (order, n, n)
    freqs : array, shape (n_freqs,)  (Hz)
    sfreq : float

    Returns
    -------
    H : array, shape (n_freqs, n, n), complex
        Transfer matrix ``H(f) = A(f)^-1``.
    Af : array, shape (n_freqs, n, n), complex
        ``A(f) = I - sum_k A_k exp(-i 2 pi f k / sfreq)``.
    """
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    p, n, _ = A.shape
    lags = np.arange(1, p + 1)
    z = np.exp(-2j * np.pi * np.outer(freqs, lags) / sfreq)  # (n_freqs, p)
    Af = np.eye(n)[None] - (z @ A.reshape(p, n * n)).reshape(len(freqs), n, n)
    H = batched_inv(Af)
    return H, Af


def partial_coherence(Af: np.ndarray, Sigma: np.ndarray, rcond: float = 1e-10):
    """Squared partial coherence ``|M_ij|^2 / (M_ii M_jj)`` with ``M = S^-1 = A^H Sigma^-1 A``.

    ``Sigma`` is inverted with a pseudo-inverse, so rank-deficient data do not crash
    (but partial coherence is then only defined on the data subspace).
    """
    Si = np.linalg.pinv(Sigma, rcond=rcond, hermitian=True)
    M = np.conj(np.swapaxes(Af, 1, 2)) @ Si @ Af
    d = np.real(np.einsum("fii->fi", M))
    d = np.where(d > 0, d, np.finfo(float).tiny)
    return np.abs(M) ** 2 / (d[:, :, None] * d[:, None, :])


def directed_measure(A: np.ndarray, Sigma: np.ndarray, freqs, sfreq: float,
                     measure: str = "dtf", squared: bool = False,
                     zero_diagonal: bool = True):
    """Compute a DTF-family measure for one MVAR model.

    Returns an array of shape ``(n_freqs, n_targets, n_sources)``.
    """
    measure = measure.lower()
    if measure not in MEASURES:
        raise ValueError(f"measure must be one of {MEASURES}, got {measure!r}")

    H, Af = transfer_function(A, freqs, sfreq)
    P = np.abs(H) ** 2  # (f, target, source)

    if measure == "dtf":
        V = P / P.sum(axis=2, keepdims=True)
    else:
        V = P / P.sum(axis=(0, 2), keepdims=True)  # ffDTF
        if measure == "ddtf":
            V = V * partial_coherence(Af, Sigma)

    if not squared:
        V = np.sqrt(V)
    if zero_diagonal:
        n = V.shape[1]
        V[:, np.arange(n), np.arange(n)] = 0.0
    return V
