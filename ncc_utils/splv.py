"""Sliding-window Phase Locking Value — SPLV (and global PLV with ``window=None``).

For every frequency bin, the instantaneous phase of each channel is obtained with a
complex Morlet wavelet centred on that frequency; the phase locking between channels
``i`` and ``j`` in a window is

    PLV_ij = | < exp(i (phi_i - phi_j)) > |

where ``< . >`` averages over all trials and all samples inside the window (trials are
pooled, as in the ensemble SDTF). ``window=None`` gives one window over the whole analysis
range: the *global* PLV of each frequency bin.

Measures
--------
- ``"plv"``   : phase locking value (Lachaux et al., 1999).
- ``"iplv"``  : |imaginary part| of the complex PLV; insensitive to zero-lag coupling,
                hence to volume conduction / common reference (Nolte et al., 2004 idea).
- ``"ciplv"`` : corrected imaginary PLV, ``|Im| / sqrt(1 - Re^2)`` (Bruña et al., 2018).

All three are symmetric (``values[w, i, j, f] == values[w, j, i, f]``); the result uses the
same layout and tools as SDTF (``res.values[w, s, t, f]``, ``res.matrix``, ``res.pair``,
``res.sel``, ``save``/``load``...).

Quick use
---------
>>> from ncc_utils import splv
>>> res = splv(epochs)                     # sliding PLV, 129 x 129, 1..29 Hz
>>> glob = splv(epochs, window=None)       # global PLV (one window)
"""

from __future__ import annotations

import os
import threading
import time as _time
import warnings
from math import gcd

import numpy as np
from scipy.signal import fftconvolve

from .connectivity import (DEFAULT_FREQS, DEFAULT_STEP, DEFAULT_WINDOW, ConnectivityResult,
                           _human_bytes, _resolve_channels, _resolve_freqs, _run_windows,
                           load_data, resample_data)

MEASURES = ("plv", "iplv", "ciplv")
N_SIGMA = 5            # Morlet wavelets are truncated at +-5 standard deviations
MIN_CYCLES = 3.0       # n_cycles="auto" -> max(MIN_CYCLES, f / 2)
_MAX_BLOCKS = 1024     # above this many blocks, window sums are computed directly


# --------------------------------------------------------------------------------------
# Phase extraction and phase-synchrony measures
# --------------------------------------------------------------------------------------

def resolve_n_cycles(n_cycles, freqs):
    """Number of wavelet cycles per frequency. ``"auto"``/None -> ``max(3, f / 2)``."""
    freqs = np.atleast_1d(np.asarray(freqs, float))
    if n_cycles is None or (isinstance(n_cycles, str) and n_cycles == "auto"):
        return np.maximum(MIN_CYCLES, freqs / 2.0)
    return np.broadcast_to(np.asarray(n_cycles, float), freqs.shape).astype(float)


def morlet(freq: float, sfreq: float, n_cycles: float, n_sigma: float = N_SIGMA):
    """Complex Morlet wavelet (odd length, centred), as complex64.

    Temporal s.d. ``sigma_t = n_cycles / (2 pi f)``; spectral s.d. ``sigma_f = f / n_cycles``.
    """
    sigma_t = n_cycles / (2 * np.pi * freq)
    half = int(np.ceil(n_sigma * sigma_t * sfreq))
    t = np.arange(-half, half + 1) / sfreq
    w = np.exp(2j * np.pi * freq * t) * np.exp(-t ** 2 / (2 * sigma_t ** 2))
    return (w / np.abs(w).sum()).astype(np.complex64)


def phase_sync(M, measure="plv"):
    """Phase-synchrony measure from the complex mean phase-difference matrix ``M``."""
    if measure == "plv":
        return np.abs(M)
    if measure == "iplv":
        return np.abs(M.imag)
    if measure == "ciplv":
        return np.abs(M.imag) / np.sqrt(np.clip(1.0 - M.real ** 2, 1e-12, None))
    raise ValueError(f"measure must be one of {MEASURES}, got {measure!r}")


# --------------------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------------------

class SPLVResult(ConnectivityResult):
    """Time-frequency phase locking (see :class:`ncc_utils.connectivity.ConnectivityResult`).

    ``values[w, i, j, f]`` = phase locking between ``sources[i]`` and ``targets[j]``;
    symmetric, so ``outflow`` == ``inflow`` == :meth:`strength`.
    """

    directed = False

    def strength(self, fmin=None, fmax=None, band=None) -> np.ndarray:
        """Node strength over time (sum of PLV with all other channels): (n_windows, n_sources)."""
        return self.outflow(fmin, fmax, band)

    def spectrum(self, source, target, time=None) -> np.ndarray:
        """PLV of one pair across frequencies: at the window nearest ``time``, or averaged
        over windows if ``time=None`` (for a global result there is a single window)."""
        tf = self.pair(source, target)
        return tf.mean(axis=0) if time is None else tf[self.time_index(time)]


# --------------------------------------------------------------------------------------
# Estimator
# --------------------------------------------------------------------------------------

class SPLV:
    """Sliding-window (or global) phase locking value estimator.

    Parameters
    ----------
    data : mne.Epochs | mne.io.Raw | mne.Evoked | ndarray
        ndarray shapes: (n_trials, n_channels, n_times), (n_channels, n_times) or (n_times,).
    sfreq : float
        Sampling frequency; required for numpy input.
    ch_names : list of str, optional
        Channel names for numpy input.
    picks : list of str/int, optional
        Channels to use (default: all). Unlike SDTF, PLV is pairwise, so picking channels
        does not change the value of the remaining pairs.
    window : float or None
        Window length in seconds (default 0.5 s, as SDTF). ``None`` = one window over the
        whole analysis range (global PLV).
    step : float
        Window step in seconds (default 0.05 s). ``1/step`` is the output sampling rate.
    tmin, tmax : float, optional
        Analysis range (seconds): windows are placed inside it. Phases are always extracted
        on the full data, so data outside the range still serves as wavelet context (use it
        to keep low-frequency edge effects out, see :meth:`edge_free_range`).
    resample_sfreq : float, optional
        Resample the data first (fewer samples -> faster, less memory).
    demean : {"auto", "ensemble", "channel", None}
        "ensemble": subtract the across-trial mean (ERP) at each time point, so the PLV
        reflects induced (not stimulus-locked) synchrony, as in SDTF. "channel": subtract
        each trial-channel mean. "auto" = "ensemble" with several trials, else "channel".
    tstart : float, optional
        Time of the first sample for numpy input (default 0).
    verbose : bool
        Emit warnings (single channel / single trial).
    """

    def __init__(self, data, sfreq=None, *, ch_names=None, picks=None, window=DEFAULT_WINDOW,
                 step=DEFAULT_STEP, tmin=None, tmax=None, resample_sfreq=None, demean="auto",
                 tstart=None, verbose=True):
        X, sfreq, names, t0 = load_data(data, sfreq, ch_names, picks)
        if tstart is not None:
            t0 = float(tstart)
        X, sfreq = resample_data(X, sfreq, resample_sfreq)
        n_tr, n_ch, n_t = X.shape
        times = t0 + np.arange(n_t) / sfreq

        if demean == "auto":
            demean = "ensemble" if n_tr > 1 else "channel"
        if demean == "ensemble":
            if n_tr > 1:
                X = X - X.mean(axis=0, keepdims=True)
            else:
                warnings.warn("demean='ensemble' needs several trials; using 'channel'")
                demean = "channel"
        if demean == "channel":
            X = X - X.mean(axis=2, keepdims=True)
        elif demean not in ("ensemble", None):
            raise ValueError(f"Unknown demean={demean!r}")

        # analysis range (windows live inside it; phases use all the data)
        i0 = 0 if tmin is None else int(np.searchsorted(times, tmin - 0.5 / sfreq))
        i1 = n_t if tmax is None else int(np.searchsorted(times, tmax + 0.5 / sfreq, "right"))
        n_a = i1 - i0
        if n_a <= 0:
            raise ValueError(f"Empty analysis range [{tmin}, {tmax}]")
        win = n_a if window is None else int(round(window * sfreq))
        if not 1 <= win <= n_a:
            raise ValueError(f"window ({win} samples) must be within 1..{n_a} samples")
        step_s = n_a if window is None else max(1, int(round((window if step is None else step) * sfreq)))
        starts = i0 + np.arange(0, n_a - win + 1, step_s)

        self.data = np.ascontiguousarray(X, dtype=np.float32)  # phase only: float32 is plenty
        self.sfreq = float(sfreq)
        self.ch_names = list(names)
        self.demean = demean
        self.data_times = times
        self.window_samples = int(win)
        self.step_samples = int(step_s)
        self.window_starts = starts
        self.times = t0 + (starts + (win - 1) / 2) / sfreq
        self.params = dict(window=win / sfreq, step=step_s / sfreq, sfreq=self.sfreq,
                           demean=demean, n_trials=n_tr, n_channels=n_ch,
                           tmin=float(times[i0]), tmax=float(times[i1 - 1]),
                           global_plv=window is None, method="morlet")
        if verbose:
            if n_ch == 1:
                warnings.warn("Single channel: PLV needs at least two channels.")
            if n_tr == 1:
                warnings.warn("Single trial: PLV is averaged over the window samples only; "
                              "short windows (few cycles) give strongly biased values.")

    # ---- sizes ----
    @property
    def n_windows(self) -> int:
        return len(self.window_starts)

    def nearest_window(self, time: float) -> int:
        return int(np.argmin(np.abs(self.times - time)))

    def estimate_memory(self, freqs=None, bands=None, sources=None, targets=None,
                        dtype=np.float32, n_jobs=4, max_buffer=2**30) -> dict:
        """Output size of :meth:`compute` and approximate peak working memory (RAM)."""
        from .connectivity import _n_workers
        grid, names, _, _ = _resolve_freqs(freqs, bands, self.sfreq)
        n_f = len(names) if names else len(grid)
        n_s = len(_resolve_channels(sources, self.ch_names))
        n_t = len(_resolve_channels(targets, self.ch_names))
        shape = (self.n_windows, n_s, n_t, n_f)
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        n_tr, n_ch, n_samp = self.data.shape
        # per worker: complex64 wavelet output + phasors + reordered copy, + window sums
        per_worker = 3 * n_tr * n_ch * n_samp * 8 + 2 * self.n_windows * n_ch * n_ch * 16
        work = min(_n_workers(n_jobs), len(grid)) * per_worker
        work += nbytes if nbytes <= max_buffer else 0            # in-RAM output buffer
        if names:
            work += 2 * nbytes                                   # band accumulator (float64)
        return dict(shape=shape, bytes=nbytes, human=_human_bytes(nbytes),
                    working_bytes=work, working_human=_human_bytes(work))

    def edge_free_range(self, freqs=None, n_cycles="auto", n_sigma=3.0):
        """(tmin, tmax) where the wavelets of all ``freqs`` stay within the data (±n_sigma s.d.)."""
        grid = DEFAULT_FREQS if freqs is None else np.atleast_1d(np.asarray(freqs, float))
        sig = resolve_n_cycles(n_cycles, grid) / (2 * np.pi * grid)
        half = float(np.max(n_sigma * sig))
        lo, hi = self.data_times[0] + half, self.data_times[-1] - half
        if lo >= hi:
            raise ValueError("No edge-free range: wavelets longer than the data")
        return lo, hi

    # ---- core ----
    def _phasors(self, freq, n_cyc, a, b):
        """Unit phasors exp(i phi) of all trials/channels for samples [a, b): (n_tr, n_ch, b - a)."""
        w = morlet(freq, self.sfreq, n_cyc)
        pad = len(w) // 2
        lo, hi = max(0, a - pad), min(self.data.shape[-1], b + pad)
        z = fftconvolve(self.data[..., lo:hi], w[None, None, :], mode="same", axes=-1)
        z = z[..., a - lo:b - lo]
        mag = np.abs(z)
        return np.where(mag > 0, z / np.where(mag > 0, mag, 1), 0).astype(np.complex64)

    def _window_sums(self, U, starts_rel, win):
        """Sum over trials and window samples of u_i conj(u_j) for every window.

        Uses block Gram matrices + cumulative sums (cost independent of the overlap).
        Returns complex128 (n_windows, n_ch, n_ch).
        """
        n_tr, n_ch, L = U.shape
        g = win if len(starts_rel) == 1 else gcd(win, int(starts_rel[1] - starts_rel[0]))
        n_blocks = (int(starts_rel[-1]) + win) // g
        if n_blocks <= _MAX_BLOCKS:
            Ub = U[..., :n_blocks * g].reshape(n_tr, n_ch, n_blocks, g)
            Ub = np.ascontiguousarray(Ub.transpose(2, 1, 0, 3)).reshape(n_blocks, n_ch, n_tr * g)
            G = Ub @ np.conj(Ub.transpose(0, 2, 1))                  # (n_blocks, n_ch, n_ch)
            C = np.zeros((n_blocks + 1, n_ch, n_ch), np.complex128)
            np.cumsum(G, axis=0, dtype=np.complex128, out=C[1:])
            return C[(starts_rel + win) // g] - C[starts_rel // g]
        S = np.empty((len(starts_rel), n_ch, n_ch), np.complex128)
        for k, s in enumerate(starts_rel):
            Uw = np.ascontiguousarray(U[..., s:s + win].transpose(1, 0, 2)).reshape(n_ch, -1)
            S[k] = Uw @ np.conj(Uw.T)
        return S

    def _freq_values(self, freq, n_cyc, measure, si, ti, zero_diagonal, windows=None):
        """(n_windows, n_sources, n_targets) values of one frequency bin."""
        starts = self.window_starts if windows is None else self.window_starts[windows]
        a, b = int(starts[0]), int(starts[-1]) + self.window_samples
        U = self._phasors(freq, n_cyc, a, b)
        S = self._window_sums(U, starts - a, self.window_samples)
        M = S / (self.data.shape[0] * self.window_samples)
        V = phase_sync(M, measure)
        if zero_diagonal:
            n = V.shape[1]
            V[:, np.arange(n), np.arange(n)] = 0.0
        return V[:, si][:, :, ti]

    # ---- connectivity ----
    def at(self, time: float, freqs=None, *, n_cycles="auto", measure="plv", sources=None,
           targets=None, zero_diagonal=True):
        """On-demand PLV at the window nearest to ``time``: (n_sources, n_targets, n_freqs)."""
        grid = DEFAULT_FREQS if freqs is None else np.atleast_1d(np.asarray(freqs, float))
        cyc = resolve_n_cycles(n_cycles, grid)
        si = _resolve_channels(sources, self.ch_names, "source")
        ti = _resolve_channels(targets, self.ch_names, "target")
        w = [self.nearest_window(time)]
        return np.stack([self._freq_values(f, c, measure, si, ti, zero_diagonal, w)[0]
                         for f, c in zip(grid, cyc)], axis=-1)

    def compute(self, freqs=None, *, bands=None, n_cycles="auto", measure="plv", sources=None,
                targets=None, zero_diagonal=True, dtype=np.float32, out_path=None,
                progress=False, n_jobs=4, max_buffer=2**30) -> SPLVResult:
        """Precompute the PLV for all windows and frequencies.

        Parameters
        ----------
        freqs : array, optional
            Centre frequencies of the bins (Hz). Default 1..29 Hz (as SDTF).
        bands : dict {name: (fmin, fmax)} or (fmin, fmax), optional
            Average the per-bin PLV within bands (frequency axis becomes the bands).
        n_cycles : "auto" | float | array
            Morlet cycles per frequency. "auto" = max(3, f/2): temporal s.d.
            ``n_cycles / (2 pi f)`` (0.48 s at 1 Hz, 0.08 s at 29 Hz), spectral s.d.
            ``f / n_cycles`` (0.33 Hz at 1 Hz, 2 Hz above 6 Hz).
        measure : {"plv", "iplv", "ciplv"}
        sources, targets : list of names/indices, optional
            Only store these pairs.
        zero_diagonal : bool
            Set self-pairs (trivially PLV = 1) to 0, as in SDTF.
        dtype : numpy dtype
        out_path : str, optional
            Write into a memory-mapped ``<out_path>.npy`` (+ ``.json``).
        progress : bool
        n_jobs : int
            Frequencies processed in parallel threads (-1 = physical cores). Each worker holds
            a few copies of the data as complex numbers (see :meth:`estimate_memory`).
        max_buffer : int
            With ``out_path``, results up to this many bytes are built in RAM, saved with one
            sequential write and reopened memory-mapped. Writing frequency by frequency
            into a memory map is a strided write, ~3-4x slower (measured on an HDD).
            Larger results are written directly into the memory map.
        """
        if measure not in MEASURES:
            raise ValueError(f"measure must be one of {MEASURES}")
        grid, band_names, band_idx, centers = _resolve_freqs(freqs, bands, self.sfreq)
        cyc = resolve_n_cycles(n_cycles, grid)
        si = _resolve_channels(sources, self.ch_names, "source")
        ti = _resolve_channels(targets, self.ch_names, "target")
        n_f = len(band_names) if band_names else len(grid)
        shape = (self.n_windows, len(si), len(ti), n_f)
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        buffered = out_path is not None and nbytes <= max_buffer

        if out_path is not None:
            out_path = os.fspath(out_path)
            if out_path.endswith(".npy"):
                out_path = out_path[:-4]
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        if out_path is not None and not buffered:
            out = np.lib.format.open_memmap(out_path + ".npy", mode="w+", dtype=dtype, shape=shape)
        else:
            out = np.empty(shape, dtype=dtype)
        buf = out

        if band_names:
            members = [[b for b, ix in enumerate(band_idx) if k in ix] for k in range(len(grid))]
            acc = np.zeros(shape, np.float64)
            lock = threading.Lock()

        def one_freq(k):
            V = self._freq_values(grid[k], cyc[k], measure, si, ti, zero_diagonal)
            if band_names:
                with lock:
                    for b in members[k]:
                        acc[..., b] += V / len(band_idx[b])
            else:
                buf[..., k] = V

        t_start = _time.perf_counter()
        _run_windows(one_freq, len(grid), n_jobs, progress, desc="splv")
        if band_names:
            buf[...] = acc
        elapsed = _time.perf_counter() - t_start

        params = dict(self.params, measure=measure, zero_diagonal=zero_diagonal,
                      n_cycles=cyc, compute_seconds=elapsed)
        if band_names:
            params["bands"] = {n: [float(grid[ix].min()), float(grid[ix].max())]
                               for n, ix in zip(band_names, band_idx)}
            params["band_freqs"] = grid
        res = SPLVResult(values=out, times=np.asarray(self.times),
                         freqs=centers if band_names else np.asarray(grid),
                         sources=[self.ch_names[k] for k in si],
                         targets=[self.ch_names[k] for k in ti],
                         measure=measure, params=params, band_names=band_names)
        if out_path is not None:
            res.save(out_path)  # buffered: one sequential np.save; else flushes the memmap
            if buffered:        # release the RAM copy, keep a file-backed result
                res.values = np.load(out_path + ".npy", mmap_mode="r")
        return res


COMPUTE_KEYS = ("freqs", "bands", "n_cycles", "measure", "sources", "targets",
                "zero_diagonal", "dtype", "out_path", "progress", "n_jobs", "max_buffer")


def splv(data, sfreq=None, **kwargs) -> SPLVResult:
    """One-call SPLV: ``SPLV(data, sfreq, **model_kwargs).compute(**compute_kwargs)``.

    Keyword arguments are routed to :class:`SPLV` (picks, window, step, tmin, tmax,
    resample_sfreq, demean, ...) or to :meth:`SPLV.compute` (freqs, bands, n_cycles,
    measure, sources, targets, zero_diagonal, dtype, out_path, progress, n_jobs).
    ``window=None`` computes the global PLV.
    """
    compute_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in COMPUTE_KEYS}
    return SPLV(data, sfreq, **kwargs).compute(**compute_kw)
