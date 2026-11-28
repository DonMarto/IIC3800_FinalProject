"""Short-time (sliding-window) Directed Transfer Function — SDTF.

An MVAR model is fitted in a window that slides along time; in each window the DTF-family
measure is computed for a set of frequencies, giving a time- and frequency-resolved
directed influence ``source -> target``.

When the input has several trials (epochs), all trials are pooled to fit one model per
window (ensemble SDTF, Ding et al. 2000; Kaminski et al. 2001). This is what makes short
windows possible: the number of samples per window is ``n_trials * (window - order)``.

Quick use
---------
>>> from ncc_utils import sdtf
>>> res = sdtf(epochs)                    # mne.Epochs -> SDTFResult
>>> res.values.shape                      # (n_windows, n_sources, n_targets, n_freqs)
>>> res.matrix(time=0.5, fmin=8, fmax=12) # (n_sources, n_targets) alpha matrix at 0.5 s

Accepted inputs: ``mne.Epochs``, ``mne.io.Raw``, ``mne.Evoked``, or numpy arrays of shape
``(n_trials, n_channels, n_times)``, ``(n_channels, n_times)`` (one epoch / continuous
EEG) or ``(n_times,)`` (one channel; the DTF is then trivially 1).

Output layout: ``values[w, s, t, f]`` = flow from source ``s`` to target ``t`` at
window ``w`` and frequency (or band) ``f``.
"""

from __future__ import annotations

import json
import os
import time as _time
import warnings

import numpy as np

from .connectivity import (DEFAULT_FREQS, DEFAULT_STEP, DEFAULT_WINDOW,  # noqa: F401 (re-exported)
                           ConnectivityResult, _human_bytes, _is_mne, _jsonable, _n_workers,
                           _progress, _resolve_channels, _resolve_freqs, _run_windows,
                           load_data, resample_data)
from .mvar import fit_mvar
from .spectral import MEASURES, directed_measure

DEFAULT_ORDER = 5                     # as in example/utils.py


class SDTFResult(ConnectivityResult):
    """Time-frequency directed connectivity (see :class:`ncc_utils.connectivity.ConnectivityResult`).

    ``values[w, s, t, f]`` = flow ``sources[s] -> targets[t]`` at window ``w`` and
    frequency (or band) ``f``.
    """


# --------------------------------------------------------------------------------------
# Estimator
# --------------------------------------------------------------------------------------

class SDTF:
    """Sliding-window MVAR estimator producing SDTF / ffDTF / dDTF over time.

    Parameters
    ----------
    data : mne.Epochs | mne.io.Raw | mne.Evoked | ndarray
        ndarray shapes: (n_trials, n_channels, n_times), (n_channels, n_times) or (n_times,).
    sfreq : float
        Sampling frequency; required for numpy input.
    ch_names : list of str, optional
        Channel names for numpy input.
    picks : list of str/int, optional
        Channels to include in the MVAR model (default: all). Note: the model is fitted on
        these channels only, which changes the result (DTF is relative to the model).
        To keep the full model but only *store* some flows use ``sources``/``targets`` in
        :meth:`compute`.
    order : int
        MVAR model order (default 5, as in the example).
    window : float or None
        Window length in seconds (default 0.5 s). ``None`` = one window over all the data
        (static DTF, like the example).
    step : float
        Window step in seconds (default 0.05 s). This sets the time resolution of the output.
    tmin, tmax : float, optional
        Crop the data (seconds, in the time base of the input) before estimating.
    resample_sfreq : float, optional
        Resample the data first (anti-aliased polyphase). Lower rate -> fewer windows for
        the same step, fewer samples per window, and a longer history for the same order.
    demean : {"auto", "ensemble", "channel", "window", None}
        "ensemble": subtract the across-trial mean at each time point (removes the evoked
        response, recommended for ensemble SDTF). "channel": subtract each trial-channel
        mean. "window": subtract the mean inside each window. "auto" = "ensemble" when
        there are several trials, else "window".
    standardize : bool
        Divide each channel by its standard deviation (DTF is scale dependent).
    ridge : float
        Relative ridge regularisation of the least-squares fit (see :func:`fit_mvar`).
    tstart : float, optional
        Time of the first sample (numpy input; default 0). For MNE input it is taken
        from the object.
    verbose : bool
        Emit warnings about data rank / samples per parameter.
    """

    def __init__(self, data, sfreq=None, *, ch_names=None, picks=None, order=DEFAULT_ORDER,
                 window=DEFAULT_WINDOW, step=DEFAULT_STEP, tmin=None, tmax=None,
                 resample_sfreq=None, demean="auto", standardize=True, ridge=1e-6,
                 tstart=None, verbose=True):
        X, sfreq, names, t0 = self._load(data, sfreq, ch_names, picks)
        if tstart is not None:
            t0 = float(tstart)

        X, sfreq = resample_data(X, sfreq, resample_sfreq)

        times = t0 + np.arange(X.shape[-1]) / sfreq
        if tmin is not None or tmax is not None:
            mask = np.ones(times.size, bool)
            if tmin is not None:
                mask &= times >= tmin - 0.5 / sfreq
            if tmax is not None:
                mask &= times <= tmax + 0.5 / sfreq
            X, times = X[..., mask], times[mask]

        n_tr, n_ch, n_t = X.shape
        if demean == "auto":
            demean = "ensemble" if n_tr > 1 else "window"
        if demean == "ensemble":
            if n_tr > 1:
                X = X - X.mean(axis=0, keepdims=True)
            else:
                warnings.warn("demean='ensemble' needs several trials; using 'channel'")
                demean = "channel"
        if demean == "channel":
            X = X - X.mean(axis=2, keepdims=True)
        elif demean not in ("ensemble", "window", None):
            raise ValueError(f"Unknown demean={demean!r}")
        if standardize:
            sd = X.transpose(1, 0, 2).reshape(n_ch, -1).std(axis=1)
            X = X / np.where(sd > 0, sd, 1.0)[None, :, None]

        win = n_t if window is None else int(round(window * sfreq))
        if win > n_t:
            raise ValueError(f"window ({win} samples) longer than the data ({n_t} samples)")
        if win <= order:
            raise ValueError(f"window ({win} samples) must be longer than the order ({order})")
        if window is None:
            step_s = n_t  # single window
        else:
            step_s = max(1, int(round((window if step is None else step) * sfreq)))
        starts = np.arange(0, n_t - win + 1, step_s)

        self.data = np.ascontiguousarray(X, dtype=np.float64)
        self.sfreq = float(sfreq)
        self.ch_names = list(names)
        self.order = int(order)
        self.ridge = float(ridge)
        self.demean = demean
        self.window_samples = int(win)
        self.step_samples = int(step_s)
        self.window_starts = starts
        self.times = times[0] + (starts + (win - 1) / 2) / sfreq
        self.params = dict(order=self.order, window=win / sfreq, step=step_s / sfreq,
                           sfreq=self.sfreq, demean=demean, standardize=bool(standardize),
                           ridge=self.ridge, n_trials=n_tr, n_channels=n_ch,
                           tmin=float(times[0]), tmax=float(times[-1]))
        self.coefs_ = None
        self.sigmas_ = None
        self._cache = {}

        if verbose:
            self._diagnostics()

    # ---- input handling ----
    _load = staticmethod(load_data)

    def _diagnostics(self):
        n_tr, n_ch, _ = self.data.shape
        if n_ch == 1:
            warnings.warn("Single channel: the DTF is trivially 1 (no other channel can "
                          "influence it). To study one channel, fit the full model and use "
                          "sources=/targets= in compute().")
        n_obs = n_tr * (self.window_samples - self.order)
        n_par = n_ch * self.order
        if n_obs < 2 * n_par:
            warnings.warn(f"Only {n_obs} samples per window for {n_par} parameters per "
                          "equation: estimates rely heavily on the ridge penalty. Use more "
                          "trials, a longer window, a lower order or fewer channels.")
        if n_ch > 1:
            flat = self.data.transpose(1, 0, 2).reshape(n_ch, -1)
            ev = np.linalg.eigvalsh(np.cov(flat))
            rank = int(np.sum(ev > ev.max() * 1e-10))
            self.params["data_rank"] = rank
            if rank < n_ch:
                warnings.warn(f"Data rank {rank} < {n_ch} channels (average reference / ICA). "
                              "The MVAR is regularised by the ridge penalty; coefficients are "
                              "not unique, and 'ddtf' (partial coherence) is only approximate.")

    # ---- sizes ----
    @property
    def n_windows(self) -> int:
        return len(self.window_starts)

    def nearest_window(self, time: float) -> int:
        return int(np.argmin(np.abs(self.times - time)))

    def estimate_memory(self, freqs=None, bands=None, sources=None, targets=None,
                        dtype=np.float32) -> dict:
        """Size of the output of :meth:`compute` (and of the stored MVAR models)."""
        grid, names, _, _ = _resolve_freqs(freqs, bands, self.sfreq)
        n_f = len(names) if names else len(grid)
        n_s = len(_resolve_channels(sources, self.ch_names))
        n_t = len(_resolve_channels(targets, self.ch_names))
        shape = (self.n_windows, n_s, n_t, n_f)
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        n = len(self.ch_names)
        model_bytes = self.n_windows * (self.order + 1) * n * n * 8
        return dict(shape=shape, bytes=nbytes, human=_human_bytes(nbytes),
                    model_bytes=model_bytes, model_human=_human_bytes(model_bytes))

    # ---- model fitting ----
    def _fit_window(self, i):
        if self.data is None:
            raise RuntimeError("No data attached (model loaded from disk) and window not fitted")
        s = self.window_starts[i]
        seg = self.data[:, :, s:s + self.window_samples]
        if self.demean == "window":
            seg = seg - seg.mean(axis=2, keepdims=True)
        return fit_mvar(seg, self.order, self.ridge)

    def get_model(self, i: int, cache: bool = True):
        """MVAR ``(A, Sigma)`` of window ``i`` (fitted on demand and optionally cached)."""
        if self.coefs_ is not None:
            return self.coefs_[i], self.sigmas_[i]
        if i in self._cache:
            return self._cache[i]
        model = self._fit_window(i)
        if cache:
            self._cache[i] = model
        return model

    def fit(self, progress=False, n_jobs=-1):
        """Fit and store the MVAR model of every window.

        Stored models are ~``(order+1)/n_freqs`` the size of the connectivity output and
        allow computing any measure / frequency grid later (see :meth:`save_model`).
        """
        n = len(self.ch_names)
        coefs = np.empty((self.n_windows, self.order, n, n))
        sigmas = np.empty((self.n_windows, n, n))

        def one_window(i):
            coefs[i], sigmas[i] = self.get_model(i, cache=False)

        _run_windows(one_window, self.n_windows, n_jobs, progress)
        self.coefs_, self.sigmas_ = coefs, sigmas
        self._cache.clear()
        return self

    def save_model(self, path: str):
        """Save the fitted MVAR models (``.npz``) so connectivity can be computed later."""
        if self.coefs_ is None:
            self.fit()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, coefs=self.coefs_, sigmas=self.sigmas_, times=self.times,
                 ch_names=np.asarray(self.ch_names),
                 params=json.dumps(_jsonable(self.params)))

    @classmethod
    def load_model(cls, path: str) -> "SDTF":
        """Load models saved with :meth:`save_model` (no data attached)."""
        with np.load(path, allow_pickle=False) as z:
            obj = cls.__new__(cls)
            obj.coefs_, obj.sigmas_ = z["coefs"], z["sigmas"]
            obj.times = z["times"]
            obj.ch_names = list(z["ch_names"])
            obj.params = json.loads(str(z["params"]))
        obj.data = None
        obj.sfreq = obj.params["sfreq"]
        obj.order = obj.params["order"]
        obj.ridge = obj.params["ridge"]
        obj.demean = obj.params["demean"]
        obj.window_samples = int(round(obj.params["window"] * obj.sfreq))
        obj.step_samples = int(round(obj.params["step"] * obj.sfreq))
        obj.window_starts = np.arange(len(obj.times))
        obj._cache = {}
        return obj

    # ---- connectivity ----
    def connectivity_window(self, i, freqs=None, *, measure="dtf", sources=None, targets=None,
                            squared=False, zero_diagonal=True, cache=True):
        """Connectivity of window ``i``: array (n_sources, n_targets, n_freqs)."""
        grid = DEFAULT_FREQS if freqs is None else np.atleast_1d(np.asarray(freqs, float))
        A, Sigma = self.get_model(i, cache=cache)
        V = directed_measure(A, Sigma, grid, self.sfreq, measure, squared, zero_diagonal)
        si = _resolve_channels(sources, self.ch_names, "source")
        ti = _resolve_channels(targets, self.ch_names, "target")
        return V[:, ti][:, :, si].transpose(2, 1, 0)

    def at(self, time: float, freqs=None, **kwargs):
        """On-demand connectivity at the window nearest to ``time``: (n_sources, n_targets, n_freqs)."""
        return self.connectivity_window(self.nearest_window(time), freqs, **kwargs)

    def compute(self, freqs=None, *, bands=None, measure="dtf", sources=None, targets=None,
                squared=False, zero_diagonal=True, dtype=np.float32, out_path=None,
                progress=False, n_jobs=-1) -> SDTFResult:
        """Precompute connectivity for all windows.

        Parameters
        ----------
        freqs : array, optional
            Frequencies in Hz (default 1..29 Hz, as in the example).
        bands : dict {name: (fmin, fmax)} or (fmin, fmax), optional
            Average the measure within bands; the frequency axis of the output becomes
            the bands. Without ``freqs`` each band uses a 1 Hz grid.
        measure : {"dtf", "ffdtf", "ddtf"}
        sources, targets : list of names/indices, optional
            Only store these flows (the model always uses all ``picks`` channels).
        squared : bool
            Return squared measures (|H|^2 based). Default False (as in the example).
        zero_diagonal : bool
            Set self-flows to 0 (as in the example).
        dtype : numpy dtype
            Output dtype (float32 halves memory vs float64).
        out_path : str, optional
            If given, the output is written to a memory-mapped ``<out_path>.npy`` (+ ``.json``)
            instead of being held in RAM.
        progress : bool
            Show progress.
        n_jobs : int
            Windows processed in parallel threads (-1 = number of physical cores). BLAS is
            limited to one thread per worker while running in parallel.
        """
        if measure not in MEASURES:
            raise ValueError(f"measure must be one of {MEASURES}")
        grid, band_names, band_idx, centers = _resolve_freqs(freqs, bands, self.sfreq)
        si = _resolve_channels(sources, self.ch_names, "source")
        ti = _resolve_channels(targets, self.ch_names, "target")
        n_f = len(band_names) if band_names else len(grid)
        shape = (self.n_windows, len(si), len(ti), n_f)

        if out_path is not None:
            out_path = os.fspath(out_path)
            if out_path.endswith(".npy"):
                out_path = out_path[:-4]
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            out = np.lib.format.open_memmap(out_path + ".npy", mode="w+", dtype=dtype, shape=shape)
        else:
            out = np.empty(shape, dtype=dtype)

        def one_window(i):
            A, Sigma = self.get_model(i, cache=False)
            V = directed_measure(A, Sigma, grid, self.sfreq, measure, squared, zero_diagonal)
            V = V[:, ti][:, :, si].transpose(2, 1, 0)  # (source, target, freq)
            if band_names:
                V = np.stack([V[..., ix].mean(axis=-1) for ix in band_idx], axis=-1)
            out[i] = V

        t_start = _time.perf_counter()
        _run_windows(one_window, self.n_windows, n_jobs, progress)
        elapsed = _time.perf_counter() - t_start

        params = dict(self.params, measure=measure, squared=squared,
                      zero_diagonal=zero_diagonal, compute_seconds=elapsed)
        if band_names:
            params["bands"] = {n: [float(grid[ix].min()), float(grid[ix].max())]
                               for n, ix in zip(band_names, band_idx)}
        res = SDTFResult(values=out, times=np.asarray(self.times),
                         freqs=centers if band_names else np.asarray(grid),
                         sources=[self.ch_names[k] for k in si],
                         targets=[self.ch_names[k] for k in ti],
                         measure=measure, params=params, band_names=band_names)
        if out_path is not None:
            res.save(out_path)
        return res


_COMPUTE_KEYS = ("freqs", "bands", "measure", "sources", "targets", "squared",
                 "zero_diagonal", "dtype", "out_path", "progress", "n_jobs")


def sdtf(data, sfreq=None, **kwargs) -> SDTFResult:
    """One-call SDTF: ``SDTF(data, sfreq, **model_kwargs).compute(**compute_kwargs)``.

    Keyword arguments are routed to :class:`SDTF` (model: picks, order, window, step, tmin,
    tmax, resample_sfreq, demean, standardize, ridge, ...) or to :meth:`SDTF.compute`
    (freqs, bands, measure, sources, targets, squared, zero_diagonal, dtype, out_path,
    progress).
    """
    compute_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in _COMPUTE_KEYS}
    return SDTF(data, sfreq, **kwargs).compute(**compute_kw)
