"""Shared machinery for time-resolved connectivity estimators (SDTF, SPLV, ...).

- input handling (``mne`` objects or numpy arrays -> ``(n_trials, n_channels, n_times)``),
  resampling, channel / frequency / band resolution;
- :class:`ConnectivityResult`, the result container (``values[w, s, t, f]``) with
  selection, save / load (memory-mapped) and summary helpers;
- the (optionally threaded) loop runner used by the estimators.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

DEFAULT_FREQS = np.arange(1, 30)      # 1..29 Hz, as in example/utils.py
DEFAULT_WINDOW = 0.5                  # s
DEFAULT_STEP = 0.05                   # s


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------

def _is_mne(obj) -> bool:
    return hasattr(obj, "info") and hasattr(obj, "get_data") and hasattr(obj, "ch_names")


def _resolve_channels(sel, names, what="channel"):
    """Turn None / name / index / list of those into a list of indices into ``names``."""
    if sel is None:
        return list(range(len(names)))
    if isinstance(sel, (str, int, np.integer)):
        sel = [sel]
    idx = []
    for c in sel:
        if isinstance(c, (int, np.integer)):
            if not -len(names) <= c < len(names):
                raise IndexError(f"{what} index {c} out of range ({len(names)} channels)")
            idx.append(int(c) % len(names))
        else:
            if c not in names:
                raise ValueError(f"{what} {c!r} not found")
            idx.append(names.index(c))
    return idx


def _human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024.0


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def _resolve_freqs(freqs, bands, sfreq, df=1.0):
    """Return (freq_grid, band_names, band_indices, band_centers)."""
    if bands is None:
        grid = DEFAULT_FREQS if freqs is None else np.atleast_1d(np.asarray(freqs, float))
        names, idx, centers = None, None, None
    else:
        if isinstance(bands, (tuple, list)) and len(bands) == 2 and np.isscalar(bands[0]):
            bands = {f"{bands[0]:g}-{bands[1]:g}Hz": tuple(bands)}
        bands = dict(bands)
        if freqs is None:
            grid = np.unique(np.concatenate(
                [np.arange(lo, hi + df / 2, df) for lo, hi in bands.values()]))
        else:
            grid = np.atleast_1d(np.asarray(freqs, float))
        names, idx, centers = [], [], []
        for name, (lo, hi) in bands.items():
            sel = np.where((grid >= lo) & (grid <= hi))[0]
            if sel.size == 0:
                raise ValueError(f"Band {name!r} ({lo}-{hi} Hz) contains no frequency of the grid")
            names.append(name)
            idx.append(sel)
            centers.append(0.5 * (lo + hi))
        centers = np.asarray(centers)
    if np.any(grid > sfreq / 2) or np.any(grid < 0):
        raise ValueError(f"Frequencies must be within [0, Nyquist={sfreq / 2:g}] Hz")
    return grid, names, idx, centers


# --------------------------------------------------------------------------------------
# Input handling
# --------------------------------------------------------------------------------------

def load_data(data, sfreq=None, ch_names=None, picks=None):
    """Normalise the input to ``(X, sfreq, ch_names, t0)``, ``X`` of shape (n_trials, n_ch, n_times).

    ``data`` may be ``mne.Epochs`` / ``mne.io.Raw`` / ``mne.Evoked`` or a numpy array of
    shape (n_trials, n_channels, n_times), (n_channels, n_times) or (n_times,).
    """
    if _is_mne(data):
        all_names = list(data.ch_names)
        names = [all_names[i] for i in _resolve_channels(picks, all_names)]
        X = data.get_data(picks=names)
        sfreq = float(data.info["sfreq"])
        t0 = float(data.times[0])
    else:
        if sfreq is None:
            raise ValueError("sfreq is required for array input")
        X = np.asarray(data, dtype=np.float64)
        t0 = 0.0
        if ch_names is None:
            n = 1 if X.ndim == 1 else X.shape[-2]
            ch_names = [f"ch{i}" for i in range(n)]
        ch_names = list(ch_names)
        idx = _resolve_channels(picks, ch_names)
        names = [ch_names[i] for i in idx]
        if X.ndim >= 2:
            X = X[..., idx, :]
    if X.ndim == 1:
        X = X[None, None, :]
    elif X.ndim == 2:
        X = X[None]
    elif X.ndim != 3:
        raise ValueError(f"Data must be 1-D, 2-D or 3-D, got shape {X.shape}")
    if X.shape[1] != len(names):
        raise ValueError("Number of channel names does not match the data")
    return X, float(sfreq), names, t0


def resample_data(X, sfreq, resample_sfreq):
    """Anti-aliased polyphase resampling along the last axis. Returns ``(X, new_sfreq)``."""
    if resample_sfreq is None or np.isclose(resample_sfreq, sfreq):
        return X, sfreq
    from scipy.signal import resample_poly
    frac = Fraction(resample_sfreq / sfreq).limit_denominator(1000)
    X = resample_poly(X, frac.numerator, frac.denominator, axis=-1)
    return X, sfreq * frac.numerator / frac.denominator


# --------------------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------------------

@dataclass
class ConnectivityResult:
    """Time-frequency connectivity.

    Attributes
    ----------
    values : array, shape (n_windows, n_sources, n_targets, n_freqs)
        ``values[w, s, t, f]`` = connectivity ``sources[s] -> targets[t]`` (for undirected
        measures, between ``sources[s]`` and ``targets[t]``). May be a memory map.
    times : array, shape (n_windows,)   centre time of each window (s)
    freqs : array, shape (n_freqs,)     frequencies (Hz) or band centres if ``band_names``
    sources, targets : list of str
    measure : str
    params : dict                        estimation parameters
    band_names : list of str or None
    """

    values: np.ndarray
    times: np.ndarray
    freqs: np.ndarray
    sources: list
    targets: list
    measure: str
    params: dict = field(default_factory=dict)
    band_names: list | None = None

    directed = True  # class attribute (not a field); False for symmetric measures

    # ---- info ----
    @property
    def shape(self):
        return self.values.shape

    @property
    def nbytes(self) -> int:
        return int(self.values.nbytes)

    def __repr__(self):
        fdesc = (f"bands={self.band_names}" if self.band_names else
                 f"freqs={self.freqs[0]:g}..{self.freqs[-1]:g} Hz ({len(self.freqs)})")
        chdesc = (f"{len(self.sources)} sources x {len(self.targets)} targets" if self.directed
                  else f"{len(self.sources)} x {len(self.targets)} channels")
        return (f"<{type(self).__name__} {self.measure} | {len(self.times)} windows "
                f"({self.times[0]:.3f}..{self.times[-1]:.3f} s) | "
                f"{chdesc} | {fdesc} | "
                f"{_human_bytes(self.nbytes)}>")

    # ---- indexing helpers ----
    def time_index(self, t: float) -> int:
        return int(np.argmin(np.abs(self.times - t)))

    def _freq_slice(self, fmin=None, fmax=None, band=None):
        if band is not None:
            if self.band_names is None:
                raise ValueError("This result has no bands; use fmin/fmax")
            return np.array([self.band_names.index(band)])
        lo = -np.inf if fmin is None else fmin
        hi = np.inf if fmax is None else fmax
        sel = np.where((self.freqs >= lo) & (self.freqs <= hi))[0]
        if sel.size == 0:
            raise ValueError(f"No frequency in [{fmin}, {fmax}]")
        return sel

    def at(self, time: float) -> np.ndarray:
        """Connectivity at the window nearest to ``time``: shape (n_sources, n_targets, n_freqs)."""
        return np.asarray(self.values[self.time_index(time)])

    def matrix(self, time=None, fmin=None, fmax=None, band=None) -> np.ndarray:
        """(n_sources, n_targets) matrix averaged over the frequency range.

        ``time=None`` averages over all windows as well.
        """
        fsel = self._freq_slice(fmin, fmax, band)
        if time is None:
            return np.asarray(self.values[..., fsel]).mean(axis=(0, -1))
        return np.asarray(self.values[self.time_index(time)][..., fsel]).mean(axis=-1)

    def pair(self, source, target) -> np.ndarray:
        """Time-frequency map (n_windows, n_freqs) of the connectivity ``source -> target``."""
        s = _resolve_channels(source, self.sources, "source")[0]
        t = _resolve_channels(target, self.targets, "target")[0]
        return np.asarray(self.values[:, s, t, :])

    def band_timecourse(self, fmin=None, fmax=None, band=None) -> np.ndarray:
        """(n_windows, n_sources, n_targets) averaged over a frequency range."""
        fsel = self._freq_slice(fmin, fmax, band)
        return np.asarray(self.values[..., fsel]).mean(axis=-1)

    def outflow(self, fmin=None, fmax=None, band=None) -> np.ndarray:
        """Total outgoing flow of each source over time: (n_windows, n_sources)."""
        return self.band_timecourse(fmin, fmax, band).sum(axis=2)

    def inflow(self, fmin=None, fmax=None, band=None) -> np.ndarray:
        """Total incoming flow of each target over time: (n_windows, n_targets)."""
        return self.band_timecourse(fmin, fmax, band).sum(axis=1)

    # ---- persistence ----
    def _meta(self):
        return _jsonable(dict(
            times=self.times, freqs=self.freqs, sources=list(self.sources),
            targets=list(self.targets), measure=self.measure, params=self.params,
            band_names=self.band_names, shape=list(self.values.shape),
            dtype=str(self.values.dtype)))

    def save(self, stem: str):
        """Save as ``<stem>.npy`` (values) + ``<stem>.json`` (metadata)."""
        stem = os.fspath(stem)
        if stem.endswith(".npy"):
            stem = stem[:-4]
        os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
        npy = stem + ".npy"
        is_same_memmap = (isinstance(self.values, np.memmap) and self.values.filename
                          and os.path.abspath(self.values.filename) == os.path.abspath(npy))
        if is_same_memmap:
            self.values.flush()
        else:
            np.save(npy, np.asarray(self.values))
        with open(stem + ".json", "w", encoding="utf-8") as fh:
            json.dump(self._meta(), fh)
        return stem

    @classmethod
    def load(cls, stem: str, mmap_mode: str | None = "r", **selection):
        """Load a result saved with :meth:`save`.

        By default the values are memory-mapped: nothing is read from disk until indexed.
        Keyword arguments of :meth:`sel` (``tmin``, ``tmax``, ``fmin``, ``fmax``, ``bands``,
        ``sources``, ``targets``) load only that snippet into RAM.
        """
        stem = os.fspath(stem)
        if stem.endswith(".npy") or stem.endswith(".json"):
            stem = os.path.splitext(stem)[0]
        with open(stem + ".json", encoding="utf-8") as fh:
            meta = json.load(fh)
        values = np.load(stem + ".npy", mmap_mode=mmap_mode if mmap_mode else None)
        res = cls(values=values, times=np.asarray(meta["times"]), freqs=np.asarray(meta["freqs"]),
                  sources=meta["sources"], targets=meta["targets"], measure=meta["measure"],
                  params=meta["params"], band_names=meta["band_names"])
        if any(v is not None for v in selection.values()):
            res = res.sel(**selection)
        return res

    def sel(self, tmin=None, tmax=None, fmin=None, fmax=None, bands=None,
            sources=None, targets=None):
        """Sub-result (copied into RAM) restricted to a time range, frequency range or band
        names, and/or some sources / targets. Bounds are inclusive.

        On a memory-mapped result only the selected values are read: time selections read
        only their part of the file; frequency selections keep RAM to the snippet size
        (frequency is the innermost axis, so the file pages are still scanned).
        """
        lo = -np.inf if tmin is None else tmin
        hi = np.inf if tmax is None else tmax
        t_idx = np.where((self.times >= lo) & (self.times <= hi))[0]
        if t_idx.size == 0:
            raise ValueError(f"No window centre in [{tmin}, {tmax}] s")
        tsl = slice(t_idx[0], t_idx[-1] + 1)

        if bands is not None:
            if self.band_names is None:
                raise ValueError("This result has no bands; use fmin/fmax")
            names = [bands] if isinstance(bands, str) else list(bands)
            f_idx = np.array([self.band_names.index(b) for b in names])
        else:
            f_idx = self._freq_slice(fmin, fmax)
        contiguous = np.all(np.diff(f_idx) == 1)
        fsl = slice(f_idx[0], f_idx[-1] + 1) if contiguous else f_idx

        v = self.values[tsl]                                   # view (no read yet)
        if contiguous:
            v = v[..., fsl]                                    # still a view
        si = None if sources is None else _resolve_channels(sources, self.sources, "source")
        gi = None if targets is None else _resolve_channels(targets, self.targets, "target")
        if si is not None:
            v = v[:, si]                                       # reads only these sources
        if gi is not None:
            v = v[:, :, gi]
        if not contiguous:
            v = v[..., fsl]
        v = np.array(v)                                        # materialise the snippet

        params = dict(self.params)
        params["selection"] = _jsonable(dict(tmin=tmin, tmax=tmax, fmin=fmin, fmax=fmax,
                                             bands=bands, sources=sources, targets=targets))
        return type(self)(
            values=v, times=self.times[tsl], freqs=np.asarray(self.freqs)[f_idx],
            sources=[self.sources[k] for k in si] if si is not None else list(self.sources),
            targets=[self.targets[k] for k in gi] if gi is not None else list(self.targets),
            measure=self.measure, params=params,
            band_names=[self.band_names[k] for k in f_idx] if self.band_names else None)


# --------------------------------------------------------------------------------------
# Loop runner
# --------------------------------------------------------------------------------------

def _n_workers(n_jobs):
    if n_jobs is None or n_jobs == 1:
        return 1
    if n_jobs < 0:
        try:
            import psutil
            n = psutil.cpu_count(logical=False) or os.cpu_count() or 1
        except ImportError:
            n = os.cpu_count() or 1
        return max(1, n + 1 + n_jobs)
    return int(n_jobs)


def _run_windows(func, n_items, n_jobs, progress, desc="sdtf"):
    """Run ``func(i)`` for ``i in range(n_items)``, optionally in a thread pool.

    In parallel, BLAS is limited to one thread per worker (numpy releases the GIL in
    LAPACK/BLAS and FFT calls, so threads run truly in parallel).
    """
    n_workers = min(_n_workers(n_jobs), n_items)
    if n_workers <= 1:
        for i in _progress(range(n_items), progress, desc):
            func(i)
        return
    from concurrent.futures import ThreadPoolExecutor
    try:
        from threadpoolctl import threadpool_limits
        limiter = threadpool_limits(1)
    except ImportError:  # pragma: no cover
        limiter = None
    try:
        with ThreadPoolExecutor(n_workers) as ex:
            for _ in _progress(ex.map(func, range(n_items)), progress, desc, n_items):
                pass
    finally:
        if limiter is not None:
            limiter.restore_original_limits()


run_parallel = _run_windows  # public name


def _progress(it, enabled, desc, total=None):
    if not enabled:
        return it
    try:
        from tqdm.auto import tqdm
        return tqdm(it, desc=desc, total=total)
    except ImportError:
        return it
