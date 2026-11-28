"""Single-epoch connectivity: one SPLV / SDTF estimate per epoch instead of one per recording.

The main analysis (``sdtf.py`` / ``splv.py``) pools all epochs of a recording inside each
window (ensemble estimation): every value mixes all trials, so it cannot be split per epoch.
This module recomputes the measures epoch by epoch, from the same preprocessed epochs:

1. epochs loaded with :func:`data_io.get_epochs` (same 100 uV rejection -> same epoch set);
2. the recording's ERP (mean over its epochs) is subtracted from every epoch, exactly as the
   ``demean="ensemble"`` step of the main analysis (induced, not evoked, connectivity);
3. each epoch is then processed on its own. Windows are 0.5 s, step 50 ms, placed fully
   inside the 5 s epoch (centres -1.251 ... 3.249 s, 91 windows): no window spans two epochs.

Outputs (``run_all``)
---------------------
``<out>/splv129/s<subj>/splv129_s<subj>_<cond>.npz``
    ``values`` float16 ``(n_epochs, n_windows, 129, 129, n_bands)`` (epoch, window, source,
    target, band; same axis order as the main results plus a leading epoch axis); single-
    epoch PLV averaged over the bins of each band, diagonal 0.
``<out>/roi/s<subj>/roi_s<subj>_<cond>.npz``
    ``splv`` and ``sdtf`` float32 ``(n_epochs, n_windows, 5, 5, n_bands)`` [source, target]
    for :data:`ROIS10`. ROI SPLV = mean single-epoch PLV over the electrode pairs of the two
    ROIs (self pairs excluded), as ``features.roi_band_tensor``. ROI SDTF = DTF of a 5-channel
    MVAR fitted on the ROI-mean signals of one epoch (129-channel single-epoch MVAR is not
    estimable: ~83k coefficients from 250 samples per window), so it is NOT the same quantity
    as the ROI-averaged 129-channel SDTF of the main analysis.
``<out>/roi/roi_features.parquet``
    One row per (subject, condition, epoch, window), metadata + features named as
    ``features.feature_names(ROIS10, BANDS5)``.

Every npz also holds ``times``, ``bands``, ``band_edges``, ``freqs``, ``channels`` (or
``rois``), ``epoch_index`` (index of the epoch in the .set file, before rejection; for
bookkeeping only, epochs are not matched across recordings) and ``params`` (JSON).
"""

from __future__ import annotations

import json
import os
import threading
import time as _time
from concurrent.futures import ThreadPoolExecutor
from math import gcd

import numpy as np
from scipy.signal import fftconvolve

from .data_io import DEFAULT_DATA_DIR, get_epochs, iter_conditions
from .splv import morlet, resolve_n_cycles

#: Bands (Hz). Bins are assigned half-open ``lo <= f < hi`` except the last band, which also
#: includes ``hi``: delta 1-3, theta 4-7, alpha 8-11, beta 12-19, gamma 20-40 Hz bins.
#: The data were low-pass filtered at 40 Hz, so the top gamma bins lie on the filter
#: roll-off (lower amplitude, noisier phase). Single-epoch delta PLV is strongly biased
#: upwards: a 0.5 s window holds only 0.5-1.5 cycles of 1-3 Hz.
BANDS5 = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 12), "beta": (12, 20),
          "gamma": (20, 40)}
FREQS = np.arange(1.0, 41.0)          # 1 Hz grid, 1..40 Hz
WINDOW, STEP = 0.5, 0.05              # seconds
SDTF_ORDER = 5                        # as the main analysis

#: Original 3-electrode ROIs (``features.ROIS`` through ``HYDROCEL128_1010``), as seeds.
ROI_SEEDS = {
    "LF": ["E24", "E33", "E34"], "RF": ["E124", "E122", "E116"],
    "LT": ["E45", "E57", "E46"], "RT": ["E108", "E100", "E102"],
    "CP": ["Cz", "E62", "E55"],
}

#: 10-electrode ROIs grown from :data:`ROI_SEEDS` by :func:`grow_rois` (seeds first, then
#: in order of distance to the seed centroid). Regenerate / check with ``grow_rois()``.
ROIS10 = {
    "LF": ["E24", "E33", "E34", "E27", "E28", "E26", "E35", "E23", "E20", "E29"],
    "RF": ["E124", "E122", "E116", "E123", "E117", "E2", "E110", "E3", "E118", "E111"],
    "LT": ["E45", "E57", "E46", "E50", "E58", "E39", "E40", "E51", "E64", "E47"],
    "RT": ["E108", "E100", "E102", "E101", "E96", "E115", "E109", "E97", "E95", "E98"],
    "CP": ["Cz", "E62", "E55", "E54", "E79", "E31", "E80", "E61", "E78", "E87"],
}


# --------------------------------------------------------------------------------------
# ROIs
# --------------------------------------------------------------------------------------

def _positions():
    import mne
    pos = mne.channels.make_standard_montage("GSN-HydroCel-129").get_positions()["ch_pos"]
    names = list(pos)
    return names, np.array([pos[n] for n in names])


def grow_rois(seeds=None, n_min=10):
    """Grow each seed ROI to ``n_min`` electrodes, without overlap.

    Each ROI is a ball around the centroid of its seed electrodes (3-D positions of MNE's
    ``GSN-HydroCel-129`` montage). The ROIs take turns adding their nearest electrode not
    yet in any ROI until all have ``n_min``, so the balls grow together and an electrode
    belongs to one ROI only. Returns ``{roi: [channels]}`` (seeds first).
    """
    seeds = ROI_SEEDS if seeds is None else seeds
    names, P = _positions()
    cent = {r: P[[names.index(c) for c in chs]].mean(0) for r, chs in seeds.items()}
    taken = {c for chs in seeds.values() for c in chs}
    rois = {r: list(chs) for r, chs in seeds.items()}
    while any(len(v) < n_min for v in rois.values()):
        for r in rois:
            if len(rois[r]) >= n_min:
                continue
            d = np.linalg.norm(P - cent[r], axis=1)
            nxt = next(names[i] for i in np.argsort(d) if names[i] not in taken)
            taken.add(nxt)
            rois[r].append(nxt)
    return rois


def roi_table(rois=None, seeds=None):
    """DataFrame (roi, channel, name, seed, distance_mm to the seed centroid, radius_mm)."""
    import pandas as pd
    from .features import HYDROCEL128_NAMES
    rois = ROIS10 if rois is None else rois
    seeds = ROI_SEEDS if seeds is None else seeds
    names, P = _positions()
    rows = []
    for r, chs in rois.items():
        c0 = P[[names.index(c) for c in seeds[r]]].mean(0)
        d = [1000 * np.linalg.norm(P[names.index(c)] - c0) for c in chs]
        for c, dist in zip(chs, d):
            rows.append(dict(roi=r, channel=c, name=HYDROCEL128_NAMES.get(c, ""),
                             seed=c in seeds[r], distance_mm=round(dist, 1),
                             radius_mm=round(max(d), 1)))
    return pd.DataFrame(rows)


def plot_rois10(path=None, rois=None, title=None):
    """Head plot of the 10-electrode ROIs (``explore.plot_rois``); seeds keep their names."""
    import matplotlib.pyplot as plt
    from .explore import plot_rois
    rois = ROIS10 if rois is None else rois
    fig, ax = plt.subplots(figsize=(9, 9))
    fig.set_facecolor("#F5F8FB")
    ax.set_facecolor("#F5F8FB")
    plot_rois(rois, ax=ax, labels="egi", show_all_names="egi", fontsize=9,
              title=title or "ROIs for single-epoch features (10 electrodes each)")
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    return fig


def write_roi_docs(out_dir, rois=None):
    """Save ``rois10.csv``, ``rois10.png`` and ``rois10.md`` to ``out_dir``."""
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    tab = roi_table(rois)
    tab.to_csv(os.path.join(out_dir, "rois10.csv"), index=False)
    plt.close(plot_rois10(os.path.join(out_dir, "rois10.png"), rois))
    lines = ["# ROIs for the single-epoch features", "",
             "Seeds: the 3 electrodes of each original ROI (`features.ROIS` via "
             "`HYDROCEL128_1010`). Each ROI is grown as a ball around the centroid of its "
             "seeds (3-D positions, MNE `GSN-HydroCel-129` montage, identical up to scale to "
             "the .sfp files): the ROIs take turns adding their nearest electrode not yet in "
             "any ROI until each has 10, so no electrode is in two ROIs.", "",
             "| ROI | radius (mm) | electrodes (seeds in bold) |", "|---|---|---|"]
    for r, g in tab.groupby("roi", sort=False):
        els = ", ".join((f"**{c}**" if s else c) + (f" ({n})" if n else "")
                        for c, n, s in zip(g.channel, g.name, g.seed))
        lines.append(f"| {r} | {g.radius_mm.iloc[0]:.0f} | {els} |")
    lines += ["", "Names: official EGI 10-10 equivalents, else nearest 10-05 position "
              "(`features.HYDROCEL128_NAMES`); blank = no 10-05 position nearby.", "",
              "Note: the grown ROIs include the official EGI FC5 / FC6 / CP5 / CP6 electrodes "
              "(E28 / E117 / E47 / E98), which differ from the seeds' E34 / E116 / E46 / E102."]
    with open(os.path.join(out_dir, "rois10.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return tab


# --------------------------------------------------------------------------------------
# Single-epoch estimators
# --------------------------------------------------------------------------------------

def band_members(freqs=FREQS, bands=BANDS5):
    """List of bin indices per band (half-open, last band closed)."""
    names = list(bands)
    out = []
    for k, (lo, hi) in enumerate(bands.values()):
        last = k == len(names) - 1
        out.append(np.where((freqs >= lo) & ((freqs <= hi) if last else (freqs < hi)))[0])
    return out


def _windows(n_t, sfreq, window=WINDOW, step=STEP):
    win, st = int(round(window * sfreq)), int(round(step * sfreq))
    return win, st, np.arange(0, n_t - win + 1, st)


def epoch_splv(X, sfreq, freqs=FREQS, bands=BANDS5, window=WINDOW, step=STEP,
               n_cycles="auto", n_jobs=4):
    """Single-epoch sliding PLV, band-averaged.

    X : (n_epochs, n_ch, n_times), ERP already removed. Phases from Morlet wavelets on the
    whole epoch (as ``splv.SPLV``); PLV of a window = |mean over its samples of
    exp(i(phi_i - phi_j))| of that epoch alone. Returns float32
    ``(n_bands, n_epochs, n_windows, n_ch, n_ch)``, diagonal 0.
    """
    n_ep, n_ch, n_t = X.shape
    win, st, starts = _windows(n_t, sfreq, window, step)
    g = gcd(win, st)
    nb = (int(starts[-1]) + win) // g
    b0, b1 = starts // g, (starts + win) // g
    cyc = resolve_n_cycles(n_cycles, freqs)
    members = band_members(freqs, bands)
    of_bin = [[b for b, ix in enumerate(members) if k in ix] for k in range(len(freqs))]
    acc = np.zeros((len(members), n_ep, len(starts), n_ch, n_ch), np.float32)
    locks = [threading.Lock() for _ in members]
    diag = np.arange(n_ch)
    Xc = np.ascontiguousarray(X, dtype=np.float32)

    def one_freq(k):
        if not of_bin[k]:
            return
        w = morlet(freqs[k], sfreq, cyc[k])
        z = fftconvolve(Xc, w[None, None, :], mode="same", axes=-1)
        mag = np.abs(z)
        U = np.where(mag > 0, z / np.where(mag > 0, mag, 1), 0).astype(np.complex64)
        del z, mag
        for e in range(n_ep):
            Ub = np.ascontiguousarray(U[e, :, :nb * g].reshape(n_ch, nb, g).transpose(1, 0, 2))
            G = Ub @ np.conj(Ub.transpose(0, 2, 1))                  # (nb, n_ch, n_ch)
            C = np.zeros((nb + 1, n_ch, n_ch), np.complex128)
            np.cumsum(G, axis=0, dtype=np.complex128, out=C[1:])
            V = (np.abs(C[b1] - C[b0]) / win).astype(np.float32)   # (n_win, n_ch, n_ch)
            V[:, diag, diag] = 0.0
            for b in of_bin[k]:
                with locks[b]:
                    acc[b, e] += V / len(members[b])

    with ThreadPoolExecutor(max(1, n_jobs)) as ex:
        list(ex.map(one_freq, range(len(freqs))))
    return acc


def roi_average(V, ch_names, rois=None):
    """``(..., n_ch, n_ch)`` -> ``(..., R, R)``: mean over the channel pairs of each ROI pair
    (self pairs excluded within a ROI, assuming a zero diagonal)."""
    rois = ROIS10 if rois is None else rois
    R = np.zeros((len(rois), len(ch_names)), np.float32)
    for a, chs in enumerate(rois.values()):
        R[a, [ch_names.index(c) for c in chs]] = 1.0
    n = R.sum(1)
    cnt = np.outer(n, n) - np.diag(n)
    return (R @ V @ R.T) / cnt


def epoch_sdtf_roi(Y, sfreq, tstart, freqs=FREQS, bands=BANDS5, window=WINDOW, step=STEP,
                   order=SDTF_ORDER, names=None):
    """Single-epoch SDTF of ROI signals. Y : (n_epochs, R, n_times), ERP already removed.

    One MVAR per epoch and window (``sdtf.SDTF`` with one trial: window demean, channels
    standardised over the epoch). Returns float32 ``(n_epochs, n_windows, R, R, n_bands)``
    [source, target] and the window times.
    """
    from .sdtf import SDTF
    members = band_members(freqs, bands)
    out, times = [], None
    for e in range(Y.shape[0]):
        m = SDTF(Y[e:e + 1], sfreq, ch_names=names, order=order, window=window, step=step,
                 demean="window", standardize=True, tstart=tstart, verbose=False)
        v = np.asarray(m.compute(freqs=freqs, measure="dtf", n_jobs=1).values)  # (W, s, t, F)
        out.append(np.stack([v[..., ix].mean(-1) for ix in members], -1))
        times = m.times
    return np.stack(out).astype(np.float32), np.asarray(times)


# --------------------------------------------------------------------------------------
# Dataset driver
# --------------------------------------------------------------------------------------

def _paths(out_dir, s, cond):
    return (os.path.join(out_dir, "splv129", f"s{s}", f"splv129_s{s}_{cond}.npz"),
            os.path.join(out_dir, "roi", f"s{s}", f"roi_s{s}_{cond}.npz"))


def _savez(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def compute_condition(subj, lang, direction, out_dir, data_dir=DEFAULT_DATA_DIR, n_jobs=4,
                      overwrite=False):
    """Compute and save the single-epoch SPLV (129 x 129) and ROI SPLV / SDTF of one recording."""
    cond = f"{lang}{direction}"
    p129, proi = _paths(out_dir, subj, cond)
    if not overwrite and os.path.exists(p129) and os.path.exists(proi):
        return None
    t0 = _time.perf_counter()
    ep = get_epochs(subj, lang, direction, data_dir=data_dir)
    from .features import CHANNEL_ALIASES
    ch = [CHANNEL_ALIASES.get(c, c) for c in ep.ch_names]
    X = ep.get_data().astype(np.float64)
    X -= X.mean(axis=0, keepdims=True)                       # remove the recording's ERP
    sfreq, tstart = float(ep.info["sfreq"]), float(ep.tmin)
    n_ep, _, n_t = X.shape
    win, st, starts = _windows(n_t, sfreq)
    times = tstart + (starts + (win - 1) / 2) / sfreq
    members = band_members()
    common = dict(times=times, bands=np.array(list(BANDS5)),
                  band_edges=np.array(list(BANDS5.values()), float), freqs=FREQS,
                  epoch_index=np.asarray(ep.selection), subject=subj, condition=cond)
    params = dict(window=WINDOW, step=STEP, sfreq=sfreq, tmin=tstart, n_epochs=n_ep,
                  demean="recording ERP removed, then per epoch",
                  band_bins={b: FREQS[ix].tolist() for b, ix in zip(BANDS5, members)},
                  n_cycles=resolve_n_cycles("auto", FREQS).tolist(), reject="100 uV p-p")

    acc = epoch_splv(X, sfreq, n_jobs=n_jobs)                # (B, E, W, n, n)
    splv_roi = roi_average(acc, ch)                          # (B, E, W, R, R)
    vals = np.ascontiguousarray(acc.transpose(1, 2, 3, 4, 0)).astype(np.float16)
    del acc
    _savez(p129, values=vals, channels=np.array(ch), **common,
           params=json.dumps(dict(params, measure="plv", layout="epoch, window, source, "
                                  "target, band")))
    del vals

    Y = np.stack([X[:, [ch.index(c) for c in chs]].mean(1) for chs in ROIS10.values()], 1)
    sdtf_roi, t_sd = epoch_sdtf_roi(Y, sfreq, tstart, names=list(ROIS10))
    assert np.allclose(t_sd, times)
    _savez(proi, splv=splv_roi.transpose(1, 2, 3, 4, 0).astype(np.float32), sdtf=sdtf_roi,
           rois=np.array(list(ROIS10)), roi_channels=json.dumps(ROIS10), **common,
           params=json.dumps(dict(params, sdtf_order=SDTF_ORDER, layout="epoch, window, "
                                  "source, target, band", sdtf_input="ROI-mean signals")))
    return dict(subject=subj, condition=cond, n_epochs=n_ep,
                seconds=round(_time.perf_counter() - t0, 1))


def build_feature_table(out_dir, subjects=None, languages=None, directions=None):
    """Combine the ROI npz files into ``<out>/roi/roi_features.parquet`` (one row per epoch x
    window; columns as ``features.feature_names(ROIS10, BANDS5)``)."""
    import pandas as pd
    from .features import feature_names, flatten_features
    cols = feature_names(list(ROIS10), list(BANDS5))
    frames = []
    for s, l, d in iter_conditions(subjects, languages, directions):
        z = np.load(_paths(out_dir, s, f"{l}{d}")[1])
        E, W = z["sdtf"].shape[:2]
        sd = z["sdtf"].transpose(0, 1, 4, 2, 3).reshape(E * W, len(BANDS5), 5, 5)
        pl = z["splv"].transpose(0, 1, 4, 2, 3).reshape(E * W, len(BANDS5), 5, 5)
        f = pd.DataFrame(flatten_features(sd, pl), columns=cols)
        meta = pd.DataFrame(dict(subject=s, language=l, direction=d, label=f"{l}{d}",
                                 epoch=np.repeat(np.arange(E), W),
                                 epoch_index=np.repeat(z["epoch_index"], W),
                                 window=np.tile(np.arange(W), E),
                                 time=np.tile(np.round(z["times"], 3), E)))
        frames.append(pd.concat([meta, f], axis=1))
    df = pd.concat(frames, ignore_index=True)
    path = os.path.join(out_dir, "roi", "roi_features.parquet")
    df.to_parquet(path, index=False)
    return df


def run_all(out_dir, data_dir=DEFAULT_DATA_DIR, subjects=None, languages=None,
            directions=None, n_jobs=4, overwrite=False):
    """ROI docs, then every recording (skips finished ones), then the feature table."""
    write_roi_docs(os.path.join(out_dir, "rois"))
    for s, l, d in iter_conditions(subjects, languages, directions):
        r = compute_condition(s, l, d, out_dir, data_dir, n_jobs=n_jobs, overwrite=overwrite)
        print(f"s{s} {l}{d}: " + ("exists, skipped" if r is None else
              f"{r['n_epochs']} epochs in {r['seconds']} s"), flush=True)
    build_feature_table(out_dir, subjects, languages, directions)
    print("feature table done", flush=True)
