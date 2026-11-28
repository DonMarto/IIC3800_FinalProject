"""Step 1 of the classification analysis: band x ROI connectivity features per window.

From the saved SDTF and SPLV results (``values[w, i, j, f]``):

1. average the frequency bins of each band (:data:`BANDS`);
2. average the channels of each region of interest (:data:`ROIS`) -> ``[T, B, R, R]``;
3. flatten per window: SDTF all R x R directed ROI pairs, SPLV the upper triangle
   (R(R-1)/2 undirected pairs), for every band.

Only the ROI channels and the windows shared by SDTF and SPLV are read from disk
(memory-mapped ``.npy``), so a condition costs a few tens of MB of reads, not GBs.
Per-condition ROI tensors are saved to ``<result_dir>/features/roi/`` and the final table
(one row per window, metadata + feature columns) to ``<result_dir>/features/features.csv``.
"""

from __future__ import annotations

import os
import warnings

import numpy as np

from .data_io import DIRECTIONS, LANGUAGES, SUBJECTS, iter_conditions
from .pipeline import result_stem

# --------------------------------------------------------------------------------------
# Definitions
# --------------------------------------------------------------------------------------

#: Frequency bands (Hz). Bins are assigned half-open, ``lo <= f < hi``, except the last
#: band, which also includes ``hi`` (so 4 Hz -> theta, 8 Hz -> alpha, 13 Hz -> beta).
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

#: Regions of interest as 10-10 labels (order = ROI index 0..4).
ROIS = {
    "LF": ["F3", "F7", "FC5"],    # left frontal
    "RF": ["F4", "F8", "FC6"],    # right frontal
    "LT": ["T7", "TP9", "CP5"],   # left temporal
    "RT": ["T8", "TP10", "CP6"],  # right temporal
    "CP": ["Cz", "Pz", "CPz"],    # central / parietal
}

#: 10-10 label -> HydroCel GSN 129 channel. The 10-20 entries are those of
#: ``data_io.HYDROCEL128_1020``; the others are the nearest HydroCel electrode after an
#: affine fit of MNE's ``standard_1005`` onto ``GSN-HydroCel-129`` using the 20 known
#: 10-20 pairs as anchors (the fit reproduces all 20 anchors). Left/right pairs are
#: mirror electrodes of the net (E34/E116, E57/E100, E46/E102).
HYDROCEL128_1010 = {
    "Fp1": "E22", "Fp2": "E9", "F7": "E33", "F3": "E24", "Fz": "E11", "F4": "E124",
    "F8": "E122", "T7": "E45", "C3": "E36", "Cz": "Cz", "C4": "E104", "T8": "E108",
    "P7": "E58", "P3": "E52", "Pz": "E62", "P4": "E92", "P8": "E96", "O1": "E70",
    "Oz": "E75", "O2": "E83",
    "FC5": "E34", "FC6": "E116", "TP9": "E57", "TP10": "E100", "CP5": "E46",
    "CP6": "E102", "CPz": "E55",
    # extended ROI set (same method; AFz takes its second-nearest, E16, since E11 is Fz)
    "C5": "E40", "CP3": "E42", "C6": "E109", "CP4": "E93", "FCz": "E6", "AFz": "E16",
}

#: Extended ROI set: the 5 ROIs plus occipital, left / right central and frontal midline.
ROIS_EXTENDED = dict(ROIS, **{
    "LC": ["C3", "C5", "CP3"],    # left central
    "RC": ["C4", "C6", "CP4"],    # right central
    "FM": ["Fz", "FCz", "AFz"],   # frontal midline
    "OC": ["O1", "Oz", "O2"],     # occipital
})

#: Six bands: theta and beta split (speech syllable rate 4-8 Hz; low / high beta).
BANDS_FINE = {"delta": (1, 4), "theta_lo": (4, 6), "theta_hi": (6, 8), "alpha": (8, 13),
              "beta_lo": (13, 20), "beta_hi": (20, 30)}

#: Channel names that some files use for the same electrode (s19 stores Cz as E1001).
CHANNEL_ALIASES = {"E1001": "Cz"}

#: Official approximate 10-10 equivalents of the 128-channel HydroCel GSN (HydroCel channel ->
#: 10-10 name), transcribed from Table 1 (p. 7) of Luu P. & Ferree T. (2005), "Determination of
#: the HydroCel Geodesic Sensor Nets' average electrode positions and their 10-10 international
#: equivalents", EGI Technical Note (copy in notes/references/EGI_HydroCelGSN_10-10.pdf).
#: Equivalence = nearest net sensor by arc length (midline names kept on the midline); EGI
#: reports errors of up to ~2.5 cm for the 128 net. Not included: Fpz (the table lists three
#: candidates, E14 / E21 / E15, and the figure assigns none) and the T11 / T12 rows (E45 / E108,
#: > 3 cm, already T7 / T8). The other 59 of the 129 channels have no 10-10 equivalent.
#: For labelling only: NOTE that HYDROCEL128_1010 (used to build the ROIs) differs from this
#: table for FC5, FC6, CP5, CP6, C5 and C6 (it uses a neighbouring electrode).
HYDROCEL128_EGI_1010 = {
    # 10-20 positions
    "E22": "Fp1", "E9": "Fp2", "E11": "Fz", "E24": "F3", "E124": "F4", "E33": "F7",
    "E122": "F8", "E36": "C3", "Cz": "Cz", "E104": "C4", "E45": "T7", "E108": "T8",
    "E52": "P3", "E62": "Pz", "E92": "P4", "E58": "P7", "E96": "P8", "E70": "O1",
    "E75": "Oz", "E83": "O2",
    # other 10-10 positions
    "E23": "AF3", "E3": "AF4", "E26": "AF7", "E2": "AF8", "E16": "AFz",
    "E19": "F1", "E4": "F2", "E27": "F5", "E123": "F6", "E32": "F9", "E1": "F10",
    "E13": "FC1", "E112": "FC2", "E29": "FC3", "E111": "FC4", "E28": "FC5", "E117": "FC6",
    "E6": "FCz", "E34": "FT7", "E116": "FT8", "E38": "FT9", "E121": "FT10",
    "E30": "C1", "E105": "C2", "E41": "C5", "E103": "C6", "E44": "T9", "E114": "T10",
    "E37": "CP1", "E87": "CP2", "E42": "CP3", "E93": "CP4", "E47": "CP5", "E98": "CP6",
    "E55": "CPz", "E46": "TP7", "E102": "TP8", "E57": "TP9", "E100": "TP10",
    "E60": "P1", "E85": "P2", "E51": "P5", "E97": "P6", "E64": "P9", "E95": "P10",
    "E67": "PO3", "E77": "PO4", "E65": "PO7", "E90": "PO8", "E72": "POz",
}

#: Further 10-05 names for plots (not official): HydroCel channel -> (name, distance_mm).
#: Label set = the user's 10-05 layout (161 positions); positions from MNE's ``standard_1005``
#: (Nz = its nasion) and ``GSN-HydroCel-129``, aligned by an affine fit on the 70 official pairs
#: of HYDROCEL128_EGI_1010 (residual mean 12.6 mm, max 23.8 mm). The official names were kept
#: and the other channels matched one-to-one (Hungarian) to the unused layout names; a match is
#: kept only within 15 mm (half the ~3 cm inter-electrode spacing). 35 channels (face, neck,
#: and between 10-05 positions) stay unnamed. Official names absent from the layout (F9, F10,
#: T9, T10, TP9, TP10) are kept.
HYDROCEL128_1005_EXTRA = {
    "E5": ("FFC2h", 7.0), "E7": ("FCC1h", 9.7), "E10": ("AF4h", 8.7), "E12": ("FFC1h", 6.9),
    "E15": ("Fpz", 1.0), "E17": ("Nz", 12.6), "E18": ("AF3h", 9.0), "E20": ("FFC3h", 1.7),
    "E31": ("CCP1h", 4.4), "E35": ("FCC5h", 3.9), "E53": ("CPP3h", 4.7), "E54": ("CPP1h", 13.5),
    "E59": ("PPO5", 4.9), "E66": ("PO5h", 3.6), "E71": ("POO1", 3.6), "E76": ("POO2", 5.4),
    "E79": ("CPP2h", 12.3), "E80": ("CCP2h", 4.5), "E84": ("PO6h", 3.3), "E86": ("CPP4h", 3.7),
    "E91": ("PPO6", 4.1), "E106": ("FCC2h", 9.3), "E110": ("FCC6h", 4.2), "E118": ("FFC4h", 1.1),
}

#: Display name of every named channel (official first, then the 10-05 extras).
HYDROCEL128_NAMES = dict(HYDROCEL128_EGI_1010,
                         **{k: v[0] for k, v in HYDROCEL128_1005_EXTRA.items()})

#: The six conditions, in the order used for labels and confusion matrices.
CONDITIONS = [f"{l}{d}" for l in LANGUAGES for d in DIRECTIONS]

META_COLUMNS = ["subject", "language", "direction", "label", "window", "time"]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def band_indices(freqs, bands=None):
    """``{band: indices into freqs}`` (half-open bins, last band closed)."""
    bands = BANDS if bands is None else bands
    freqs = np.asarray(freqs, float)
    names = list(bands)
    out = {}
    for k, name in enumerate(names):
        lo, hi = bands[name]
        last = k == len(names) - 1
        sel = np.where((freqs >= lo) & ((freqs <= hi) if last else (freqs < hi)))[0]
        if sel.size == 0:
            raise ValueError(f"Band {name!r} ({lo}-{hi} Hz) contains no frequency bin")
        out[name] = sel
    return out


def roi_channels(rois=None, mapping=None):
    """``{roi: [HydroCel channel names]}`` from 10-10 labels (E-codes pass through)."""
    rois = ROIS if rois is None else rois
    mapping = HYDROCEL128_1010 if mapping is None else mapping
    return {r: [mapping.get(c, c) for c in chans] for r, chans in rois.items()}


def roi_table(rois=None, mapping=None):
    """DataFrame (roi_index, roi, label_1010, channel) describing the ROIs."""
    import pandas as pd
    rois = ROIS if rois is None else rois
    chans = roi_channels(rois, mapping)
    rows = [dict(roi_index=i, roi=r, label_1010=lab, channel=ch)
            for i, r in enumerate(rois) for lab, ch in zip(rois[r], chans[r])]
    return pd.DataFrame(rows)


def band_table(freqs, bands=None):
    """DataFrame (band, lo_hz, hi_hz, bins_hz, n_bins)."""
    import pandas as pd
    bands = BANDS if bands is None else bands
    idx = band_indices(freqs, bands)
    freqs = np.asarray(freqs)
    return pd.DataFrame([dict(band=b, lo_hz=bands[b][0], hi_hz=bands[b][1],
                              bins_hz=" ".join(f"{f:g}" for f in freqs[i]), n_bins=len(i))
                         for b, i in idx.items()])


def feature_names(rois=None, bands=None, measures=("sdtf", "splv")):
    """Column names, band-major: ``sdtf_<band>_<A>-><B>`` (all R x R) then
    ``splv_<band>_<A>-<B>`` (upper triangle)."""
    rois = list(ROIS if rois is None else rois)
    bands = list(BANDS if bands is None else bands)
    names = []
    if "sdtf" in measures:
        names += [f"sdtf_{b}_{a}->{c}" for b in bands for a in rois for c in rois]
    if "splv" in measures:
        R = len(rois)
        names += [f"splv_{b}_{rois[i]}-{rois[j]}" for b in bands
                  for i in range(R) for j in range(i + 1, R)]
    return names


def feature_info(rois=None, bands=None):
    """DataFrame describing each feature column (measure, band, roi_from, roi_to, directed)."""
    import pandas as pd
    rows = []
    for name in feature_names(rois, bands):
        measure, band, pair = name.split("_", 2)
        a, b = pair.split("->") if "->" in pair else pair.split("-")
        rows.append(dict(feature=name, measure=measure, band=band, roi_from=a, roi_to=b,
                         directed=measure == "sdtf"))
    return pd.DataFrame(rows)


def _normalise_names(names):
    return [CHANNEL_ALIASES.get(n, n) for n in names]


def roi_band_tensor(values, ch_names, freqs, rois=None, bands=None, exclude_self=True):
    """Average a ``[T, n, n, F]`` array into ``[T, B, R, R]`` (bands x ROI pairs).

    ``values[t, i, j, f]`` with ``ch_names`` labelling both channel axes. Within-ROI pairs
    (diagonal of the ROI matrix) exclude the channel with itself when ``exclude_self``.
    """
    bidx = band_indices(freqs, bands)
    chans = roi_channels(rois)
    names = _normalise_names(ch_names)
    pos = {r: [names.index(c) for c in cs] for r, cs in chans.items()}
    V = np.stack([np.asarray(values[..., i], dtype=np.float64).mean(-1)
                  for i in bidx.values()], axis=1)                    # [T, B, n, n]
    R = len(pos)
    out = np.empty(V.shape[:2] + (R, R))
    for a, ra in enumerate(pos):
        for b, rb in enumerate(pos):
            blk = V[:, :, pos[ra]][:, :, :, pos[rb]]                   # [T, B, na, nb]
            if a == b and exclude_self:
                mask = ~np.eye(len(pos[ra]), dtype=bool)
                out[:, :, a, b] = blk[:, :, mask].mean(-1)
            else:
                out[:, :, a, b] = blk.mean(axis=(-2, -1))
    return out


def flatten_features(sdtf_roi=None, splv_roi=None):
    """``[T, B, R, R]`` tensors -> ``[T, n_features]`` in :func:`feature_names` order."""
    parts = []
    if sdtf_roi is not None:
        T, B, R, _ = sdtf_roi.shape
        parts.append(sdtf_roi.reshape(T, B * R * R))
    if splv_roi is not None:
        T, B, R, _ = splv_roi.shape
        iu = np.triu_indices(R, 1)
        parts.append(splv_roi[:, :, iu[0], iu[1]].reshape(T, -1))
    return np.concatenate(parts, axis=1)


# --------------------------------------------------------------------------------------
# Per-condition extraction (reads only what is needed)
# --------------------------------------------------------------------------------------

def _read_roi_block(res, times, rois):
    """Read ``values[times, roi_ch, roi_ch, :]`` from a (memory-mapped) result."""
    names = _normalise_names(res.sources)
    chans = [c for cs in roi_channels(rois).values() for c in cs]
    chans = list(dict.fromkeys(chans))
    ci = np.array([names.index(c) for c in chans])
    ti = np.array([int(np.argmin(np.abs(res.times - t))) for t in times])
    if not np.allclose(res.times[ti], times, atol=1e-6):
        raise ValueError("Requested window times are not in the result")
    block = np.asarray(res.values[np.ix_(ti, ci, ci)], dtype=np.float32)  # only these pages
    return block, chans


def common_times(*results, decimals=6):
    """Window centre times present in every result."""
    sets = [set(np.round(np.asarray(r.times, float), decimals)) for r in results]
    return np.array(sorted(set.intersection(*sets)))


def condition_roi_tensors(sdtf_dir, splv_dir, subj, lang, direction, rois=None, bands=None,
                          sdtf_tag="sdtf", splv_tag="splv"):
    """Band x ROI tensors of one condition on the windows shared by SDTF and SPLV.

    Returns ``dict(times, sdtf [T,B,R,R], splv [T,B,R,R])``.
    """
    from .sdtf import SDTFResult
    from .splv import SPLVResult
    rs = SDTFResult.load(result_stem(sdtf_dir, subj, lang, direction, sdtf_tag))
    rp = SPLVResult.load(result_stem(splv_dir, subj, lang, direction, splv_tag))
    times = common_times(rs, rp)
    out = dict(times=times)
    for key, res in (("sdtf", rs), ("splv", rp)):
        block, chans = _read_roi_block(res, times, rois)
        out[key] = roi_band_tensor(block, chans, res.freqs, rois, bands)
        out[f"{key}_freqs"] = np.asarray(res.freqs, float)
    return out


def _roi_path(result_dir, subj, lang, direction):
    return os.path.join(result_dir, "features", "roi", f"s{subj}_{lang}{direction}.npz")


def extract_features(result_dir, sdtf_dir, splv_dir, subjects=None, languages=None,
                     directions=None, rois=None, bands=None, overwrite=False,
                     sdtf_tag="sdtf", splv_tag="splv", verbose=True):
    """Step 1.1-1.3 for every condition: save ``features/roi/s<subj>_<cond>.npz``
    (``times``, ``sdtf`` and ``splv`` ``[T, B, R, R]``). Existing files are skipped."""
    import time
    rois = ROIS if rois is None else rois
    bands = BANDS if bands is None else bands
    written = []
    for s, l, d in iter_conditions(subjects, languages, directions):
        path = _roi_path(result_dir, s, l, d)
        if os.path.exists(path) and not overwrite:
            continue
        t0 = time.perf_counter()
        try:
            out = condition_roi_tensors(sdtf_dir, splv_dir, s, l, d, rois, bands,
                                        sdtf_tag, splv_tag)
        except FileNotFoundError as err:
            warnings.warn(f"s{s} {l}{d}: missing result ({err}); skipped")
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, rois=np.array(list(rois)), bands=np.array(list(bands)), **out)
        written.append(path)
        if verbose:
            print(f"s{s} {l}{d}: {len(out['times'])} windows in {time.perf_counter() - t0:.1f} s")
    return written


def build_feature_table(result_dir, subjects=None, languages=None, directions=None,
                        rois=None, bands=None):
    """Step 1.4: one row per window (metadata + SDTF and SPLV features) from the saved ROI
    tensors. Writes ``features/features.csv``, ``feature_info.csv``, ``roi_channels.csv``
    and ``band_bins.csv``; returns the table."""
    import pandas as pd
    rois = ROIS if rois is None else rois
    bands = BANDS if bands is None else bands
    names = feature_names(rois, bands)
    frames = []
    freqs = None
    for s, l, d in iter_conditions(subjects, languages, directions):
        path = _roi_path(result_dir, s, l, d)
        if not os.path.exists(path):
            warnings.warn(f"{path} missing; condition left out")
            continue
        z = np.load(path)
        X = flatten_features(z["sdtf"], z["splv"])
        df = pd.DataFrame(X.astype(np.float32), columns=names)
        meta = pd.DataFrame(dict(subject=s, language=l, direction=d, label=f"{l}{d}",
                                 window=np.arange(len(z["times"])),
                                 time=np.round(z["times"], 3)))
        frames.append(pd.concat([meta, df], axis=1))
        freqs = z["sdtf_freqs"]
    table = pd.concat(frames, ignore_index=True)
    fdir = os.path.join(result_dir, "features")
    os.makedirs(fdir, exist_ok=True)
    table.to_csv(os.path.join(fdir, "features.csv"), index=False, float_format="%.6g")
    feature_info(rois, bands).to_csv(os.path.join(fdir, "feature_info.csv"), index=False)
    roi_table(rois).to_csv(os.path.join(fdir, "roi_channels.csv"), index=False)
    band_table(freqs, bands).to_csv(os.path.join(fdir, "band_bins.csv"), index=False)
    return table


def load_features(result_dir, columns=None, measures=None, tmin=None, tmax=None,
                  subjects=None):
    """Read ``features/features.csv`` (only the requested columns).

    ``measures=("sdtf",)`` keeps the SDTF feature columns, ``columns`` exact names; the
    metadata columns are always included. ``tmin``/``tmax`` (s) restrict the windows.
    """
    import pandas as pd
    path = os.path.join(result_dir, "features", "features.csv")
    header = pd.read_csv(path, nrows=0).columns
    feats = [c for c in header if c not in META_COLUMNS]
    if measures is not None:
        feats = [c for c in feats if c.split("_", 1)[0] in measures]
    if columns is not None:
        feats = [c for c in feats if c in set(columns)]
    df = pd.read_csv(path, usecols=META_COLUMNS + feats,
                     dtype={"subject": str, **{c: np.float32 for c in feats}})
    df = df[META_COLUMNS + feats]
    if tmin is not None:
        df = df[df["time"] >= tmin]
    if tmax is not None:
        df = df[df["time"] <= tmax]
    if subjects is not None:
        df = df[df["subject"].isin(list(subjects))]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# ROI spectra cache: [T, F, R, R] per condition for the extended ROI set, all bins.
# Any band definition / ROI subset is derived from it without reading the large files.
# --------------------------------------------------------------------------------------

def roi_spectrum_tensor(values, ch_names, rois=None, exclude_self=True):
    """Average a ``[T, n, n, F]`` array over ROI channel pairs -> ``[T, F, R, R]``."""
    chans = roi_channels(rois)
    names = _normalise_names(ch_names)
    pos = {r: [names.index(c) for c in cs] for r, cs in chans.items()}
    V = np.asarray(values, dtype=np.float64)
    R = len(pos)
    out = np.empty((V.shape[0], V.shape[-1], R, R))
    for a, ra in enumerate(pos):
        for b, rb in enumerate(pos):
            blk = V[:, pos[ra]][:, :, pos[rb]]                         # [T, na, nb, F]
            if a == b and exclude_self:
                mask = ~np.eye(len(pos[ra]), dtype=bool)
                out[:, :, a, b] = blk[:, mask].mean(1)
            else:
                out[:, :, a, b] = blk.mean(axis=(1, 2))
    return out


def _spectra_path(cache_dir, subj, lang, direction):
    return os.path.join(cache_dir, f"s{subj}_{lang}{direction}.npz")


def extract_roi_spectra(cache_dir, sdtf_dir, splv_dir, subjects=None, languages=None,
                        directions=None, rois=None, overwrite=False, sdtf_tag="sdtf",
                        splv_tag="splv", verbose=True):
    """Save ``<cache_dir>/s<subj>_<cond>.npz`` with ``sdtf``/``splv`` ``[T, F, R, R]``
    (ROI-averaged, every frequency bin) on the windows shared by SDTF and SPLV, plus
    ``times``, ``freqs``, ``rois``. Default ROIs: :data:`ROIS_EXTENDED`. Existing files are
    skipped."""
    import time
    from .sdtf import SDTFResult
    from .splv import SPLVResult
    rois = ROIS_EXTENDED if rois is None else rois
    written = []
    for s, l, d in iter_conditions(subjects, languages, directions):
        path = _spectra_path(cache_dir, s, l, d)
        if os.path.exists(path) and not overwrite:
            continue
        t0 = time.perf_counter()
        try:
            rs = SDTFResult.load(result_stem(sdtf_dir, s, l, d, sdtf_tag))
            rp = SPLVResult.load(result_stem(splv_dir, s, l, d, splv_tag))
        except FileNotFoundError as err:
            warnings.warn(f"s{s} {l}{d}: missing result ({err}); skipped")
            continue
        times = common_times(rs, rp)
        out = dict(times=times, freqs=np.asarray(rs.freqs, float),
                   rois=np.array(list(rois)))
        for key, res in (("sdtf", rs), ("splv", rp)):
            if not np.allclose(res.freqs, out["freqs"]):
                raise ValueError("SDTF and SPLV frequency bins differ")
            block, chans = _read_roi_block(res, times, rois)
            out[key] = roi_spectrum_tensor(block, chans, rois).astype(np.float32)
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, **out)
        written.append(path)
        if verbose:
            print(f"s{s} {l}{d}: {len(times)} windows in {time.perf_counter() - t0:.1f} s",
                  flush=True)
    return written


def spectra_to_features(z, rois=None, bands=None, measures=("sdtf", "splv")):
    """``[T, F, R, R]`` cache entry (dict / npz) -> ``[T, n_features]`` for a ROI subset
    and band definition (order of :func:`feature_names`)."""
    rois = list(ROIS if rois is None else rois)
    bands = BANDS if bands is None else bands
    all_rois = [str(r) for r in z["rois"]]
    ri = [all_rois.index(r) for r in rois]
    bidx = band_indices(z["freqs"], bands)
    parts = {}
    for key in measures:
        S = np.asarray(z[key], dtype=np.float64)[:, :, ri][:, :, :, ri]      # [T, F, R, R]
        parts[key] = np.stack([S[:, i].mean(1) for i in bidx.values()], axis=1)  # [T,B,R,R]
    return flatten_features(parts.get("sdtf"), parts.get("splv"))


def build_features_from_spectra(cache_dir, out_dir, rois=None, bands=None,
                                subjects=None, languages=None, directions=None):
    """Feature table (as :func:`build_feature_table`) from the ROI spectra cache, written to
    ``<out_dir>/features/`` (``features.csv`` + description tables). Returns the table."""
    import pandas as pd
    rois = ROIS if rois is None else rois
    bands = BANDS if bands is None else bands
    names = feature_names(rois, bands)
    frames, freqs = [], None
    for s, l, d in iter_conditions(subjects, languages, directions):
        path = _spectra_path(cache_dir, s, l, d)
        if not os.path.exists(path):
            warnings.warn(f"{path} missing; condition left out")
            continue
        z = np.load(path)
        X = spectra_to_features(z, rois, bands)
        meta = pd.DataFrame(dict(subject=s, language=l, direction=d, label=f"{l}{d}",
                                 window=np.arange(len(z["times"])),
                                 time=np.round(z["times"], 3)))
        frames.append(pd.concat([meta, pd.DataFrame(X.astype(np.float32), columns=names)],
                                axis=1))
        freqs = z["freqs"]
    table = pd.concat(frames, ignore_index=True)
    fdir = os.path.join(out_dir, "features")
    os.makedirs(fdir, exist_ok=True)
    table.to_csv(os.path.join(fdir, "features.csv"), index=False, float_format="%.6g")
    feature_info(rois, bands).to_csv(os.path.join(fdir, "feature_info.csv"), index=False)
    roi_table(rois).to_csv(os.path.join(fdir, "roi_channels.csv"), index=False)
    band_table(freqs, bands).to_csv(os.path.join(fdir, "band_bins.csv"), index=False)
    return table
