"""Final batch: data layer -- single-epoch PLV / DTF tensors, EEG
caches, splits and loaders shared by every model of the final batch (``final_*.py``).

Everything of this batch is written to ``D:/Universidad/2026_2/neuroia/output/final/``
(nothing earlier is read-modified or overwritten). Notes: ``notes/final_notes.md``.

Construction and decisions
--------------------------
Data (point 1 of the request)
    * Channels: the 5 ROIs of :data:`epochwise.ROIS10` (10 HydroCel electrodes each, grown
      from the 3-electrode ROIs of ``features.ROIS``; no electrode in two ROIs) -> 50 nodes,
      ROI-major order LF, RF, LT, RT, CP (node ``n`` belongs to ROI ``n // 10``).
    * Bands: :data:`epochwise.BANDS5` = 1-4, 4-8, 8-12, 12-20, 20-40 Hz on a 1 Hz grid
      (bins 1-3, 4-7, 8-11, 12-19, 20-40 Hz; half-open except the last band).
    * Epochs: ``data_io.get_epochs`` (100 uV peak-to-peak rejection, as every earlier
      analysis) -> 2702 epochs of the 6 conditions x 14 subjects. The data are already
      baseline-corrected on [-1.0, 0.0] s (checked, ``output/baseline_check.csv``).
    * Each epoch is processed ALONE (point 4): no ERP subtraction (the earlier ``epochwise``
      data removed the recording ERP, which uses the other epochs of the same condition --
      a label-dependent operation at test time; dropped here on purpose).

Time (points 2 and 6)
    * "All data" = [-1.0, 3.5) s (the user's pre-stimulus starts at -1.0; the -1.5..-1.0 s
      head of each epoch is only used as wavelet padding). Post = [0, 3.5), pre = [-1.0, 0).
    * Sliding windows (revised by the user at checkpoint 1, originally 200 ms / 75 ms):
      500 ms (250 samples at 500 Hz), step 50 ms (25 samples, exact), starts ``0.05 k`` s,
      ``k = -20..60`` (81 windows, -1.0..-0.5 s to 3.0..3.5 s). Same grid as the earlier
      ``epochwise`` data (which cannot be reused: ERP removed, ROI-signal SDTF).
    * Time cases: a = all 81 windows (dynamic); b = the 61 windows starting at >= 0 s
      (dynamic, taken from a); c = one window [-1, 3.5); d = one window [0, 3.5); e = one
      window [-1, 0); f = one window [0.3, 0.5) (200 ms, computed separately as a static
      span). Windows straddling 0 s (k = -9..-1) belong to a only.

Measures (point 3)
    * PLV: phases from complex Morlet wavelets (``splv.morlet``, n_cycles = max(3, f/2), as
      the main SPLV) computed on the whole 5 s epoch, then PLV_ij = |mean_t exp(i(phi_i -
      phi_j))| over the samples of the window; band value = mean over the band's bins.
      Symmetric; diagonal set to 0. Caveat: inside a 500 ms window delta covers only 0.5-2
      cycles, so delta PLV stays biased upwards (worse in the 200 ms window of case f).
    * DTF: one MVAR(p = 5) per epoch and window (as the main analysis' order at 500 Hz) on
      the 50 channels, demeaned and standardised within the window. A 500 ms window gives
      245 equations for 250 coefficients per target channel (200 ms: 95), so ordinary least
      squares does not exist: the MVAR is ridge-regularised with ONE global penalty ``lambda`` (absolute,
      on standardised data, i.e. a fixed Gaussian prior on the coefficients, so long
      windows are automatically shrunk less), chosen by generalised cross-validation on a
      pilot set of windows (:func:`pilot_ridge`; value stored in ``params.json``).
      DTF_{j->i}(f) = sqrt(|H_ij|^2 / sum_m |H_im|^2), H = A(f)^-1 (``spectral.
      directed_measure`` convention, non-squared, diagonal included in the normalisation and
      then set to 0), averaged over the bins of each band. NOTE: this is a regularised
      single-epoch DTF, not the pooled (ensemble) SDTF of the main analysis.
    * Layout of every tensor: ``[..., source, target, band]``.

Files (``<OUT>/data``)
    ``conn/{plv,dtf}_dyn/s<subj>_<cond>.npy``   float16 ``[E, 81, 50, 50, 5]``
    ``conn/{plv,dtf}_static/s<subj>_<cond>.npy`` float32 ``[E, 4, 50, 50, 5]`` (c, d, e, f)
    ``eeg250/s<subj>_<cond>.npy``  float32 ``[E, 50, 1125]`` uV, [-1, 3.5) s at 250 Hz
                                   (GAT / HeteroGAT node signals), band-passed 1-40 Hz
    ``eeg200/s<subj>_<cond>.npy``  float32 ``[E, 50, 900]`` in 100 uV, [-1, 3.5) at 200 Hz
                                   (LaBraM, all 50 ROI channels), band-passed 1-40 Hz
    ``labram_channel_map.csv``     LaBraM name of every ROI channel (official or by position)
    Raw-EEG inputs follow the same data considerations (ROI channels, 1-40 Hz band range):
    1-40 Hz zero-phase FIR band-pass (MNE defaults) on the whole 5 s epoch before cropping.
    ``meta/s<subj>_<cond>.json``   epoch count, original epoch indices
    ``index.csv``                  one row per epoch (gid, subject, cond, epoch, ...)
    ``subject_means.npz``          per-subject mean tensors over ALL 6 conditions (label-free
                                   subject centring)
    ``params.json``                every parameter above, ridge pilot result
Splits (``<OUT>/splits``): ``within.csv`` (epoch -> train / val / test), ``across.json``.
"""

from __future__ import annotations

import json
import os
import time as _time

import numpy as np

from .data_io import SUBJECTS, get_epochs
from .epochwise import BANDS5, FREQS, ROIS10, band_members
from .splv import morlet, resolve_n_cycles

OUT = "D:/Universidad/2026_2/neuroia/output/final"
DATA = f"{OUT}/data"
SPLITS = f"{OUT}/splits"
DATA_DIR = "D:/Universidad/2026_2/neuroia/data"
GNN_SPLIT = "D:/Universidad/2026_2/neuroia/output/gnn/subject_split.json"

CONDS6 = ["itfw", "itbw", "spfw", "spbw", "jafw", "jabw"]
ROI_NAMES = list(ROIS10)
CHANNELS = [c for chs in ROIS10.values() for c in chs]          # 50, ROI-major
ROI_OF = np.repeat(np.arange(len(ROI_NAMES)), 10)
N_CH, N_BANDS, BAND_NAMES = len(CHANNELS), len(BANDS5), list(BANDS5)
MEASURES = ["plv", "dtf"]

SFREQ = 500.0
T0 = -1.5                      # epoch start (s)
N_T = 2500
I_ZERO = 750                   # sample of t = 0
WIN = 250                      # 500 ms
STEP = 0.05                    # s (25 samples)
K_WIN = np.arange(-20, 61)     # window k starts at 0.05 k s
STARTS = I_ZERO + 25 * K_WIN
WIN_TIMES = T0 + (STARTS + (WIN - 1) / 2) / SFREQ               # window centres (s)
SPANS = {"all": (250, 2500), "post": (750, 2500), "pre": (250, 750),
         "p300": (900, 1000)}                                    # samples
STATIC_ORDER = ["all", "post", "pre", "p300"]                    # axis 1 of *_static

#: time case -> (source array, selection). "dyn" selects windows, "static" a span.
TIME_CASES = {
    "a": dict(kind="dyn", windows=np.arange(len(K_WIN)), span="all",
              label="dinámico, todos los datos"),
    "b": dict(kind="dyn", windows=np.where(K_WIN >= 0)[0], span="post",
              label="dinámico, post-estímulo"),
    "c": dict(kind="static", static=0, span="all", label="estático, todos los datos"),
    "d": dict(kind="static", static=1, span="post", label="estático, post-estímulo"),
    "e": dict(kind="static", static=2, span="pre", label="estático, pre-estímulo"),
    "f": dict(kind="static", static=3, span="p300", label="estático, 300-500 ms"),
}
DYNAMIC_CASES = ("a", "b")

#: EEG node-signal spans at 250 Hz, relative to -1.0 s (1125 samples).
EEG250_SPANS = {"all": (0, 1125), "post": (250, 1125), "pre": (0, 250), "p300": (325, 375)}
#: LaBraM patch starts (200 Hz samples relative to -1.0 s; 200-sample patches; the last
#: patch is right-aligned to the span end, so it overlaps the previous one when the span is
#: not a whole number of seconds). The 300-500 ms span is shorter than one patch -> no case f.
LABRAM_PATCHES = {"c": [0, 200, 400, 600, 700], "d": [200, 400, 600, 700], "e": [0]}

TASKS = {"itfw_spfw": ("itfw", "spfw"), "itfw_jafw": ("itfw", "jafw"),
         "spfw_jafw": ("spfw", "jafw"), "itfw_itbw": ("itfw", "itbw")}

#: Restrictions of point 11 (the 5 pre-specified literature features of the Wilcoxon
#: analysis, slide 13 of p2_v9). Measure ignored (PLV+DTF always). Undirected -> the union
#: of both ROIs as sources and targets. "beta" (13-30 Hz in the old analysis) is mapped to
#: the 12-20 Hz band of BANDS5 (the 20-40 Hz band is mostly gamma) -- flagged in the notes.
RESTRICTIONS = {
    "r1_LF~LT_theta": dict(src=["LF"], tgt=["LT"], directed=False, band="theta"),
    "r2_LFtoLT_theta": dict(src=["LF"], tgt=["LT"], directed=True, band="theta"),
    "r3_LTtoLF_theta": dict(src=["LT"], tgt=["LF"], directed=True, band="theta"),
    "r4_LT~RT_alpha": dict(src=["LT"], tgt=["RT"], directed=False, band="alpha"),
    "r5_LFtoLT_beta": dict(src=["LF"], tgt=["LT"], directed=True, band="beta"),
}

DTF_ORDER = 5
WITHIN_BLOCK = 4               # consecutive epochs per block for the within-subject split
WITHIN_FRACS = (0.6, 0.2, 0.2)


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------

def _save_npy(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + ".tmp.npy"
    np.save(tmp, arr)
    replace_retry(tmp, path)


def replace_retry(src, dst, tries=30, wait=2.0):
    """``os.replace`` that retries while Windows (antivirus / indexer) holds the new file."""
    for _ in range(tries - 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            _time.sleep(wait)
    os.replace(src, dst)


def _rec(s, cond):
    return f"s{s}_{cond}"


def _path(kind, s, cond):
    ext = "json" if kind == "meta" else "npy"
    return f"{DATA}/{kind}/{_rec(s, cond)}.{ext}"


SFP = "c:/Users/marti/Desktop/Universidad/2026-2/neuroia/ncc_proyecto/data/GSN-HydroCel-129.sfp"


def labram_channel_map():
    """LaBraM name for each of the 50 ROI channels -> DataFrame (channel, roi, name, source,
    distance_mm), cached in ``<DATA>/labram_channel_map.csv``.

    34 channels have an official / established name in LaBraM's vocabulary
    (``features.HYDROCEL128_NAMES``). The other 16 get one BY POSITION (authorised by the user
    at checkpoint 1, "guess them by position, sfp files in data"): HydroCel positions from
    ``data/GSN-HydroCel-129.sfp``, MNE ``standard_1005`` positions, an affine map fitted on the
    official HydroCel <-> 10-10 pairs (``features.HYDROCEL128_EGI_1010``), then a one-to-one
    (Hungarian) assignment of the 16 channels to the vocabulary names not already used by the
    other 34, minimising the total distance. Distances are reported."""
    import pandas as pd
    path = f"{DATA}/labram_channel_map.csv"
    if os.path.exists(path):
        return pd.read_csv(path)
    import mne
    from scipy.optimize import linear_sum_assignment
    from .data_io import read_sfp
    from .features import HYDROCEL128_EGI_1010, HYDROCEL128_NAMES
    from .gnn_data import labram_vocab
    voc = labram_vocab()
    names = dict(HYDROCEL128_NAMES, Cz="Cz")
    sfp = read_sfp(SFP)
    hc = {str(r.label): np.array([r.x, r.y, r.z], float) for r in sfp.itertuples()}
    if "Cz" not in hc and "E129" in hc:
        hc["Cz"] = hc["E129"]
    std = mne.channels.make_standard_montage("standard_1005").get_positions()["ch_pos"]
    std_up = {k.upper(): np.asarray(v) for k, v in std.items()}
    pairs = [(c, n.upper()) for c, n in dict(HYDROCEL128_EGI_1010, Cz="Cz").items()
             if c in hc and n.upper() in std_up]
    A = np.c_[np.array([hc[c] for c, _ in pairs]), np.ones(len(pairs))]
    B = np.array([std_up[n] for _, n in pairs])
    M = np.linalg.lstsq(A, B, rcond=None)[0]
    to_std = lambda c: np.r_[hc[c], 1.0] @ M
    rows, todo = [], []
    for i, c in enumerate(CHANNELS):
        n = names.get(c, "").upper()
        if n in voc:
            rows.append(dict(channel=c, roi=ROI_NAMES[ROI_OF[i]], name=n, source="official",
                             distance_mm=round(1000 * float(np.linalg.norm(
                                 to_std(c) - std_up[n])), 1) if n in std_up else np.nan))
        else:
            todo.append((i, c))
    used = {r["name"] for r in rows}
    # old 10-20 aliases share the position of T7 / T8 / P7 / P8 -> never assigned
    aliases = {"T3", "T4", "T5", "T6"}
    cand = [v for v in voc if v in std_up and v not in used and v not in aliases]
    D = np.array([[np.linalg.norm(to_std(c) - std_up[v]) for v in cand] for _, c in todo])
    ri, ci = linear_sum_assignment(D)
    allv = [v for v in voc if v in std_up and v not in aliases]
    for r, k in zip(ri, ci):
        i, c = todo[r]
        name, dist, src = cand[k], float(D[r, k]), "position"
        if dist > 0.030:     # > ~1 electrode spacing: nearest name even if already used
            d_all = [np.linalg.norm(to_std(c) - std_up[v]) for v in allv]
            j = int(np.argmin(d_all))
            name, dist, src = allv[j], float(d_all[j]), "position (shared)"
        rows.append(dict(channel=c, roi=ROI_NAMES[ROI_OF[i]], name=name, source=src,
                         distance_mm=round(1000 * dist, 1)))
    df = pd.DataFrame(rows).set_index("channel").loc[CHANNELS].reset_index()
    os.makedirs(DATA, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def labram_channels():
    """The 50 ROI channels (``CHANNELS`` order) and their LaBraM ``input_chans`` (cls 0 first)."""
    from .gnn_data import labram_vocab
    voc = labram_vocab()
    m = labram_channel_map()
    return list(m.channel), [0] + [voc.index(n) + 1 for n in m.name]


# --------------------------------------------------------------------------------------
# Estimators (torch, GPU)
# --------------------------------------------------------------------------------------

def _wavelet_fft(n_fft, device):
    import torch
    cyc = resolve_n_cycles("auto", FREQS)
    out, halves = [], []
    for f, c in zip(FREQS, cyc):
        w = morlet(float(f), SFREQ, float(c))
        halves.append(len(w) // 2)
        out.append(torch.fft.fft(torch.as_tensor(w, dtype=torch.complex64, device=device),
                                 n=n_fft))
    return out, halves


def plv_epochs(X, device="cuda"):
    """Single-epoch PLV. X float32 ``[E, C, 2500]`` (uV). Returns numpy float32
    ``dyn [E, 81, C, C, 5]`` and ``static [E, 4, C, C, 5]`` (all, post, pre, p300)."""
    import torch
    E, C, T = X.shape
    cyc_max = resolve_n_cycles("auto", FREQS).max()
    n_fft = 1 << int(np.ceil(np.log2(T + 2 * T)))                  # >= T + wavelet length
    wf, halves = _wavelet_fft(n_fft, device)
    members = band_members(FREQS, BANDS5)
    of_bin = {k: b for b, ix in enumerate(members) for k in ix}
    x = torch.as_tensor(X, device=device)
    x = x - x.mean(-1, keepdim=True)
    xf = torch.fft.fft(x.to(torch.complex64), n=n_fft)
    idx = torch.as_tensor(STARTS[:, None] + np.arange(WIN)[None], device=device)   # [W, 100]
    dyn = torch.zeros(E, len(STARTS), C, C, N_BANDS, device=device)
    sta = torch.zeros(E, len(STATIC_ORDER), C, C, N_BANDS, device=device)
    for k in range(len(FREQS)):
        if k not in of_bin:
            continue
        b, nb = of_bin[k], len(members[of_bin[k]])
        z = torch.fft.ifft(xf * wf[k])[..., halves[k]:halves[k] + T]   # 'same' alignment
        u = z / z.abs().clamp_min(1e-30)
        uw = u[:, :, idx].permute(0, 2, 1, 3)                           # [E, W, C, 100]
        g = (uw @ uw.conj().transpose(-1, -2)).abs() / WIN
        dyn[..., b] += g / nb
        for s, name in enumerate(STATIC_ORDER):
            a0, a1 = SPANS[name]
            us = u[:, :, a0:a1]
            sta[:, s, ..., b] += (us @ us.conj().transpose(-1, -2)).abs() / (a1 - a0) / nb
    eye = torch.eye(C, dtype=torch.bool, device=device)
    dyn[:, :, eye] = 0
    sta[:, :, eye] = 0
    del cyc_max
    return dyn.cpu().numpy(), sta.cpu().numpy()


#: Relative ridge of the MVAR fits, identical to ``mvar.fit_mvar`` (main SDTF analysis):
#: lambda = RIDGE_REL * trace(Z'Z) / n_coefficients, per window. Chosen at greenlight 1 after
#: the GCV pilot (``data/ridge_pilot.csv``) turned out uninformative: GCV decreases
#: monotonically down to lambda = 1e-6 because 40 Hz low-passed data sampled at 500 Hz are
#: almost perfectly predictable from 5 lags (effective dof ~ 55 of 245 equations), so the
#: fit is not noise-limited and GCV has no interior minimum.
RIDGE_REL = 1e-6


def _segments_dtf(S, lam=None, order=DTF_ORDER):
    """Ridge-MVAR DTF of segments ``S`` (torch float32 ``[n, C, L]``) -> ``[n, C, C, 5]``
    (source, target, band). ``lam=None``: relative ridge ``RIDGE_REL`` (as the main
    analysis); a number: absolute penalty on the standardised data. Computed in float64."""
    import torch
    n, C, L = S.shape
    S = S.double()
    S = S - S.mean(-1, keepdim=True)
    S = S / S.std(-1, keepdim=True).clamp_min(1e-12)
    Y = S[:, :, order:]                                                  # [n, C, L-p]
    Z = torch.cat([S[:, :, order - k:L - k] for k in range(1, order + 1)], 1)  # [n, pC, L-p]
    G = Z @ Z.transpose(1, 2)
    K = G.shape[-1]
    if lam is None:
        lam_t = RIDGE_REL * torch.diagonal(G, dim1=1, dim2=2).sum(-1) / K   # [n]
    else:
        lam_t = torch.full((n,), float(lam), dtype=G.dtype, device=G.device)
    G = G + lam_t[:, None, None] * torch.eye(K, dtype=G.dtype, device=G.device)
    B = torch.linalg.solve(G, Z @ Y.transpose(1, 2))                    # [n, pC, C]
    A = B.view(n, order, C, C).transpose(-1, -2)                         # [n, p, tgt, src]
    members = band_members(FREQS, BANDS5)
    out = torch.zeros(n, C, C, N_BANDS, device=S.device, dtype=torch.float64)
    eye = torch.eye(C, device=S.device, dtype=torch.complex128)
    lags = torch.arange(1, order + 1, device=S.device, dtype=torch.float64)
    Ac = A.to(torch.complex128)
    for b, ix in enumerate(members):
        for k in ix:
            zf = torch.exp(-2j * np.pi * float(FREQS[k]) * lags / SFREQ)
            Af = eye - (Ac * zf[None, :, None, None]).sum(1)
            H = torch.linalg.inv(Af)                                     # [n, tgt, src]
            P = H.abs() ** 2
            V = torch.sqrt(P / P.sum(-1, keepdim=True))
            out[..., b] += V.transpose(-1, -2) / len(ix)                 # -> (src, tgt)
    d = torch.arange(C, device=S.device)
    out[:, d, d] = 0
    return out.float()


def dtf_epochs(X, lam, device="cuda", chunk=6):
    """Single-epoch ridge-MVAR DTF. X float32 ``[E, C, 2500]``. Same outputs as PLV."""
    import torch
    E, C, T = X.shape
    dyn = np.zeros((E, len(STARTS), C, C, N_BANDS), np.float32)
    sta = np.zeros((E, len(STATIC_ORDER), C, C, N_BANDS), np.float32)
    idx = torch.as_tensor(STARTS[:, None] + np.arange(WIN)[None], device=device)
    for e0 in range(0, E, chunk):
        x = torch.as_tensor(X[e0:e0 + chunk], device=device)
        ne = x.shape[0]
        seg = x[:, :, idx].permute(0, 2, 1, 3).reshape(ne * len(STARTS), C, WIN)
        dyn[e0:e0 + ne] = _segments_dtf(seg, lam).view(ne, len(STARTS), C, C, N_BANDS).cpu()
        for s, name in enumerate(STATIC_ORDER):
            a0, a1 = SPANS[name]
            sta[e0:e0 + ne, s] = _segments_dtf(x[:, :, a0:a1].contiguous(), lam).cpu()
    return dyn, sta


def pilot_ridge(n_rec=6, n_ep=4, grid=None, device="cuda", seed=0):
    """GCV choice of the global ridge penalty on pilot 200 ms windows.

    Windows of ``n_ep`` random epochs from ``n_rec`` random recordings; for each window
    GCV(lambda) = n RSS / (n - df)^2 with df = sum s^2 / (s^2 + lambda) (multi-output,
    shared lambda). Returns (lambda with the lowest median GCV, table)."""
    import torch
    grid = np.logspace(-1, 4, 26) if grid is None else np.asarray(grid)
    rng = np.random.default_rng(seed)
    recs = [(SUBJECTS[i], CONDS6[j]) for i, j in
            zip(rng.choice(14, n_rec, replace=False), rng.choice(6, n_rec))]
    scores = []
    p = DTF_ORDER
    for s, cond in recs:
        X, _ = load_recording_eeg(s, cond)
        sel = rng.choice(len(X), min(n_ep, len(X)), replace=False)
        x = torch.as_tensor(X[sel], device=device)
        idx = torch.as_tensor(STARTS[:, None] + np.arange(WIN)[None], device=device)
        S = x[:, :, idx].permute(0, 2, 1, 3).reshape(-1, N_CH, WIN).double()
        S = S - S.mean(-1, keepdim=True)
        S = S / S.std(-1, keepdim=True)
        Y = S[:, :, p:].transpose(1, 2)                                   # [n, L-p, C]
        Z = torch.cat([S[:, :, p - k:WIN - k] for k in range(1, p + 1)], 1).transpose(1, 2)
        U, sv, _ = torch.linalg.svd(Z, full_matrices=False)               # Z = U s V'
        UtY = U.transpose(1, 2) @ Y
        n = Z.shape[1]
        yy = (Y ** 2).sum((1, 2))
        for lam in grid:
            f = sv ** 2 / (sv ** 2 + lam)
            fit2 = ((f[:, :, None] * UtY) ** 2).sum((1, 2))
            cross = (f[:, :, None] * UtY ** 2).sum((1, 2))
            rss = yy - 2 * cross + fit2
            df = f.sum(1)
            gcv = n * rss / (n - df) ** 2
            scores.append(dict(rec=_rec(s, cond), lam=float(lam),
                               gcv_median=float(gcv.median()), df_median=float(df.median())))
    import pandas as pd
    tab = pd.DataFrame(scores).groupby("lam", as_index=False).agg(
        gcv=("gcv_median", "median"), df=("df_median", "median"))
    return float(tab.loc[tab.gcv.idxmin(), "lam"]), tab


# --------------------------------------------------------------------------------------
# Building the caches
# --------------------------------------------------------------------------------------

def load_recording_eeg(s, cond):
    """50 ROI channels of one recording, float32 uV ``[E, 50, 2500]`` (after rejection)."""
    ep = get_epochs(s, cond[:2], cond[2:], data_dir=DATA_DIR)
    if "E1001" in ep.ch_names:
        ep.rename_channels({"E1001": "Cz"})
    assert ep.get_data().shape[-1] == N_T and abs(ep.tmin - T0) < 1e-9
    return (ep.copy().pick(CHANNELS).get_data() * 1e6).astype(np.float32), ep


def build_eeg_caches(overwrite=False):
    """eeg250 / eeg200 / meta for every recording (fast; LaBraM can start after this).
    Both raw-EEG caches are band-passed 1-40 Hz (the band range of the data considerations)."""
    import mne
    lab_ch, _ = labram_channels()
    lab_idx = [CHANNELS.index(c) for c in lab_ch]
    for s in SUBJECTS:
        for cond in CONDS6:
            if not overwrite and os.path.exists(_path("eeg200", s, cond)):
                continue
            X, ep = load_recording_eeg(s, cond)
            x64 = X.astype(np.float64)
            xbp = mne.filter.filter_data(x64, SFREQ, 1.0, 40.0, verbose=False)   # 1-40 Hz
            x250 = xbp[:, :, 250::2]
            x200 = mne.filter.resample(xbp[:, lab_idx], up=2, down=5, npad="auto", axis=-1)
            _save_npy(_path("eeg250", s, cond), x250.astype(np.float32))
            _save_npy(_path("eeg200", s, cond), (x200[:, :, 100:1000] / 100.0).astype(np.float32))
            os.makedirs(f"{DATA}/meta", exist_ok=True)
            with open(_path("meta", s, cond), "w") as f:
                json.dump(dict(subject=s, cond=cond, n_epochs=len(X),
                               epoch_index=[int(i) for i in ep.selection]), f)
            print(f"eeg {s} {cond}: {len(X)} epochs", flush=True)


def build_conn(lam, overwrite=False, device="cuda"):
    """PLV and DTF tensors of every recording (skips finished recordings)."""
    for s in SUBJECTS:
        for cond in CONDS6:
            if not overwrite and os.path.exists(_path("conn/dtf_static", s, cond)):
                continue
            t0 = _time.perf_counter()
            X, _ = load_recording_eeg(s, cond)
            pd_, ps_ = plv_epochs(X, device)
            _save_npy(_path("conn/plv_dyn", s, cond), pd_.astype(np.float16))
            _save_npy(_path("conn/plv_static", s, cond), ps_)
            dd_, ds_ = dtf_epochs(X, lam, device)
            _save_npy(_path("conn/dtf_dyn", s, cond), dd_.astype(np.float16))
            _save_npy(_path("conn/dtf_static", s, cond), ds_)
            n_ep = len(X)
            del pd_, ps_, dd_, ds_, X
            import torch
            torch.cuda.empty_cache()   # varying epoch counts fragment the cache; keep GPU free
            print(f"conn {s} {cond}: {n_ep} epochs in {_time.perf_counter() - t0:.1f} s, "
                  f"GPU reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB", flush=True)


def build_index():
    import pandas as pd
    rows, gid = [], 0
    for si, s in enumerate(SUBJECTS):
        for cond in CONDS6:
            m = json.load(open(_path("meta", s, cond)))
            for e in range(m["n_epochs"]):
                rows.append(dict(gid=gid, subject=s, subj_idx=si, cond=cond, epoch=e,
                                 epoch_index=m["epoch_index"][e], rec=_rec(s, cond)))
                gid += 1
    df = pd.DataFrame(rows)
    df.to_csv(f"{DATA}/index.csv", index=False)
    return df


def build_subject_means():
    """Mean tensor of each subject over all its epochs of the 6 conditions (float32)."""
    path = f"{DATA}/subject_means.npz"
    if os.path.exists(path):
        return path
    out = {}
    for m in MEASURES:
        for kind in ("dyn", "static"):
            acc = None
            for si, s in enumerate(SUBJECTS):
                tot, n = None, 0
                for cond in CONDS6:
                    a = np.load(_path(f"conn/{m}_{kind}", s, cond), mmap_mode="r")
                    part = a.astype(np.float32).sum(0)
                    tot = part if tot is None else tot + part
                    n += len(a)
                if acc is None:
                    acc = np.zeros((14,) + tot.shape, np.float32)
                acc[si] = tot / n
            out[f"{m}_{kind}"] = acc
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **out)
    replace_retry(tmp, path)
    return path


def build_splits(seed=0):
    """Within-subject split (blocks of consecutive epochs, 60/20/20 per recording, ALL six
    conditions) and the across-subject split (``gnn/subject_split.json``, unchanged)."""
    import pandas as pd
    os.makedirs(SPLITS, exist_ok=True)
    idx = pd.read_csv(f"{DATA}/index.csv", dtype={"subject": str})
    rng = np.random.default_rng(seed)
    split = np.empty(len(idx), object)
    for rec, g in idx.groupby("rec", sort=False):
        nb = int(np.ceil(len(g) / WITHIN_BLOCK))
        order = rng.permutation(nb)
        n_tr = int(round(WITHIN_FRACS[0] * nb))
        n_va = int(round(WITHIN_FRACS[1] * nb))
        lab = np.empty(nb, object)
        lab[order[:n_tr]] = "train"
        lab[order[n_tr:n_tr + n_va]] = "val"
        lab[order[n_tr + n_va:]] = "test"
        split[g.index] = lab[g.epoch.values // WITHIN_BLOCK]
    idx["split"] = split
    idx[["gid", "subject", "cond", "epoch", "split"]].to_csv(f"{SPLITS}/within.csv",
                                                           index=False)
    sp = json.load(open(GNN_SPLIT))
    with open(f"{SPLITS}/across.json", "w") as f:
        json.dump(dict(train=sp["train_codes"], val=sp["val_codes"], test=sp["test_codes"],
                       source=GNN_SPLIT), f, indent=1)


def build_all(device="cuda"):
    os.makedirs(DATA, exist_ok=True)
    t0 = _time.perf_counter()
    build_eeg_caches()
    build_index()              # index + splits first: LaBraM can start from here on
    build_splits()
    pp = f"{DATA}/params.json"
    lam = None                                  # relative ridge RIDGE_REL (see its comment)
    if not os.path.exists(pp):
        gcv_best, tab = pilot_ridge(grid=np.logspace(-6, 4, 41), device=device)
        tab.to_csv(f"{DATA}/ridge_pilot.csv", index=False)
        with open(pp, "w") as f:
            json.dump(dict(
                dtf_ridge="relative", dtf_ridge_rel=RIDGE_REL,
                dtf_ridge_note="lambda = ridge_rel * trace(Z'Z)/K per window, as "
                               "mvar.fit_mvar; GCV pilot monotone (best = grid minimum "
                               f"{gcv_best}), so uninformative",
                dtf_order=DTF_ORDER, sfreq=SFREQ, win_samples=WIN,
                step_s=STEP, k=K_WIN.tolist(), starts=STARTS.tolist(),
                window_centres_s=np.round(WIN_TIMES, 4).tolist(), spans=SPANS,
                eeg250_spans=EEG250_SPANS, labram_patches=LABRAM_PATCHES,
                channels=CHANNELS, rois=ROIS10, bands=BANDS5, freqs=FREQS.tolist(),
                n_cycles=resolve_n_cycles("auto", FREQS).tolist(),
                reject="100 uV p-p (data_io.get_epochs)", erp_removed=False,
                time_cases={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                                for kk, vv in v.items()} for k, v in TIME_CASES.items()}),
                f, indent=1)
    print(f"ridge: relative {RIDGE_REL}", flush=True)
    build_conn(lam, device=device)
    build_subject_means()
    print(f"data done in {(_time.perf_counter() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------------------
# Loading for the models
# --------------------------------------------------------------------------------------

def index():
    import pandas as pd
    return pd.read_csv(f"{DATA}/index.csv", dtype={"subject": str})


def sample_sets(task, cv):
    """Sample table of one task / CV scheme.

    Returns a DataFrame (index rows) with ``set`` in {train, val, test, other} and ``y``
    (1 = SECOND condition of the task, 0 = first, -1 = other conditions; so the models output
    p = P(second condition): ITFW vs SPFW -> ~0 on ITFW, ~1 on SPFW, user convention). ``test`` = task
    conditions of the test subjects (across) or test blocks (within); ``other`` = the four
    remaining conditions of the same test subjects / test blocks (point 10)."""
    import pandas as pd
    idx = index()
    a, b = TASKS[task]
    idx["y"] = np.where(idx.cond == b, 1, np.where(idx.cond == a, 0, -1))
    task_rows = idx.y >= 0
    if cv == "across":
        sp = json.load(open(f"{SPLITS}/across.json"))
        part = np.select([idx.subject.isin(sp["train"]), idx.subject.isin(sp["val"]),
                          idx.subject.isin(sp["test"])], ["train", "val", "test"], "none")
    elif cv == "within":
        w = pd.read_csv(f"{SPLITS}/within.csv")
        part = w.split.values
    else:
        raise ValueError(cv)
    idx["set"] = np.where(task_rows, part, np.where(part == "test", "other", "none"))
    return idx[idx.set != "none"].reset_index(drop=True)


def _rows_by_rec(rows):
    for rec, g in rows.groupby("rec", sort=False):
        s, cond = rec[1:].split("_")
        yield s, cond, g.epoch.values, g.index.values


def load_conn(rows, time_case, measures=("plv", "dtf"), avg=False, centre=True,
              restrict=None):
    """Connectivity of ``rows`` for a time case -> float16 ``[N, T, C, C, M, F]``.

    Subject-centred (mean over all 6 conditions of the subject, label-free) when
    ``centre``. ``avg``: mean over the windows of a dynamic case (T = 1). ``restrict``: dict
    (nodes, bands) to select a sub-tensor (restricted runs)."""
    tc = TIME_CASES[time_case]
    means = np.load(f"{DATA}/subject_means.npz") if centre else None
    nodes = np.arange(N_CH) if restrict is None else np.asarray(restrict["nodes"])
    bands = np.arange(N_BANDS) if restrict is None else np.asarray(restrict["bands"])
    T = 1 if (avg or tc["kind"] == "static") else len(tc["windows"])
    out = np.zeros((len(rows), T, len(nodes), len(nodes), len(measures), len(bands)),
                   np.float16)
    sub = np.ix_(nodes, nodes, bands)
    for mi, m in enumerate(measures):
        mean_all = means[f"{m}_{tc['kind']}"] if centre else None
        for s, cond, eps, pos in _rows_by_rec(rows):
            arr = np.load(_path(f"conn/{m}_{tc['kind']}", s, cond), mmap_mode="r")
            if tc["kind"] == "dyn":
                v = arr[eps][:, tc["windows"]].astype(np.float32)        # [n, T, C, C, F]
                mu = mean_all[SUBJECTS.index(s)][tc["windows"]] if centre else 0
            else:
                v = arr[eps][:, [tc["static"]]].astype(np.float32)
                mu = mean_all[SUBJECTS.index(s)][[tc["static"]]] if centre else 0
            v = v - mu
            v = v[:, :, sub[0], sub[1], sub[2]]
            if avg:
                v = v.mean(1, keepdims=True)
            out[pos, :, :, :, mi] = v.astype(np.float16)
    return out


def load_eeg250(rows, span):
    a0, a1 = EEG250_SPANS[span]
    out = None
    for s, cond, eps, pos in _rows_by_rec(rows):
        v = np.load(_path("eeg250", s, cond), mmap_mode="r")[eps][:, :, a0:a1]
        if out is None:
            out = np.zeros((len(rows),) + v.shape[1:], np.float32)
        out[pos] = v
    return out


def load_eeg200(rows):
    out = None
    for s, cond, eps, pos in _rows_by_rec(rows):
        v = np.load(_path("eeg200", s, cond), mmap_mode="r")[eps]
        if out is None:
            out = np.zeros((len(rows),) + v.shape[1:], np.float32)
        out[pos] = v
    return out


def restriction_nodes(name):
    """Node indices, edge mask ``[n, n]`` (source, target) and band index of a restriction."""
    r = RESTRICTIONS[name]
    rois = list(dict.fromkeys(r["src"] + r["tgt"]))
    rois = [x for x in ROI_NAMES if x in rois]                        # keep ROI-major order
    nodes = np.concatenate([np.arange(10) + 10 * ROI_NAMES.index(x) for x in rois])
    roi_of = ROI_OF[nodes]
    if r["directed"]:
        src = np.isin(roi_of, [ROI_NAMES.index(x) for x in r["src"]])
        tgt = np.isin(roi_of, [ROI_NAMES.index(x) for x in r["tgt"]])
        mask = src[:, None] & tgt[None, :]
    else:
        mask = np.ones((len(nodes), len(nodes)), bool)
    np.fill_diagonal(mask, False)
    return nodes, mask, BAND_NAMES.index(r["band"])


if __name__ == "__main__":
    build_all()
