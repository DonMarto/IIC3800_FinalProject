"""GNN data layer: subject split, cached connectivity / EEG arrays, per-fold preprocessing.

Task: itfw (label 0) vs spfw (label 1), held-out subjects (see ``notes/gnn_notes.md``).

Caches (``<GNN_DIR>/cache``, built once by :func:`build_caches`)
------------------------------------------------------------------
``subject_channel.npz``
    From the pooled (ensemble) SDTF / SPLV of the main analysis: mean over the post-onset
    windows (centre >= 0 s, 325 of 451) -> band average (``features.BANDS``: delta 1-3,
    theta 4-7, alpha 8-12, beta 13-29 Hz bins; the pooled data stop at 29 Hz) ->
    ``sdtf`` / ``splv`` float32 ``[14 subjects, 2 conds, 129, 129, 4]`` (source, target).
    Also ``roi_sdtf`` / ``roi_splv`` ``[14, 2, 5, 5, 4]`` for ``epochwise.ROIS10``
    (mean over electrode pairs, self pairs excluded).
``epoch_channel.npz``
    Single-epoch SPLV (``epochwise``, 129 x 129, 5 bands up to 40 Hz) averaged over the
    post-onset windows of each epoch: ``splv`` float16 ``[N_epochs, 129, 129, 5]``.
    No channel-level single-epoch SDTF exists (not estimable, see ``epochwise``).
``epoch_roi.npz``
    ROIS10 single-epoch SPLV and ROI-signal SDTF (``epochwise``), post-onset mean,
    ``[N_epochs, 5, 5, 5]``.
``eeg_labram.npz``
    The same epochs as raw EEG for LaBraM: the 71 channels whose 10-10/10-05 name is in
    LaBraM's vocabulary, resampled 500 -> 200 Hz, in units of 100 uV (LaBraM convention),
    ``[N_epochs, 71, 1000]`` float32 (5 s = 5 patches of 200 samples).

Epoch order (``meta`` arrays ``subject``, ``cond``, ``epoch``) is identical in the epoch
caches and the EEG cache: ``data_io.get_epochs`` order, subject-major, itfw then spfw.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .data_io import SUBJECTS, get_epochs
from .features import BANDS, HYDROCEL128_NAMES

OUT = "D:/Universidad/2026_2/neuroia/output"
DATA_DIR = "D:/Universidad/2026_2/neuroia/data"
GNN_DIR = f"{OUT}/gnn"
CACHE = f"{GNN_DIR}/cache"
EXTERNAL = "D:/Universidad/2026_2/neuroia/external"
CONDS = ["itfw", "spfw"]                  # label = index
CHANNELS = [f"E{i}" for i in range(1, 129)] + ["Cz"]
BANDS4 = list(BANDS)                      # subject level (pooled data, 1-29 Hz)
BANDS5 = ["delta", "theta", "alpha", "beta", "gamma"]   # epoch level (epochwise, 1-40 Hz)


# --------------------------------------------------------------------------------------
# Subject split (instructions_gnn_v2.md, verbatim recipe; indices 0..13 -> SUBJECTS)
# --------------------------------------------------------------------------------------

def subject_split(path=None):
    """Load the fixed split; create and save it (once) with the recipe of the instructions."""
    path = path or f"{GNN_DIR}/subject_split.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    all_subjects = list(range(14))
    np.random.seed(42)
    test = [int(x) for x in np.random.choice(all_subjects, size=3, replace=False)]
    remaining = [s for s in all_subjects if s not in test]
    val = [int(x) for x in np.random.choice(remaining, size=2, replace=False)]
    train = [s for s in remaining if s not in val]
    split = dict(test=test, val=val, train=train,
                 test_codes=[SUBJECTS[i] for i in test], val_codes=[SUBJECTS[i] for i in val],
                 train_codes=[SUBJECTS[i] for i in train], subjects=SUBJECTS,
                 note="indices into data_io.SUBJECTS; recipe of instructions_gnn_v2.md (seed 42)")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f, indent=1)
    return split


def triplet_splits(n_folds=10, seed=0):
    """Supplementary CV: the 10 held-out triplets of scheme 37 (``schemes.triplet_folds``);
    validation = 2 subjects drawn from the remaining 11 (seeded)."""
    from .schemes import triplet_folds
    rng = np.random.default_rng(seed)
    out = []
    for tri in triplet_folds(SUBJECTS, n_folds=n_folds, size=3, seed=seed):
        test = [SUBJECTS.index(s) for s in tri]
        rest = [i for i in range(14) if i not in test]
        val = sorted(int(x) for x in rng.choice(rest, 2, replace=False))
        out.append(dict(test=test, val=val, train=[i for i in rest if i not in val]))
    return out


# --------------------------------------------------------------------------------------
# LaBraM channel vocabulary
# --------------------------------------------------------------------------------------

def labram_vocab():
    import ast
    import re
    src = open(f"{EXTERNAL}/LaBraM/utils.py", encoding="utf-8").read()
    m = re.search(r"standard_1020 = (\[.*?\])\n", src, re.S)
    return ast.literal_eval(m.group(1).replace("\\\n", ""))


def labram_channels():
    """(HydroCel channels, LaBraM ``input_chans`` incl. cls index 0) for the channels whose
    name (``features.HYDROCEL128_NAMES``, exact match, upper case) is in LaBraM's vocabulary."""
    voc = labram_vocab()
    names = dict(HYDROCEL128_NAMES, Cz="Cz")
    chans = [c for c in CHANNELS if names.get(c, "").upper() in voc]
    return chans, [0] + [voc.index(names[c].upper()) + 1 for c in chans]


# --------------------------------------------------------------------------------------
# Cache builders
# --------------------------------------------------------------------------------------

def _band_avg(V, freqs, bands):
    from .features import band_indices
    return np.stack([V[..., ix].mean(-1) for ix in band_indices(freqs, bands).values()], -1)


def build_subject_cache(path=None, window="post"):
    """Read the pooled SDTF / SPLV of itfw / spfw (post-onset mean, band average).

    ``window="pre"`` (pre-stimulus control, added 2026-11-26): mean over the windows lying
    entirely before onset (centre <= -0.25 s, i.e. data -1.5..0 s) instead of t >= 0;
    separate file ``subject_channel_pre.npz``."""
    from .epochwise import ROIS10, roi_average
    assert window in ("post", "pre")
    path = path or f"{CACHE}/subject_channel{'_pre' if window == 'pre' else ''}.npz"
    if os.path.exists(path):
        return path
    out = {m: np.zeros((14, 2, 129, 129, 4), np.float32) for m in ("sdtf", "splv")}
    for i, s in enumerate(SUBJECTS):
        for c, cond in enumerate(CONDS):
            for m in ("sdtf", "splv"):
                stem = f"{OUT}/{m}/s{s}/{m}_s{s}_{cond}"
                meta = json.load(open(stem + ".json"))
                from .features import CHANNEL_ALIASES
                srcs = [CHANNEL_ALIASES.get(c, c) for c in meta["sources"]]   # s19: E1001 = Cz
                assert srcs == CHANNELS, "unexpected channel order"
                t = np.asarray(meta["times"])
                w = np.where(t >= 0)[0] if window == "post" else                     np.where(t + meta["params"]["window"] / 2 <= 1e-9)[0]
                a = np.load(stem + ".npy", mmap_mode="r")
                mean = np.zeros(a.shape[1:], np.float64)
                for k in range(w[0], w[-1] + 1, 25):          # chunked read
                    mean += a[k:min(k + 25, w[-1] + 1)].sum(0)
                mean /= len(w)
                out[m][i, c] = _band_avg(mean, np.asarray(meta["freqs"]), BANDS)
            print(f"subject cache s{s} {cond}", flush=True)
    roi = {f"roi_{m}": roi_average(np.moveaxis(out[m], -1, 2), CHANNELS, ROIS10)
           .transpose(0, 1, 3, 4, 2) for m in ("sdtf", "splv")}   # [14, 2, 5, 5, 4]
    os.makedirs(CACHE, exist_ok=True)
    np.savez(path, **out, **roi, subjects=np.array(SUBJECTS), conds=np.array(CONDS),
             channels=np.array(CHANNELS), bands=np.array(BANDS4), rois=np.array(list(ROIS10)),
             note=f"pooled SDTF/SPLV, {window}-onset mean, [subject, cond, source, target, band]")
    return path


def build_epoch_caches(path_ch=None, path_roi=None):
    """Post-onset mean per epoch of the single-epoch SPLV (129 x 129) and ROI SPLV / SDTF."""
    path_ch = path_ch or f"{CACHE}/epoch_channel.npz"
    path_roi = path_roi or f"{CACHE}/epoch_roi.npz"
    if os.path.exists(path_ch) and os.path.exists(path_roi):
        return path_ch, path_roi
    os.makedirs(CACHE, exist_ok=True)
    ew = f"{OUT}/epochwise"
    splv, rs, rd, subj, cond, ep = [], [], [], [], [], []
    for i, s in enumerate(SUBJECTS):
        for c, cn in enumerate(CONDS):
            z = np.load(f"{ew}/splv129/s{s}/splv129_s{s}_{cn}.npz")
            w = z["times"] >= 0
            assert list(z["channels"]) == CHANNELS
            v = z["values"]                                     # (E, W, 129, 129, 5) f16
            splv.append(np.stack([v[e][w].astype(np.float32).mean(0) for e in range(len(v))])
                        .astype(np.float16))
            r = np.load(f"{ew}/roi/s{s}/roi_s{s}_{cn}.npz")
            rs.append(r["splv"][:, w].mean(1))
            rd.append(r["sdtf"][:, w].mean(1))
            n = len(v)
            subj += [i] * n
            cond += [c] * n
            ep += list(range(n))
            print(f"epoch cache s{s} {cn}: {n} epochs", flush=True)
    meta = dict(subject=np.array(subj), cond=np.array(cond), epoch=np.array(ep),
                subjects=np.array(SUBJECTS), conds=np.array(CONDS), bands=np.array(BANDS5))
    np.savez(path_ch, splv=np.concatenate(splv), channels=np.array(CHANNELS), **meta)
    np.savez(path_roi, splv=np.concatenate(rs), sdtf=np.concatenate(rd),
             rois=np.array(["LF", "RF", "LT", "RT", "CP"]), **meta)
    return path_ch, path_roi


def build_eeg_cache(path=None, sfreq_out=200.0):
    """Raw EEG epochs for LaBraM (71 vocabulary channels, 200 Hz, units of 100 uV)."""
    import mne
    path = path or f"{CACHE}/eeg_labram.npz"
    if os.path.exists(path):
        return path
    os.makedirs(CACHE, exist_ok=True)
    chans, input_chans = labram_channels()
    X, subj, cond, ep = [], [], [], []
    for i, s in enumerate(SUBJECTS):
        for c, cn in enumerate(CONDS):
            e = get_epochs(s, cn[:2], cn[2:], data_dir=DATA_DIR)
            e.rename_channels({"E1001": "Cz"} if "E1001" in e.ch_names else {})
            d = e.copy().pick(chans).get_data(units="uV")      # (n, 71, 2500)
            d = mne.filter.resample(d, down=e.info["sfreq"] / sfreq_out, npad="auto", axis=-1)
            X.append((d[..., :1000] / 100.0).astype(np.float32))
            n = len(d)
            subj += [i] * n
            cond += [c] * n
            ep += list(range(n))
            print(f"eeg cache s{s} {cn}: {d.shape}", flush=True)
    np.savez(path, eeg=np.concatenate(X), channels=np.array(chans),
             input_chans=np.array(input_chans), subject=np.array(subj), cond=np.array(cond),
             epoch=np.array(ep), sfreq=sfreq_out, tmin=-1.5)
    return path


def build_caches():
    os.makedirs(CACHE, exist_ok=True)
    subject_split()
    build_subject_cache()
    build_epoch_caches()
    build_eeg_cache()


# --------------------------------------------------------------------------------------
# Task data
# --------------------------------------------------------------------------------------

class TaskData:
    """Dense connectivity of every sample + labels + subject indices.

    ``A[m]`` : float32 ``[N, n, n, F]`` (source, target, band) for m in ``measures``.
    ``y`` (0 itfw / 1 spfw), ``subject`` (index into SUBJECTS), ``epoch`` (-1 at subject
    level), ``nodes`` (channel or ROI names), ``bands``.
    """

    def __init__(self, level="subject", space="channel", measure="splv", window="post",
                 permute=None):
        self.level, self.space, self.measure = level, space, measure
        self.window = window
        self.measures = ["sdtf", "splv"] if measure == "both" else [measure]
        if window != "post" and level != "subject":
            raise NotImplementedError("pre-stimulus control only at subject level")
        if level == "subject":
            z = np.load(build_subject_cache(window=window) if window == "pre"
                        else f"{CACHE}/subject_channel.npz")
            key = "" if space == "channel" else "roi_"
            self.A = {m: z[key + m].reshape((28,) + z[key + m].shape[2:]).astype(np.float32)
                      for m in self.measures}
            self.y = np.tile([0, 1], 14)
            self.subject = np.repeat(np.arange(14), 2)
            self.epoch = -np.ones(28, int)
            self.nodes = list(z["channels"] if space == "channel" else z["rois"])
            self.bands = list(z["bands"])
        else:
            if space == "channel":
                if measure != "splv":
                    raise ValueError("Epoch level, channel space: only SPLV exists "
                                     "(single-epoch 129-channel SDTF is not estimable).")
                z = np.load(f"{CACHE}/epoch_channel.npz")
                self.nodes = list(z["channels"])
            else:
                z = np.load(f"{CACHE}/epoch_roi.npz")
                self.nodes = list(z["rois"])
            self.A = {m: z[m].astype(np.float32) for m in self.measures}
            self.y, self.subject, self.epoch = z["cond"], z["subject"], z["epoch"]
            self.bands = list(z["bands"])
        self.n = len(self.y)
        self.permuted = permute is not None
        if permute is not None:
            # Null model (gnn_null.py): within each subject, swap the itfw / spfw labels with
            # probability 0.5 (subject level: the two samples of a subject are swapped).
            if level != "subject":
                raise NotImplementedError("label permutation only at subject level")
            flip = np.random.default_rng(int(permute)).random(14) < 0.5
            self.y = np.where(flip[self.subject], 1 - self.y, self.y)

    def idx(self, subjects):
        return np.where(np.isin(self.subject, subjects))[0]


def center_by_subject(A, subject):
    """Subtract each subject's mean over all its samples (both conditions, label-free)."""
    out = A.copy()
    for s in np.unique(subject):
        k = subject == s
        out[k] -= out[k].mean(0, keepdims=True)
    return out


class Fold:
    """Preprocessed data of one split.

    - ``raw[m]``  : untouched dense arrays (non-negative; topology, BrainGB edge weights).
    - ``Z[m]``    : subject-centred (if ``center``) then z-scored per (source, target, band)
                    with training-sample statistics (instructions step 5; as the schemes'
                    StandardScaler).
    - ``edges``   : (2, E) int64 top-k topology from the training subjects' mean raw
                    connectivity (instructions step 3). SDTF: k strongest outgoing edges per
                    source. SPLV: k strongest per node, symmetrised. Both: union.
    """

    def __init__(self, task, split, center=True, k=None, merge_val=False):
        self.task = task
        self.center = center
        tr = list(split["train"]) + (list(split["val"]) if merge_val else [])
        va = [] if merge_val else list(split["val"])
        self.train_subj, self.val_subj, self.test_subj = tr, va, list(split["test"])
        self.itr, self.iva, self.ite = task.idx(tr), task.idx(va), task.idx(split["test"])
        self.raw = task.A
        self.Z = {}
        for m, A in task.A.items():
            Ac = center_by_subject(A, task.subject) if center else A
            mu = Ac[self.itr].mean(0)
            sd = Ac[self.itr].std(0)
            self.Z[m] = ((Ac - mu) / np.where(sd > 1e-8, sd, 1.0)).astype(np.float32)
            n = A.shape[1]
            self.Z[m][:, np.arange(n), np.arange(n)] = 0.0
        n = len(task.nodes)
        self.k = k if k is not None else (10 if n > 20 else 3)
        self.edges = self._topology()

    def _topology(self, sub=None):
        """Top-k edges; ``sub`` = node indices to restrict to (edges then index ``sub``)."""
        sets = []
        for m in self.task.measures:
            M = self.raw[m][self.itr].mean(axis=(0, 3)).astype(np.float64)
            if sub is not None:
                M = M[np.ix_(sub, sub)]
            np.fill_diagonal(M, -np.inf)
            n = len(M)
            if m == "sdtf":
                src = np.repeat(np.arange(n), self.k)
                dst = np.argsort(-M, axis=1)[:, :self.k].ravel()
                e = set(zip(src.tolist(), dst.tolist()))
            else:
                S = (M + M.T) / 2
                nb = np.argsort(-S, axis=1)[:, :self.k]
                e = {(i, int(j)) for i in range(n) for j in nb[i]}
                e |= {(j, i) for i, j in e}
            sets.append(e)
        edges = sorted(set.union(*sets))
        return np.array(edges, dtype=np.int64).T

    def sub_topology(self, sub):
        """(edges in local indices of ``sub``, edges in global node indices)."""
        e = self._topology(np.asarray(sub))
        return e, np.asarray(sub)[e]

    def edge_attr(self, idx, z=True, edges=None):
        """``[len(idx), E, F_total]``: features of the topology edges (measures concatenated
        along the band axis: SDTF bands then SPLV bands = early fusion). ``edges``: global
        (2, E) node indices (default: the fold topology)."""
        s, d = self.edges if edges is None else edges
        src = self.Z if z else self.raw
        return np.concatenate([src[m][idx][:, s, d, :] for m in self.task.measures], -1)

    def node_profiles(self, idx, z=True):
        """``[len(idx), n, D]`` connection profile of each node (BrainGB "adj" features;
        LaBraM-A tokens): SDTF -> outgoing row and incoming column, SPLV -> row; all bands."""
        src = self.Z if z else self.raw
        parts = []
        for m in self.task.measures:
            A = src[m][idx]                                         # [b, n, n, F]
            parts.append(A.reshape(A.shape[0], A.shape[1], -1))
            if m == "sdtf":
                At = A.transpose(0, 2, 1, 3)
                parts.append(At.reshape(At.shape[0], At.shape[1], -1))
        return np.concatenate(parts, -1).astype(np.float32)

    def node_strength(self, idx):
        """``[len(idx), n, D]`` mean normalised connectivity per node and band (SDTF: out and
        in; SPLV: one), used as sample-specific node features of the GATv2."""
        parts = []
        for m in self.task.measures:
            A = self.Z[m][idx]
            parts.append(A.mean(2))
            if m == "sdtf":
                parts.append(A.mean(1))
        return np.concatenate(parts, -1).astype(np.float32)
