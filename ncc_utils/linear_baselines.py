"""Scheme-30-style linear baselines on the GNN inputs (itfw vs spfw only). Added 2026-11-26.

Why
---
The GNNs use ONE sample per recording (subject level: post-onset mean of the pooled
SDTF / SPLV) or ONE sample per epoch (epoch level: post-onset mean of that epoch's
windows), while the schemes (e.g. 30) use one sample per 0.5 s window. These runs put the
schemes' classifier on exactly the GNN inputs, so the 7 GNN models can be compared with a
linear model on the same data, and with scheme 30.

What scheme 30 is (for reference): itfw vs spfw, features "base" = 5 ROIs (3 electrodes
each, ``features.ROIS``) x 4 bands (``features.BANDS``: 1-4, 4-8, 8-13, 13-30 Hz), one
sample per window, WITHIN-subject CV (5 contiguous time blocks), logistic regression with
C tuned by an inner grouped CV. Its control is 31 (train pre-stimulus, test post).

Classifier: the schemes' own (``schemes._fit`` / ``_estimator``): StandardScaler +
LogisticRegression, C in ``schemes.DEFAULT_CS`` tuned by a grouped inner CV (groups =
subjects across subjects, blocks within subject). Features follow ``features.flatten_features``:
SDTF = all ordered pairs (channel level: off-diagonal; ROI level: R x R incl. within-ROI),
SPLV = strict upper triangle. SDTF+SPLV = concatenation (as the schemes and the GNNs).

Feature sets (``space``)
  subject level (pooled data, post-onset mean per recording, 28 samples):
    roi3        5 ROIs of 3 electrodes (scheme 30's ROIs) x 4 bands  (= scheme 14 + centring)
    channel_freq 129 channels x 29 frequency bins (1-29 Hz, no band averaging)
    channel     129 channels x 4 bands  (GNN subject / channel input)
    roi10       5 ROIs of 10 electrodes (``epochwise.ROIS10``) x 4 bands (GNN subject / ROI input)
  epoch level (epochwise data, post-onset mean per epoch, 889 samples, 5 bands 1-40 Hz):
    channel     129 channels x 5 bands, SPLV only (no single-epoch 129-channel SDTF)
    roi10       ROIS10 x 5 bands (SPLV: ROI average of channel SPLV; SDTF: from ROI signals)
  (no epoch-level frequency-bin data exists: the epochwise data were stored in 5 bands.)

CV (``cv``)
  loso      leave one subject out (as schemes 1-29); subject centring (label-free, all the
            subject's samples of both conditions, as the GNNs)
  fixed     the GNN split (``gnn_data.subject_split``: test s14, s16, s01; train = the other
            11, validation subjects merged into training as for the scratch / frozen GNNs)
  within    epoch level only: per subject, each recording's epochs in 5 contiguous blocks
            (epoch order); block b of both recordings is the test set (scheme 30's design
            with epochs instead of windows); no centring
  pre2post  epoch level only: per subject, train on the epochs' PRE-stimulus means
            (windows ending by onset, centres <= -0.25 s), test on their post-onset means
            (scheme 31's control). Subject level: ``window="pre"`` runs the across-subject
            designs on pre-stimulus means (as the GNN control).

Permutation test (p = (1 + #null >= observed) / (1 + n)), the fold's tuned C reused:
  across subjects: each training subject's labels swapped with probability 0.5 (both
  recordings swapped -> the recording structure is kept); within / pre2post: labels
  swapped per training block (as ``schemes._perm_chunk``).

Outputs: ``D:/Universidad/2026_2/neuroia/output/linear_baselines/``: ``results.csv`` (one
row per run), ``table.csv`` (balanced accuracy +/- sd over folds, p), ``folds/<run>.csv``.
CLI: ``python -m ncc_utils.linear_baselines [--only ID ...] [--n-perm N]``
"""

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
import zlib

import numpy as np

from .gnn_data import CACHE, CHANNELS, OUT, SUBJECTS, CONDS, center_by_subject, subject_split
from .schemes import DEFAULT_CS, _bacc, _estimator, _fit

OUTDIR = f"{OUT}/linear_baselines"
PRE_END = -0.25

# id, level, space, cv, window, measures, n_perm
RUNS = []
for _sp in ("roi3", "channel_freq", "channel", "roi10"):
    for _cv in ("loso", "fixed"):
        RUNS.append((f"S-{_sp}-{_cv}", "subject", _sp, _cv, "post", ("sdtf", "splv", "both"), 500))
for _sp in ("roi3", "channel", "roi10"):
    RUNS.append((f"S-{_sp}-loso-pre", "subject", _sp, "loso", "pre", ("sdtf", "splv", "both"), 500))
for _cv in ("within", "pre2post", "fixed", "loso"):
    RUNS.append((f"E-roi10-{_cv}", "epoch", "roi10", _cv, "post", ("sdtf", "splv", "both"), 200))
for _cv, _n in (("within", 200), ("pre2post", 200), ("fixed", 200), ("loso", 100)):
    RUNS.append((f"E-channel-{_cv}", "epoch", "channel", _cv, "post", ("splv",), _n))


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def build_subject_freq_cache(path=None):
    """Pooled SDTF / SPLV, post-onset mean, all 29 frequency bins: [14, 2, 129, 129, 29]."""
    path = path or f"{CACHE}/subject_channel_freq.npz"
    if os.path.exists(path):
        return path
    from .features import CHANNEL_ALIASES
    out = {m: np.zeros((14, 2, 129, 129, 29), np.float32) for m in ("sdtf", "splv")}
    for i, s in enumerate(SUBJECTS):
        for c, cond in enumerate(CONDS):
            for m in ("sdtf", "splv"):
                stem = f"{OUT}/{m}/s{s}/{m}_s{s}_{cond}"
                meta = json.load(open(stem + ".json"))
                assert [CHANNEL_ALIASES.get(x, x) for x in meta["sources"]] == CHANNELS
                assert len(meta["freqs"]) == 29
                w = np.where(np.asarray(meta["times"]) >= 0)[0]
                a = np.load(stem + ".npy", mmap_mode="r")
                acc = np.zeros(a.shape[1:], np.float64)
                for k in range(w[0], w[-1] + 1, 25):
                    acc += a[k:min(k + 25, w[-1] + 1)].sum(0)
                out[m][i, c] = acc / len(w)
            print(f"freq cache s{s} {cond}", flush=True)
    np.savez(path + ".tmp.npz", **out, freqs=np.arange(1, 30), channels=np.array(CHANNELS))
    os.replace(path + ".tmp.npz", path)
    return path


def build_epoch_pre_caches(path_ch=None, path_roi=None):
    """As ``gnn_data.build_epoch_caches`` but the mean over the PRE-stimulus windows
    (centres <= -0.25 s, i.e. windows ending by onset) of each epoch."""
    from .gnn_data import BANDS5
    path_ch = path_ch or f"{CACHE}/epoch_channel_pre.npz"
    path_roi = path_roi or f"{CACHE}/epoch_roi_pre.npz"
    if os.path.exists(path_ch) and os.path.exists(path_roi):
        return path_ch, path_roi
    ew = f"{OUT}/epochwise"
    ch, rs, rd, subj, cond = [], [], [], [], []
    for i, s in enumerate(SUBJECTS):
        for c, cn in enumerate(CONDS):
            z = np.load(f"{ew}/splv129/s{s}/splv129_s{s}_{cn}.npz")
            w = z["times"] <= PRE_END + 1e-9
            v = z["values"]
            ch.append(np.stack([v[e][w].astype(np.float32).mean(0) for e in range(len(v))])
                      .astype(np.float16))
            r = np.load(f"{ew}/roi/s{s}/roi_s{s}_{cn}.npz")
            rs.append(r["splv"][:, w].mean(1))
            rd.append(r["sdtf"][:, w].mean(1))
            subj += [i] * len(v)
            cond += [c] * len(v)
            print(f"epoch pre cache s{s} {cn}: {len(v)} epochs, {w.sum()} windows", flush=True)
    meta = dict(subject=np.array(subj), cond=np.array(cond), bands=np.array(BANDS5))
    np.savez(path_ch + ".tmp.npz", splv=np.concatenate(ch), **meta)
    os.replace(path_ch + ".tmp.npz", path_ch)
    np.savez(path_roi + ".tmp.npz", splv=np.concatenate(rs), sdtf=np.concatenate(rd), **meta)
    os.replace(path_roi + ".tmp.npz", path_roi)
    return path_ch, path_roi


def _flatten(A, measure, roi):
    """A: [N, n, n, B] -> [N, features] (schemes' convention)."""
    n = A.shape[1]
    if measure == "splv":
        iu = np.triu_indices(n, 1)
        return A[:, iu[0], iu[1], :].reshape(len(A), -1)
    if roi:
        return A.reshape(len(A), -1)
    off = ~np.eye(n, dtype=bool)
    return A[:, off, :].reshape(len(A), -1)


def load(level, space, window="post"):
    """Returns ({measure: [N, n, n, B] float32}, y, subject, epoch)."""
    from .epochwise import roi_average
    from .features import ROIS, roi_channels
    if level == "subject":
        if space == "channel_freq":
            assert window == "post"
            z = np.load(build_subject_freq_cache())
            A = {m: z[m] for m in ("sdtf", "splv")}
        else:
            z = np.load(f"{CACHE}/subject_channel{'_pre' if window == 'pre' else ''}.npz")
            if space == "roi10":
                A = {m: z[f"roi_{m}"] for m in ("sdtf", "splv")}
            elif space == "channel":
                A = {m: z[m] for m in ("sdtf", "splv")}
            elif space == "roi3":
                r3 = roi_channels(ROIS)
                A = {m: np.moveaxis(roi_average(np.moveaxis(z[m], -1, -3).astype(np.float64),
                                                CHANNELS, r3), -3, -1) for m in ("sdtf", "splv")}
            else:
                raise ValueError(space)
        A = {m: a.reshape((28,) + a.shape[2:]).astype(np.float32) for m, a in A.items()}
        return A, np.tile([0, 1], 14), np.repeat(np.arange(14), 2), -np.ones(28, int)
    # epoch level
    post = window == "post"
    if space == "channel":
        z = np.load(f"{CACHE}/epoch_channel.npz" if post else build_epoch_pre_caches()[0])
        A = {"splv": z["splv"]}
    elif space == "roi10":
        z = np.load(f"{CACHE}/epoch_roi.npz" if post else build_epoch_pre_caches()[1])
        A = {m: z[m] for m in ("sdtf", "splv")}
    else:
        raise ValueError(space)
    ref = np.load(f"{CACHE}/epoch_roi.npz")          # epoch numbering (same order in all caches)
    assert np.array_equal(z["subject"], ref["subject"]) and np.array_equal(z["cond"], ref["cond"])
    return A, ref["cond"].astype(int), ref["subject"].astype(int), ref["epoch"].astype(int)


def features(A, measure, space):
    ms = ["sdtf", "splv"] if measure == "both" else [measure]
    roi = space.startswith("roi")
    return np.concatenate([_flatten(A[m].astype(np.float32), m, roi) for m in ms], 1)


# --------------------------------------------------------------------------------------
# CV
# --------------------------------------------------------------------------------------

def _blocks(subject, cond, epoch, n_blocks=5):
    """Block index of each epoch: 5 contiguous blocks per recording (epoch order)."""
    b = np.zeros(len(epoch), int)
    for s in np.unique(subject):
        for c in (0, 1):
            k = np.where((subject == s) & (cond == c))[0]
            k = k[np.argsort(epoch[k])]
            b[k] = np.minimum((np.arange(len(k)) * n_blocks) // len(k), n_blocks - 1)
    return b


def splits(cv, y, subject, epoch):
    """Yield (fold, train idx, test idx, inner groups for the train idx, X source)."""
    if cv == "loso":
        for s in np.unique(subject):
            tr, te = np.where(subject != s)[0], np.where(subject == s)[0]
            yield SUBJECTS[s], tr, te, subject[tr], "post"
    elif cv == "fixed":
        test = subject_split()["test"]
        tr = np.where(~np.isin(subject, test))[0]
        te = np.where(np.isin(subject, test))[0]
        yield "fixed", tr, te, subject[tr], "post"
    elif cv in ("within", "pre2post"):
        blk = _blocks(subject, y, epoch)
        for s in np.unique(subject):
            if cv == "pre2post":
                k = np.where(subject == s)[0]
                yield f"{SUBJECTS[s]}|pre2post", k, k, blk[k], "pre"
                continue
            for b in range(5):
                tr = np.where((subject == s) & (blk != b))[0]
                te = np.where((subject == s) & (blk == b))[0]
                yield f"{SUBJECTS[s]}|b{b}", tr, te, blk[tr], "post"
    else:
        raise ValueError(cv)


def _perm_labels(rng, y, units):
    flip = {u: rng.random() < 0.5 for u in np.unique(units)}
    f = np.array([flip[u] for u in units])
    return np.where(f, 1 - y, y)


def _perm_fold(Xtr, ytr, units, Xte, yte, C, seeds):
    from sklearn.exceptions import ConvergenceWarning
    out = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        yp = _perm_labels(rng, ytr, units)
        if len(np.unique(yp)) < 2:
            yp = 1 - ytr if len(np.unique(1 - ytr)) == 2 else ytr
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            m = _estimator("lr", C).fit(Xtr, yp)
        out.append(_bacc(yte, m.predict(Xte)))
    return out


def run(run_id, level, space, cv, window, measure, n_perm, n_jobs=-1, verbose=True):
    from joblib import Parallel, delayed
    t0 = time.time()
    A, y, subject, epoch = load(level, space, window)
    Apre = load(level, space, "pre")[0] if cv == "pre2post" else None
    X = {"post": features(A, measure, space)}
    if Apre is not None:
        X["pre"] = features(Apre, measure, space)
    del A, Apre
    if cv in ("loso", "fixed"):                       # label-free subject centring (GNNs)
        X = {k: center_by_subject(v, subject) for k, v in X.items()}
    rows, perm = [], []
    for f, (fold, tr, te, groups, src) in enumerate(splits(cv, y, subject, epoch)):
        Xtr, Xte = X[src][tr], X["post"][te]
        model, C = _fit("lr", Xtr, y[tr], groups, DEFAULT_CS, n_jobs)
        rows.append(dict(fold=fold, n_train=len(tr), n_test=len(te), C=C,
                         bacc=_bacc(y[te], model.predict(Xte))))
        units = subject[tr] if cv in ("loso", "fixed") else groups
        chunks = np.array_split(np.arange(n_perm), min(n_perm, 16))
        res = Parallel(n_jobs=n_jobs)(delayed(_perm_fold)(
            Xtr, y[tr], units, Xte, y[te], C, [zlib.crc32(f"{run_id}|{measure}|{f}|{int(p)}".encode())
                                               for p in ch]) for ch in chunks)
        perm.append(np.concatenate(res))
        if verbose:
            print(f"  {run_id} {measure} {fold}: bacc {rows[-1]['bacc']:.3f} C={C}", flush=True)
    import pandas as pd
    folds = pd.DataFrame(rows)
    null = np.mean(perm, 0)                           # mean over folds, per permutation
    obs = float(folds.bacc.mean())
    os.makedirs(f"{OUTDIR}/folds", exist_ok=True)
    folds.to_csv(f"{OUTDIR}/folds/{run_id}_{measure}.csv", index=False)
    return dict(run=run_id, level=level, space=space, cv=cv, window=window, measure=measure,
                n_features=int(X["post"].shape[1]), n_samples=int(len(y)), n_folds=len(folds),
                bacc=obs, bacc_sd_folds=float(folds.bacc.std(ddof=0)),
                null_mean=float(null.mean()), null_sd=float(null.std()),
                p=float((1 + (null >= obs).sum()) / (1 + n_perm)), n_perm=n_perm,
                C_median=float(np.median(folds.C)), seconds=round(time.time() - t0, 1))


def write_table():
    import pandas as pd
    df = pd.read_csv(f"{OUTDIR}/results.csv")
    df["cell"] = df.apply(lambda r: f"{r.bacc:.2f} +/- {r.bacc_sd_folds:.2f} (p={r.p:.3f})", axis=1)
    tab = df.pivot_table(index=["level", "space", "cv", "window"], columns="measure",
                         values="cell", aggfunc="first")
    tab.to_csv(f"{OUTDIR}/table.csv")
    return tab


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--n-perm", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(OUTDIR, exist_ok=True)
    path = f"{OUTDIR}/results.csv"
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["run", "measure"])
    for run_id, level, space, cv, window, measures, n_perm in RUNS:
        if a.only and run_id not in a.only:
            continue
        for m in measures:
            if not a.overwrite and ((done.run == run_id) & (done.measure == m)).any():
                continue
            print(f"RUN {run_id} {m}", flush=True)
            try:
                r = run(run_id, level, space, cv, window, m, a.n_perm or n_perm)
            except Exception:                                    # noqa: BLE001
                import traceback
                print("  FAILED", flush=True)
                traceback.print_exc()
                continue
            print(f"  -> bacc {r['bacc']:.3f} (null {r['null_mean']:.3f}) p {r['p']:.3f} "
                  f"({r['seconds']} s)", flush=True)
            done = pd.concat([done[~((done.run == run_id) & (done.measure == m))],
                              pd.DataFrame([r])], ignore_index=True)
            done.to_csv(path, index=False)
            write_table()
    if os.path.exists(path):
        print(write_table().to_string(), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
