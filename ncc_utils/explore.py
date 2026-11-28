"""Exploration helpers: load saved results (main analysis, schemes, feature tables) and
make custom plots, including head plots of the ROIs and of ROI-pair values.

Nothing here recomputes anything: every function reads files written by
``features`` / ``classification`` / ``stats`` / ``schemes`` (only the needed columns /
files), so it is cheap to call from a notebook.
"""
import json
import os

import numpy as np

from .features import BANDS, ROIS, ROIS_EXTENDED, CHANNEL_ALIASES, roi_channels

OUT_ROOT = "D:/Universidad/2026_2/neuroia/output"

#: Categorical colours for ROIs (colour-blind friendly, distinct on white).
ROI_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
               "#56B4E9", "#882255", "#117733", "#555555"]
#: Colours for the six conditions (language hue, backward = lighter).
COND_COLORS = {"itfw": "#0072B2", "itbw": "#7FB8D8", "spfw": "#D55E00", "spbw": "#EAAE80",
               "jafw": "#009E73", "jabw": "#80CEB9"}


def paths(out_root=OUT_ROOT):
    """Where everything lives on disk."""
    return dict(
        out_root=out_root,
        result=f"{out_root}/result",                                  # main analysis
        classification=f"{out_root}/result/classification",
        band_stats=f"{out_root}/result/band_stats",
        schemes=f"{out_root}/schemes",
        cache=f"{out_root}/features_cache/roi_spectra",
        tables=f"{out_root}/features_cache/tables",
        sdtf=f"{out_root}/sdtf", splv=f"{out_root}/splv",
    )


# --------------------------------------------------------------------------------------
# Head / montage
# --------------------------------------------------------------------------------------

_POS_CACHE = {}


def hydrocel_info():
    """``mne.Info`` with the 129 HydroCel channels and the GSN-HydroCel-129 montage."""
    import mne
    montage = mne.channels.make_standard_montage("GSN-HydroCel-129")
    info = mne.create_info(montage.ch_names, 250.0, "eeg")
    info.set_montage(montage)
    return info


def sensor_positions():
    """DataFrame (channel, x, y): 2-D head-plot positions of the HydroCel channels, exactly
    as ``mne.viz.plot_sensors`` draws them (so they line up with its head outline)."""
    import pandas as pd
    import matplotlib.pyplot as plt
    import mne
    if "pos" not in _POS_CACHE:
        info = hydrocel_info()
        fig, ax = plt.subplots()
        mne.viz.plot_sensors(info, kind="topomap", axes=ax, show=False)
        xy = ax.collections[0].get_offsets()
        plt.close(fig)
        _POS_CACHE["pos"] = pd.DataFrame(dict(channel=info.ch_names, x=xy[:, 0], y=xy[:, 1]))
    return _POS_CACHE["pos"].copy()


def roi_colors(rois=None, palette=None):
    """``{roi: colour}`` (fixed order, so a ROI keeps its colour across plots)."""
    rois = ROIS if rois is None else rois
    order = list(ROIS_EXTENDED) + [r for r in rois if r not in ROIS_EXTENDED]
    palette = ROI_PALETTE if palette is None else palette
    return {r: palette[order.index(r) % len(palette)] for r in rois}


def _head(ax, pointsize=12, sensor_color="0.75"):
    """Draw the head outline and all sensors (grey) on ``ax``; returns positions."""
    import mne
    mne.viz.plot_sensors(hydrocel_info(), kind="topomap", axes=ax, show=False,
                         pointsize=pointsize)
    ax.collections[0].set_color(sensor_color)
    ax.collections[0].set_zorder(1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return sensor_positions().set_index("channel")


def electrode_name(ch, style="1010"):
    """Display name of a HydroCel channel.

    style "egi" (or True) -> "E28"; "1010" -> its 10-10/10-05 name (official EGI equivalent,
    ``features.HYDROCEL128_EGI_1010``, else the nearest name of the 10-05 layout,
    ``features.HYDROCEL128_1005_EXTRA``) or the E number if it has none; "official" -> only
    the official EGI names; "both" -> name over the E number."""
    from .features import HYDROCEL128_EGI_1010, HYDROCEL128_NAMES
    ch = CHANNEL_ALIASES.get(ch, ch)
    table = HYDROCEL128_EGI_1010 if style == "official" else HYDROCEL128_NAMES
    name = table.get(ch)
    if style in (True, "egi") or name is None or name == ch:
        return ch
    return name if style in ("1010", "official") else f"{name}\n{ch}"


def electrode_table():
    """DataFrame for all 129 HydroCel channels: channel, name ('' if none), source
    ("EGI" official equivalent / "nearest" 10-05 layout name / ""), distance_mm (to the
    fitted standard position, nearest-names only), x, y (head-plot position)."""
    from .features import HYDROCEL128_EGI_1010, HYDROCEL128_1005_EXTRA, HYDROCEL128_NAMES
    pos = sensor_positions()
    pos.insert(1, "name", pos.channel.map(HYDROCEL128_NAMES).fillna(""))
    pos.insert(2, "source", ["EGI" if c in HYDROCEL128_EGI_1010 else
                             "nearest" if c in HYDROCEL128_1005_EXTRA else ""
                             for c in pos.channel])
    pos.insert(3, "distance_mm", pos.channel.map(
        {k: v[1] for k, v in HYDROCEL128_1005_EXTRA.items()}))
    return pos


def plot_rois(rois=None, ax=None, colors=None, labels="both", show_all_names=False,
              title=None, legend=True, fontsize=8):
    """Head with the ROI electrodes coloured by ROI; labels in the same colour.

    labels : "both" ("F3 / E24"), "1010" ("F3"), "egi" ("E24") or None.
    show_all_names : also write the (grey) name of every other electrode: True / "egi"
        (E numbers), "1010" (10-10 / 10-05 name, E number where there is none), "official"
        (official EGI equivalents only) or "both" (name over the E number). See
        :func:`electrode_name`.
    """
    import matplotlib.pyplot as plt
    rois = ROIS if rois is None else rois
    colors = roi_colors(rois) if colors is None else colors
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    pos = _head(ax)
    chans = roi_channels(rois)
    radius = np.linalg.norm(pos[["x", "y"]].to_numpy(), axis=1).max()
    centre = np.zeros(2)
    used, pts = set(), []
    for r, labs in rois.items():
        chs = [CHANNEL_ALIASES.get(c, c) for c in chans[r]]
        xy = pos.loc[chs, ["x", "y"]].to_numpy()
        rc = xy.mean(0)
        for lab, ch, p in zip(labs, chs, xy):
            used.add(ch)
            ax.scatter(*p, s=90, color=colors[r], edgecolor="k", linewidth=0.6, zorder=3,
                       label=r if lab == labs[0] else None)
            text = {"both": f"{lab}\n{ch}", "1010": lab, "egi": ch}.get(labels)
            if text:
                # initial direction: away from the ROI centre and from the head centre
                d = (p - rc) / (np.abs(xy - rc).max() + 1e-12) + 0.6 * (p - centre) / (
                    np.linalg.norm(p - centre) + 1e-12)
                d = d / (np.linalg.norm(d) + 1e-12)
                pts.append([p, p + 0.13 * radius * d, text, colors[r]])
    if pts:
        # simple repulsion between label positions (and from all ROI electrodes)
        lab_xy = np.array([q[1] for q in pts])
        anchors = np.array([q[0] for q in pts])
        sx, sy = (0.17 if labels == "both" else 0.13) * radius, (0.13 if labels == "both"
                                                                 else 0.07) * radius
        for _ in range(300):
            moved = False
            for i in range(len(lab_xy)):
                for other in np.vstack([np.delete(lab_xy, i, 0), anchors]):
                    v = lab_xy[i] - other
                    e = (v[0] / sx) ** 2 + (v[1] / sy) ** 2
                    if e < 1:
                        step = (v if np.linalg.norm(v) > 1e-9 else np.array([0, 1e-3]))
                        lab_xy[i] += 0.08 * (1 - e) * step / (np.sqrt(e) + 0.05)
                        moved = True
            if not moved:
                break
        for (p, _, text, c), q in zip(pts, lab_xy):
            ax.annotate(text, p, xytext=q, textcoords="data", ha="center", va="center",
                        fontsize=fontsize, color=c, fontweight="bold", zorder=4,
                        linespacing=0.9,
                        bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.4),
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.6, shrinkA=0,
                                        shrinkB=4))
    if show_all_names:
        for ch, (x, y) in pos[["x", "y"]].iterrows():
            if ch not in used:
                ax.annotate(electrode_name(ch, show_all_names), (x, y), xytext=(0, 3),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=fontsize - 3, color="0.55", zorder=2, linespacing=0.85)
    if legend:
        names = {"LF": "left frontal", "RF": "right frontal", "LT": "left temporal",
                 "RT": "right temporal", "CP": "central-parietal", "LC": "left central",
                 "RC": "right central", "FM": "frontal midline", "OC": "occipital"}
        h, l = ax.get_legend_handles_labels()
        ax.legend(h, [f"{x}: {names.get(x, x)}" for x in l], loc="upper left",
                  bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=fontsize + 1)
    if title:
        ax.set_title(title)
    return ax


def add_colorbar(fig, axs, vmax, cmap="RdBu_r", label="", signed=True, shrink=0.6):
    """One colorbar shared by a grid of :func:`plot_roi_network` axes (call those with
    ``colorbar=False`` and the same ``vmax``), so every panel keeps the same size."""
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors as mcolors
    norm = mcolors.Normalize(-vmax if signed else 0, vmax)
    return fig.colorbar(cm.ScalarMappable(norm=norm, cmap=plt.get_cmap(cmap)),
                        ax=np.ravel(axs).tolist(), shrink=shrink, label=label)


def roi_centroids(rois=None):
    """DataFrame (roi -> x, y): mean head-plot position of each ROI's electrodes."""
    import pandas as pd
    rois = ROIS if rois is None else rois
    pos = sensor_positions().set_index("channel")
    chans = roi_channels(rois)
    return pd.DataFrame({r: pos.loc[[CHANNEL_ALIASES.get(c, c) for c in chans[r]],
                                    ["x", "y"]].mean() for r in rois}).T


def feature_matrix(values, measure, band, rois=None):
    """R x R DataFrame (rows = from / first ROI, cols = to / second ROI) from a Series
    indexed by feature names (coefficients, mean differences, a features row...).
    SPLV (undirected) is filled symmetrically; missing pairs are NaN."""
    import pandas as pd
    rois = list(ROIS if rois is None else rois)
    m = pd.DataFrame(np.nan, index=rois, columns=rois)
    sep = "->" if measure == "sdtf" else "-"
    for a in rois:
        for b in rois:
            name = f"{measure}_{band}_{a}{sep}{b}"
            if name in values.index:
                m.loc[a, b] = values[name]
                if measure == "splv":
                    m.loc[b, a] = values[name]
    return m


def plot_roi_network(matrix, directed=None, ax=None, cmap="RdBu_r", vmax=None,
                     threshold=None, title=None, colorbar=True, label=None, rois=None):
    """ROI-pair values drawn on the head: one line (SPLV) or curved arrow (SDTF) per pair,
    coloured by value; within-ROI values are the fill of the ROI disc.

    matrix : R x R DataFrame from :func:`feature_matrix` (or any with ROI labels).
    threshold : hide pairs with |value| below it.
    """
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors as mcolors
    from matplotlib.patches import FancyArrowPatch
    rois = list(matrix.index) if rois is None else rois
    directed = (not np.allclose(matrix.fillna(0), matrix.fillna(0).T)) if directed is None \
        else directed
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    _head(ax, sensor_color="0.88")
    cen = roi_centroids({r: (ROIS_EXTENDED.get(r) or ROIS[r]) for r in rois})
    vals = matrix.to_numpy(float)
    vmax = np.nanmax(np.abs(vals)) if vmax is None else vmax
    vmax = vmax if vmax and np.isfinite(vmax) else 1.0
    signed = np.nanmin(vals) < 0
    norm = mcolors.Normalize(-vmax if signed else 0, vmax)
    cmap = plt.get_cmap(cmap if signed else ("viridis" if cmap == "RdBu_r" else cmap))
    for i, a in enumerate(rois):
        for j, b in enumerate(rois):
            v = vals[i, j]
            if i == j or not np.isfinite(v) or (not directed and j < i):
                continue
            if threshold is not None and abs(v) < threshold:
                continue
            p, q = cen.loc[a].to_numpy(), cen.loc[b].to_numpy()
            w = 1 + 5 * abs(v) / vmax
            if directed:
                ax.add_patch(FancyArrowPatch(p, q, connectionstyle="arc3,rad=0.18",
                                             arrowstyle="-|>", mutation_scale=12 + 2 * w,
                                             lw=w, color=cmap(norm(v)), zorder=2,
                                             shrinkA=14, shrinkB=14))
            else:
                ax.plot(*zip(p, q), lw=w, color=cmap(norm(v)), zorder=2,
                        solid_capstyle="round")
    for i, r in enumerate(rois):
        v = vals[i, i]
        face = cmap(norm(v)) if np.isfinite(v) else "white"
        ax.scatter(*cen.loc[r], s=520, color=face, edgecolor=roi_colors(rois)[r],
                   linewidth=2.5, zorder=3)
        ax.annotate(r, cen.loc[r], ha="center", va="center", fontsize=8, fontweight="bold",
                    zorder=4, color="k")
    if colorbar:
        plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6,
                     label=label or "")
    if title:
        ax.set_title(title)
    return ax


# --------------------------------------------------------------------------------------
# Loading results
# --------------------------------------------------------------------------------------

def load_feature_table(features="base", columns=None, measures=None, tmin=None, tmax=None,
                       subjects=None, out_root=OUT_ROOT):
    """Window-level feature table. ``features``: "base" (5 ROIs x 4 bands, the main
    analysis), "extended" (9 ROIs) or "fine" (6 bands); only requested columns are read."""
    from .features import load_features
    p = paths(out_root)
    d = p["result"] if features == "base" else f"{p['tables']}/{features}"
    return load_features(d, columns=columns, measures=measures, tmin=tmin, tmax=tmax,
                         subjects=subjects)


def list_features(features="base", out_root=OUT_ROOT):
    """Feature metadata (name, measure, band, roi_from, roi_to, directed)."""
    import pandas as pd
    p = paths(out_root)
    d = p["result"] if features == "base" else f"{p['tables']}/{features}"
    return pd.read_csv(f"{d}/features/feature_info.csv")


def load_main(problem, model="SDTF+SPLV", what="summary", out_root=OUT_ROOT):
    """A file of the main classification: problem in {"6class", "fw_vs_bw",
    "it_vs_nonit"}; what in {"summary", "folds", "predictions", "coefficients",
    "confusion", "permutations"}. Also problem="all" -> classification/summary.csv."""
    import pandas as pd
    from .classification import model_slug
    c = paths(out_root)["classification"]
    if problem == "all":
        return pd.read_csv(f"{c}/summary.csv")
    d = f"{c}/{problem}/{model_slug(model)}"
    if what == "summary":
        with open(f"{d}/summary.json", encoding="utf-8") as fh:
            return json.load(fh)
    return pd.read_csv(f"{d}/{what}.csv", dtype={"subject": str})


def load_band_stats(what="wilcoxon", out_root=OUT_ROOT):
    """Step 4 tables: "wilcoxon", "feature_values" or "feature_values_wide"."""
    import pandas as pd
    return pd.read_csv(f"{paths(out_root)['band_stats']}/{what}.csv", dtype={"subject": str})


def schemes_summary(out_root=OUT_ROOT):
    """One row per finished scheme (same as page 1 of schemes_report.pdf)."""
    from .schemes import summary_table
    return summary_table(paths(out_root)["schemes"])


def load_scheme(key, what="results", model=None, out_root=OUT_ROOT):
    """A saved file of a scheme (key = id, name or "NN_name").

    what : "spec", "summary" (dicts), "results", "folds", "predictions",
           "condition_scores", or "permutations" (needs ``model``; the null distribution,
           one column per test set).
    """
    import pandas as pd
    from .schemes import get_scheme, scheme_dir, _slug
    spec = get_scheme(key)
    d = scheme_dir(paths(out_root)["schemes"], spec)
    if what in ("spec", "summary"):
        with open(f"{d}/{what}.json", encoding="utf-8") as fh:
            return json.load(fh)
    if what == "permutations":
        if model is None:
            raise ValueError("permutations need model=")
        return pd.read_csv(f"{d}/permutations_{_slug(model)}.csv")
    return pd.read_csv(f"{d}/{what}.csv", dtype={"subject": str, "fold": str})


# --------------------------------------------------------------------------------------
# Derived quantities
# --------------------------------------------------------------------------------------

def condition_timecourse(df, feature, by="label"):
    """Mean and SEM across subjects of ``feature`` per (group, time). Each subject is
    first averaged within the group, so every subject counts once."""
    g = df.groupby([by, "subject", "time"])[feature].mean().reset_index()
    out = g.groupby([by, "time"])[feature].agg(["mean", "sem", "count"]).reset_index()
    return out


def accuracy_over_time(pred):
    """Balanced accuracy per (model, test, time), averaged over held-out subjects, from a
    scheme's predictions table."""
    import pandas as pd
    p = pred.assign(hit=(pred.y_true == pred.y_pred).astype(float))
    rec = p.groupby(["model", "test", "subject", "time", "y_true"])["hit"].mean()
    bacc = rec.groupby(["model", "test", "subject", "time"]).mean()
    return (bacc.groupby(["model", "test", "time"]).agg(["mean", "sem"]).reset_index()
            .rename(columns={"mean": "bacc", "sem": "sem"}))


def coefficient_matrix(problem="fw_vs_bw", model="SDTF+SPLV", measure="sdtf", band="theta",
                       column=None, out_root=OUT_ROOT):
    """R x R matrix of the main analysis' mean LR coefficients (z-scored features, so
    comparable across features). ``column`` picks the class for 6class, e.g.
    "coef_spfw_mean"; default = the first coefficient column."""
    coef = load_main(problem, model, "coefficients", out_root).set_index("feature")
    column = column or [c for c in coef.columns if c.endswith("_mean")][0]
    return feature_matrix(coef[column], measure, band)


# --------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------

def _smooth(y, k):
    if k is None or k <= 1:
        return np.asarray(y)
    y, w = np.asarray(y, float), np.ones(k)       # edge-normalised running mean
    return np.convolve(y, w, mode="same") / np.convolve(np.ones_like(y), w, mode="same")


def plot_feature_timecourse(df, feature, by="label", groups=None, ax=None, smooth=1,
                            colors=None, onset=True):
    """Mean +/- SEM (across subjects) of one feature over time, one line per group."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    tc = condition_timecourse(df, feature, by)
    colors = COND_COLORS if colors is None else colors
    for gname in groups or sorted(tc[by].unique()):
        d = tc[tc[by] == gname].sort_values("time")
        m, s = _smooth(d["mean"], smooth), _smooth(d["sem"], smooth)
        line, = ax.plot(d.time, m, label=gname, color=colors.get(gname))
        ax.fill_between(d.time, m - s, m + s, alpha=0.2, color=line.get_color(), lw=0)
    if onset:
        ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("window centre (s)")
    ax.set_ylabel(feature)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    return ax


def plot_null(key, model="SDTF+SPLV", test=None, ax=None, out_root=OUT_ROOT):
    """Permutation null of a scheme with the observed score and the 95th percentile."""
    import matplotlib.pyplot as plt
    res = load_scheme(key, "results", out_root=out_root)
    res = res[res.model == model]
    test = test or res.test.iloc[0]
    row = res[res.test == test].iloc[0]
    null = load_scheme(key, "permutations", model=model, out_root=out_root)[test]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(null, bins=40, color="0.7")
    ax.axvline(row.bacc, color="C3", lw=2, label=f"observed {row.bacc:.3f} (p={row.p:.3f})")
    ax.axvline(row.null_95, color="k", ls="--", lw=1, label=f"null 95% {row.null_95:.3f}")
    ax.set_xlabel("balanced accuracy")
    ax.set_title(f"{load_scheme(key, 'spec', out_root=out_root)['key']}: {model}, test {test}",
                 fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    return ax


def plot_accuracy_time(key, model="SDTF+SPLV", tests=None, ax=None, smooth=9,
                       out_root=OUT_ROOT):
    """Balanced accuracy of held-out windows over time (mean +/- SEM over subjects)."""
    import matplotlib.pyplot as plt
    pred = load_scheme(key, "predictions", out_root=out_root)
    acc = accuracy_over_time(pred[pred.model == model])
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.5))
    for t in tests or acc.test.unique():
        d = acc[acc.test == t].sort_values("time")
        m, s = _smooth(d.bacc, smooth), _smooth(d["sem"], smooth)
        line, = ax.plot(d.time, m, label=f"test {t}")
        ax.fill_between(d.time, m - s, m + s, alpha=0.2, color=line.get_color(), lw=0)
    chance = load_scheme(key, "results", out_root=out_root).chance.iloc[0]
    ax.axhline(chance, color="k", lw=0.8)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_xlabel("window centre (s)")
    ax.set_ylabel("balanced accuracy")
    ax.set_title(f"{load_scheme(key, 'spec', out_root=out_root)['key']}: {model}", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    return ax


def plot_subject_scores(key, model=None, ax=None, out_root=OUT_ROOT):
    """Per-subject balanced accuracy for every model x test of a scheme (dots = subjects,
    bar = mean)."""
    import matplotlib.pyplot as plt
    folds = load_scheme(key, "folds", out_root=out_root)
    if model:
        folds = folds[folds.model == model]
    s = folds.groupby(["model", "test", "subject"])["bacc"].mean().reset_index()
    groups = list(s.groupby(["model", "test"], sort=False))
    if ax is None:
        _, ax = plt.subplots(figsize=(1 + 0.8 * len(groups), 4))
    rng = np.random.default_rng(0)
    for i, ((m, t), g) in enumerate(groups):
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(g)), g.bacc, s=14, color="0.4")
        ax.hlines(g.bacc.mean(), i - 0.3, i + 0.3, color="C3", lw=2)
    ax.set_xticks(range(len(groups)), [f"{m}\n{t}" for (m, t), _ in groups], fontsize=7)
    chance = load_scheme(key, "results", out_root=out_root).chance.iloc[0]
    ax.axhline(chance, color="k", lw=0.8)
    ax.set_ylabel("balanced accuracy (per subject)")
    return ax


def plot_condition_scores(key, model="SDTF+SPLV", ax=None, out_root=OUT_ROOT):
    """Mean P(first class) the scheme's classifier gives each condition of the held-out
    subject (dots = subjects)."""
    import matplotlib.pyplot as plt
    cs = load_scheme(key, "condition_scores", out_root=out_root)
    cs = cs[cs.model == model]
    conds = list(dict.fromkeys(cs.cond))
    if ax is None:
        _, ax = plt.subplots(figsize=(1 + 0.8 * len(conds), 4))
    rng = np.random.default_rng(0)
    for i, c in enumerate(conds):
        v = cs[cs.cond == c].p_first
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14,
                   color=COND_COLORS.get(c, "0.4"))
        ax.hlines(v.mean(), i - 0.3, i + 0.3, color="k", lw=2)
    ax.set_xticks(range(len(conds)), conds, fontsize=8)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
    ax.set_ylabel("P(first class)")
    return ax


def plot_condition_matrix(key=37, model="SDTF+SPLV", value="rate", ax=None, centred=True,
                          out_root=OUT_ROOT):
    """6 x 6 matrix of a matrix scheme (37): row = model c (c vs rest), column = test
    condition d; cell text = share of d's windows that model c calls c.

    centred=True (default): colour = rate minus the row mean, * = row-centred value outside
    the permutation null (p < .05, uncorrected). A whole row shifted on new subjects (the
    model says "c" more or less often for everything) carries no discrimination, so only
    within-row deviations are tested; a working model shows a red diagonal.
    centred=False: colour = raw rate; value="accuracy" shows 1 - rate off the diagonal."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from .features import CONDITIONS
    from .schemes import get_scheme, scheme_dir
    d = scheme_dir(paths(out_root)["schemes"], get_scheme(key))
    g = pd.read_csv(f"{d}/matrix.csv")
    g = g[g.model == model].copy()
    if value == "accuracy" and not centred:
        off = g.c != g.d
        g.loc[off, "rate"] = 1 - g.loc[off, "rate"]
    piv = lambda col: g.pivot(index="c", columns="d", values=col).loc[CONDITIONS, CONDITIONS]
    R = piv("rate")
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5))
    if centred:
        C, P = piv("rate_centred"), piv("p_centred")
        v = max(0.1, float(np.nanmax(np.abs(C.to_numpy()))))
        im = ax.imshow(C.to_numpy(), cmap="RdBu_r", vmin=-v, vmax=v)
    else:
        P = piv("p_two")
        im = ax.imshow(R.to_numpy(), cmap="viridis", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            x = R.iat[i, j]
            txt = f"{x:.2f}{'*' if P.iat[i, j] < 0.05 else ''}"
            if centred:
                txt += f"\n({C.iat[i, j]:+.2f})"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if i == j else "normal",
                    color="k" if (centred or x > 0.6) else "w")
    ax.set(xticks=range(6), xticklabels=CONDITIONS, yticks=range(6), yticklabels=CONDITIONS,
           xlabel="test condition d (held-out subjects)", ylabel="model c (c vs rest)",
           title=f"{model}: {'rate - row mean' if centred else value}  (* p<.05 vs null)")
    plt.colorbar(im, ax=ax, shrink=0.8)
    return ax
