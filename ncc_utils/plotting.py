"""Plots for connectivity results (:class:`ncc_utils.sdtf.SDTFResult`,
:class:`ncc_utils.splv.SPLVResult`).

Directed results (SDTF) are labelled source -> target / outflow; undirected ones (PLV)
channel <-> channel / strength.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def _directed(res) -> bool:
    return getattr(res, "directed", True)


def plot_pair(res, source, target, ax=None, vmin=None, vmax=None, cmap="viridis"):
    """Time-frequency map of the flow ``source -> target`` (or PLV ``source <-> target``)."""
    tf = res.pair(source, target)
    ax = ax or plt.subplots(figsize=(7, 3.5))[1]
    if res.band_names:
        extent_y = (-0.5, len(res.band_names) - 0.5)
    else:
        df = res.freqs[1] - res.freqs[0] if len(res.freqs) > 1 else 1.0
        extent_y = (res.freqs[0] - df / 2, res.freqs[-1] + df / 2)
    dt = res.times[1] - res.times[0] if len(res.times) > 1 else 1.0
    im = ax.imshow(tf.T, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=(res.times[0] - dt / 2, res.times[-1] + dt / 2, *extent_y))
    if res.band_names:
        ax.set_yticks(range(len(res.band_names)), res.band_names)
    else:
        ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    arrow = "→" if _directed(res) else "↔"
    ax.set_title(f"{res.measure.upper()} {source} {arrow} {target}")
    plt.colorbar(im, ax=ax)
    return ax


def plot_matrix(res, time=None, fmin=None, fmax=None, band=None, ax=None, cmap="magma",
                max_labels=40):
    """Source x target matrix at ``time`` (nearest window) averaged over a frequency range."""
    M = res.matrix(time=time, fmin=fmin, fmax=fmax, band=band)
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    im = ax.imshow(M.T, origin="upper", cmap=cmap)  # rows = targets, cols = sources
    ax.set_xlabel("Source" if _directed(res) else "Channel")
    ax.set_ylabel("Target" if _directed(res) else "Channel")
    if len(res.sources) <= max_labels:
        ax.set_xticks(range(len(res.sources)), res.sources, rotation=90, fontsize=7)
    if len(res.targets) <= max_labels:
        ax.set_yticks(range(len(res.targets)), res.targets, fontsize=7)
    tdesc = "all windows" if time is None else f"t={res.times[res.time_index(time)]:.3f} s"
    fdesc = band or f"{fmin if fmin is not None else res.freqs[0]:g}-" \
                    f"{fmax if fmax is not None else res.freqs[-1]:g} Hz"
    ax.set_title(f"{res.measure.upper()} | {tdesc} | {fdesc}")
    plt.colorbar(im, ax=ax)
    return ax


def plot_outflow(res, fmin=None, fmax=None, band=None, channels=None, ax=None):
    """Total outgoing flow of (some) sources over time (node strength for undirected results)."""
    out = res.outflow(fmin, fmax, band)
    names = res.sources
    sel = range(len(names)) if channels is None else [names.index(c) for c in channels]
    ax = ax or plt.subplots(figsize=(7, 3.5))[1]
    for k in sel:
        ax.plot(res.times, out[:, k], label=names[k], lw=1)
    if len(list(sel)) <= 12:
        ax.legend(fontsize=7, ncol=2)
    word = "outflow" if _directed(res) else "strength"
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(word.capitalize())
    ax.set_title(f"{res.measure.upper()} {word}")
    return ax


def plot_strength(res, fmin=None, fmax=None, band=None, channels=None, ax=None):
    """Node strength over time (alias of :func:`plot_outflow`, natural name for PLV)."""
    return plot_outflow(res, fmin, fmax, band, channels, ax)


def plot_spectrum(res, pairs, time=None, ax=None):
    """Connectivity vs frequency for some ``(source, target)`` pairs.

    At the window nearest ``time``, or averaged over windows if ``time=None`` (a global
    PLV result has a single window, so this is its natural plot).
    """
    ax = ax or plt.subplots(figsize=(6, 3.5))[1]
    arrow = "→" if _directed(res) else "↔"
    for s, t in pairs:
        tf = res.pair(s, t)
        y = tf.mean(axis=0) if time is None else tf[res.time_index(time)]
        x = np.arange(len(res.band_names)) if res.band_names else res.freqs
        ax.plot(x, y, marker="o", ms=3, lw=1, label=f"{s} {arrow} {t}")
    if res.band_names:
        ax.set_xticks(range(len(res.band_names)), res.band_names)
    else:
        ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(res.measure.upper())
    tdesc = "mean over windows" if time is None else f"t={res.times[res.time_index(time)]:.3f} s"
    ax.set_title(f"{res.measure.upper()} spectrum | {tdesc}")
    ax.legend(fontsize=7)
    return ax
