"""Loading of the speech forward/backward EEG dataset (EEGLAB epoch files).

Layout expected (relative to the project root)::

    data/<lang><direction>/epch_prp_s<subj>_renamed.set (+ .fdt)
"""

from __future__ import annotations

import os
import warnings

import numpy as np

# Subjects 2, 9, 17 and 20 are rejected (large portion of bad epochs).
# Subject 12 is rejected (missing ITFW data). Subject 7 is not in the dataset.
SUBJECTS = ["01", "03", "04", "05", "06", "08", "10", "11", "13", "14", "15", "16", "18", "19"]
LANGUAGES = ["it", "sp", "ja"]
DIRECTIONS = ["fw", "bw"]

DEFAULT_DATA_DIR = "data"
DEFAULT_REJECT = dict(eeg=100e-6)  # 100 µV peak-to-peak


def get_filename(subj: str, lang: str, direction: str, data_dir: str = DEFAULT_DATA_DIR):
    """Return the (.set, .fdt) paths for one subject/condition.

    If ``data_dir`` cannot be reached (e.g. an unplugged external disk ``D:/...``), falls
    back to ``DEFAULT_DATA_DIR`` with a warning.
    """
    if not os.path.isdir(data_dir) and data_dir != DEFAULT_DATA_DIR:
        warnings.warn(f"Data folder {data_dir!r} not reachable; using {DEFAULT_DATA_DIR!r}")
        data_dir = DEFAULT_DATA_DIR
    base = os.path.join(data_dir, f"{lang}{direction}", f"epch_prp_s{subj}_renamed")
    return base + ".set", base + ".fdt"


def get_epochs(subj: str, lang: str, direction: str, data_dir: str = DEFAULT_DATA_DIR,
               reject: dict | None = DEFAULT_REJECT, verbose=False):
    """Load the epochs of one subject/condition and drop epochs exceeding ``reject``.

    Returns an ``mne.Epochs`` object (data in volts, 129 channels, 500 Hz).
    """
    import mne

    set_path, _ = get_filename(subj, lang, direction, data_dir)
    with warnings.catch_warnings():
        # pymatreader / EEGLAB-event warnings are harmless for this dataset
        warnings.simplefilter("ignore")
        epochs = mne.io.read_epochs_eeglab(set_path, verbose=verbose)
    if reject is not None:
        epochs.drop_bad(reject=reject, verbose=verbose)
    return epochs


def get_epochs_concat(subj: str, lang: str, direction: str, **kwargs):
    """Load epochs and concatenate them along time.

    Returns ``(data, epochs)`` where ``data`` has shape ``(n_channels, n_epochs * n_times)``.
    Note: concatenation introduces discontinuities at epoch boundaries; do not fit
    autoregressive models on it (use the 3-D epoch array instead).
    """
    epochs = get_epochs(subj, lang, direction, **kwargs)
    data = epochs.get_data().transpose(1, 0, 2)  # (n_ch, n_epochs, n_times)
    return data.reshape(data.shape[0], -1), epochs


def iter_conditions(subjects=None, languages=None, directions=None):
    """Yield every (subj, lang, direction) triple."""
    for s in subjects or SUBJECTS:
        for l in languages or LANGUAGES:
            for d in directions or DIRECTIONS:
                yield s, l, d


# Approximate 10-20 positions on the EGI HydroCel GSN 128 net.
HYDROCEL128_1020 = {
    "Fp1": "E22", "Fp2": "E9", "F7": "E33", "F3": "E24", "Fz": "E11", "F4": "E124", "F8": "E122",
    "T7": "E45", "C3": "E36", "Cz": "Cz", "C4": "E104", "T8": "E108",
    "P7": "E58", "P3": "E52", "Pz": "E62", "P4": "E92", "P8": "E96",
    "O1": "E70", "Oz": "E75", "O2": "E83",
}


def read_sfp(path):
    """Electrode positions from a BESA/FieldTrip ``.sfp`` file -> DataFrame (label, x, y, z),
    in the file's units (cm for the HydroCel templates). Only lines of the form
    ``label x y z`` are read, so text around the data (e.g. a file saved from a web page)
    is ignored. Fiducials are the ``Fid*`` rows (FidNz, FidT9, FidT10).

    The GSN-HydroCel-128/129 templates in ``data/hydrogels`` give the same positions as
    ``mne.channels.make_standard_montage("GSN-HydroCel-129")`` up to one uniform scale
    (cm -> m, head-size scaling); they contain no 10-10 names.
    """
    import re
    import pandas as pd
    num = r"(-?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)"
    pat = re.compile(rf"^\s*(\S+)\s+{num}\s+{num}\s+{num}\s*$")
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = pat.match(line)
            if m:
                rows.append((m.group(1), *(float(m.group(i)) for i in (2, 3, 4))))
    return pd.DataFrame(rows, columns=["label", "x", "y", "z"])


def sfp_montage(path, scale=0.01):
    """``mne`` DigMontage from an ``.sfp`` file (``scale`` converts its units to m; the
    HydroCel templates are in cm). Fiducials FidNz / FidT9 / FidT10 become nasion / lpa /
    rpa."""
    import mne
    df = read_sfp(path)
    pos = {r.label: [r.x * scale, r.y * scale, r.z * scale] for r in df.itertuples()}
    fid = {k: pos.pop(f, None) for k, f in (("nasion", "FidNz"), ("lpa", "FidT9"),
                                            ("rpa", "FidT10"))}
    return mne.channels.make_dig_montage(ch_pos=pos, coord_frame="head", **fid)
