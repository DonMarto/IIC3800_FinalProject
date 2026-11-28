"""Classification schemes: what is trained on what, and what it is tested on.

A scheme is a dict in :data:`SCHEMES` (see :func:`scheme`). :func:`run_scheme` evaluates it
leave-one-subject-out (or within subject), runs a permutation test, saves everything to
``<schemes_dir>/<NN_name>/`` and redraws that scheme's one-page summary;
:func:`build_report` assembles ``schemes_report.pdf`` (summary table + one page per scheme)
from the saved files.

Scheme fields
-------------
id, name, title, question, rationale : description (``question`` is one of QUESTIONS)
train : {condition: label}                training conditions of the training subjects
tests : {test name: {condition: label}}   evaluated on the held-out subject
features : "base" (5 ROIs x 4 bands), "extended" (9 ROIs), "fine" (6 bands),
           "global_plv" (one global PLV value per condition)
windows : "all" | "post" (window after onset) | "pre" (window before onset) | (tmin, tmax)
transform : None | "baseline" | "subject_z" | "mean" | "diff" | "paired_diff"
time_labels : {label: (tmin, tmax)}       label windows by time instead of condition
classifier : "lr" (C tuned) | "lda" (shrinkage) | "hgb" (gradient boosting)
cv : "loso" | "within" (per subject, contiguous time blocks) | "pre2post" (per subject,
     train on pre-stimulus windows, test on post-stimulus windows)
time_bins : None | bin width (s) -> one classifier per time bin
models : subset of MODELS; n_permutations
"""

from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np

from .features import (BANDS, BANDS_FINE, CONDITIONS, META_COLUMNS, ROIS, ROIS_EXTENDED,
                       build_features_from_spectra, feature_names)

MODELS = {"SDTF": ("sdtf",), "SPLV": ("splv",), "SDTF+SPLV": ("sdtf", "splv")}
DEFAULT_CS = (0.001, 0.01, 0.1, 1, 10)
PRE_END, POST_START = -0.25, 0.25      # window centres: 0.5 s windows entirely before / after 0
GOOD_P, GOOD_MARGIN = 0.01, 0.10

QUESTIONS = {
    "Q1": "Native (it) vs similar unknown language (sp)",
    "Q2": "Native (it) vs unrecognisable language (ja)",
    "Q3": "Language vs not a language (fw vs bw)",
    "Q4": "Language identity in general",
    "C": "Control / method check",
}

# --------------------------------------------------------------------------------------
# Scheme definitions
# --------------------------------------------------------------------------------------

FW = {"itfw": "it", "spfw": "sp", "jafw": "ja"}
BW = {"itbw": "it", "spbw": "sp", "jabw": "ja"}


def _pair(a, b, d="fw"):
    return {f"{a}{d}": a, f"{b}{d}": b}


def _dir(lang):
    return {f"{lang}fw": "fw", f"{lang}bw": "bw"}


def scheme(id, name, title, question, rationale, train, tests, **kw):
    spec = dict(id=id, name=name, key=f"{id:02d}_{name}", title=title, question=question,
                rationale=rationale, train=train, tests=tests, features="base",
                windows="all", transform=None, time_labels=None, classifier="lr",
                cv="loso", time_bins=None, models=list(MODELS), n_permutations=500)
    spec.update(kw)
    return spec


#: Representation used by the "best representation" schemes (20, 22, 28); set after
#: block C (schemes 11-19) has been run. Chosen from block C at 10 ms: post-stimulus windows
#: (11: SPLV 0.544, p=.048) and per-subject z-scoring (13: SPLV 0.557, p=.044) were the only
#: changes that moved it-vs-sp above the null; baseline (12), 9 ROIs (16), 6 bands (17), LDA
#: (18) and boosting (19) did not help. Both are combined here.
BEST = dict(windows="post", transform="subject_z")

_ITSP_FW = dict(train=_pair("it", "sp"), tests={"fw": _pair("it", "sp")})

_LIST = [
    # ---- A. language identity, forward speech --------------------------------------
    scheme(1, "it_vs_sp_fw", "it vs sp (forward)", "Q1",
           "Native vs the most similar unknown language, intact speech only.",
           **_ITSP_FW),
    scheme(2, "it_vs_sp_fw_to_bw", "it vs sp: train fw, test fw and bw", "Q1",
           "If the it/sp difference survives reversal it is acoustic; if it drops it "
           "depends on the speech being intact (linguistic).",
           _pair("it", "sp"), {"fw": _pair("it", "sp"), "bw": _pair("it", "sp", "bw")}),
    scheme(3, "it_vs_ja_fw_to_bw", "it vs ja: train fw, test fw and bw", "Q2",
           "Native vs an unrecognisable language; bw test separates acoustics from "
           "language processing.",
           _pair("it", "ja"), {"fw": _pair("it", "ja"), "bw": _pair("it", "ja", "bw")}),
    scheme(4, "sp_vs_ja_fw_to_bw", "sp vs ja: train fw, test fw and bw", "Q2",
           "Control for 2-3: two unknown languages. If sp/ja is as separable as it/ja, the "
           "cue is acoustic distance, not familiarity.",
           _pair("sp", "ja"), {"fw": _pair("sp", "ja"), "bw": _pair("sp", "ja", "bw")}),
    scheme(5, "lang3_fw_to_bw", "it / sp / ja (3-class): train fw, test fw and bw", "Q4",
           "Full language identity from intact speech, and its survival on reversed speech.",
           FW, {"fw": FW, "bw": BW}),
    scheme(6, "it_vs_sp_diff", "it vs sp on (fw - bw) differences", "Q1",
           "Each language's own reversed version is subtracted window by window, removing "
           "its acoustic baseline: the cleanest native-vs-similar contrast.",
           {"itdiff": "it", "spdiff": "sp"}, {"diff": {"itdiff": "it", "spdiff": "sp"}},
           transform="diff"),
    # ---- B. direction learned on one language, tested on all ------------------------
    scheme(7, "dir_train_it", "fw vs bw: train it only, test it / sp / ja", "Q3",
           "Trained only on the native language; does the 'intact speech' signature "
           "transfer? Condition scores give a graded intactness: expected "
           "itfw > spfw > jafw > bw.",
           _dir("it"), {"it": _dir("it"), "sp": _dir("sp"), "ja": _dir("ja")}),
    scheme(8, "dir_train_sp", "fw vs bw: train sp only, test it / sp / ja", "Q3",
           "As 7, trained on the similar unknown language.",
           _dir("sp"), {"it": _dir("it"), "sp": _dir("sp"), "ja": _dir("ja")}),
    scheme(9, "dir_train_ja", "fw vs bw: train ja only, test it / sp / ja", "Q3",
           "As 7, trained on the unrecognisable language.",
           _dir("ja"), {"it": _dir("it"), "sp": _dir("sp"), "ja": _dir("ja")}),
    scheme(10, "dir_train_spja_test_it", "fw vs bw: train sp+ja, test it", "Q3",
           "Leave-one-language-out: a direction signature learned only on foreign "
           "languages, tested on the native one.",
           {**_dir("sp"), **_dir("ja")}, {"it": _dir("it"), "sp": _dir("sp"),
                                          "ja": _dir("ja")}),
    # ---- C. representation / time (on it vs sp, fw) ---------------------------------
    scheme(11, "it_vs_sp_post", "it vs sp (fw), post-stimulus windows only", "Q1",
           "Pre-stimulus windows carry no stimulus information and dilute the decision.",
           **_ITSP_FW, windows="post"),
    scheme(12, "it_vs_sp_baseline", "it vs sp (fw), baseline-corrected", "Q1",
           "Each condition's pre-stimulus mean is subtracted (event-related change), "
           "removing per-recording offsets; post-stimulus windows.",
           **_ITSP_FW, windows="post", transform="baseline"),
    scheme(13, "it_vs_sp_subjz", "it vs sp (fw), per-subject z-scoring", "Q1",
           "Each subject's features are z-scored over all its (unlabelled) windows, "
           "removing between-subject scale differences, the main LOSO obstacle.",
           **_ITSP_FW, transform="subject_z"),
    scheme(14, "it_vs_sp_mean", "it vs sp (fw), one sample per condition", "Q1",
           "Mean over post-stimulus windows: is the information in the average level "
           "rather than the time course? (28 samples.)",
           **_ITSP_FW, windows="post", transform="mean"),
    scheme(15, "it_vs_sp_timebins", "it vs sp (fw), one classifier per 0.5 s bin", "Q1",
           "Time-resolved decoding: when (if ever) does language information appear?",
           **_ITSP_FW, time_bins=0.5, models=["SDTF+SPLV"], n_permutations=200),
    scheme(16, "it_vs_sp_9roi", "it vs sp (fw), 9 ROIs", "Q1",
           "Adds occipital, left/right central and frontal-midline ROIs: auditory and "
           "language areas extend beyond the 5 ROIs.",
           **_ITSP_FW, features="extended"),
    scheme(17, "it_vs_sp_6bands", "it vs sp (fw), 6 bands", "Q1",
           "Theta split at 6 Hz (syllable-rate tracking), beta split at 20 Hz.",
           **_ITSP_FW, features="fine"),
    scheme(18, "it_vs_sp_lda", "it vs sp (fw), shrinkage LDA", "Q1",
           "Standard EEG linear classifier, robust to correlated features.",
           **_ITSP_FW, classifier="lda"),
    scheme(19, "it_vs_sp_hgb", "it vs sp (fw), gradient boosting", "Q1",
           "Non-linear classifier: is the failure/success due to linearity? "
           "(100 permutations: each fit is ~20x slower.)",
           **_ITSP_FW, classifier="hgb", n_permutations=100),
    # ---- D. native vs foreign --------------------------------------------------------
    scheme(20, "native_vs_foreign_best", "it vs (sp + ja), forward, best representation",
           "Q1",
           "Problem (d) of the main analysis with the representation chosen in block C.",
           {"itfw": "native", "spfw": "foreign", "jafw": "foreign"},
           {"fw": {"itfw": "native", "spfw": "foreign", "jafw": "foreign"}}, **BEST),
    scheme(21, "native_vs_foreign_fw_to_bw", "it vs (sp + ja): train fw, test fw and bw",
           "Q1", "Does a native/foreign signal survive time reversal?",
           {"itfw": "native", "spfw": "foreign", "jafw": "foreign"},
           {"fw": {"itfw": "native", "spfw": "foreign", "jafw": "foreign"},
            "bw": {"itbw": "native", "spbw": "foreign", "jabw": "foreign"}}),
    # ---- E. direction, improved ------------------------------------------------------
    scheme(22, "fw_vs_bw_best", "fw vs bw pooled, best representation", "Q3",
           "Problem (b) of the main analysis with the representation chosen in block C.",
           {**_dir("it"), **_dir("sp"), **_dir("ja")},
           {"it": _dir("it"), "sp": _dir("sp"), "ja": _dir("ja")}, **BEST),
    scheme(23, "fw_vs_bw_paired", "fw vs bw on paired differences", "Q3",
           "Samples are (fw - bw) and (bw - fw) per subject, language and window: "
           "subject and language effects cancel; the classifier form of a paired test.",
           {f"{l}pos": "fw-bw" for l in "it sp ja".split()} |
           {f"{l}neg": "bw-fw" for l in "it sp ja".split()},
           {l: {f"{l}pos": "fw-bw", f"{l}neg": "bw-fw"} for l in "it sp ja".split()},
           transform="paired_diff"),
    # ---- F. controls -----------------------------------------------------------------
    scheme(24, "control_pre_vs_post", "Control: pre- vs post-stimulus windows (fw)", "C",
           "Positive control: stimulus-locked change must be decodable, otherwise the "
           "features carry no stimulus information.",
           {c: None for c in FW}, {"fw": {c: None for c in FW}},
           time_labels={"pre": (-np.inf, PRE_END), "post": (POST_START, 1.25)}),
    scheme(25, "control_it_vs_sp_pre", "Control: it vs sp on pre-stimulus windows", "C",
           "Negative control: before onset the conditions cannot differ; above-chance "
           "accuracy here means a recording-order / session confound.",
           **_ITSP_FW, windows="pre"),
    scheme(26, "control_early_vs_late", "Control: early (0-1 s) vs late (2-3 s) windows",
           "C", "Is there temporal structure within the stimulus period?",
           {c: None for c in FW}, {"fw": {c: None for c in FW}},
           time_labels={"early": (POST_START, 0.75), "late": (2.25, 2.75)}),
    scheme(27, "it_vs_sp_bw_to_fw", "it vs sp: train bw only, test bw and fw", "Q1",
           "The only scheme trained on reversed speech alone: an acoustic it/sp classifier; "
           "symmetric check of scheme 2.",
           _pair("it", "sp", "bw"), {"bw": _pair("it", "sp", "bw"), "fw": _pair("it", "sp")}),
    scheme(28, "six_class_best", "6-class, best representation", "Q4",
           "Problem (a) of the main analysis with the representation chosen in block C.",
           {c: c for c in CONDITIONS}, {"all": {c: c for c in CONDITIONS}}, **BEST),
    scheme(29, "it_vs_sp_global_plv", "it vs sp (fw), global PLV", "Q1",
           "Static whole-epoch PLV (one value per condition), independent of windowing.",
           **_ITSP_FW, features="global_plv", models=["SPLV"]),
    scheme(30, "it_vs_sp_within", "it vs sp (fw), within-subject decoding", "Q1",
           "Upper bound: trained and tested on the same subject (held-out time blocks). "
           "If this works but LOSO does not, the signal exists but differs between subjects.",
           **_ITSP_FW, cv="within"),
    # ---- G. follow-ups (added after the 30 planned schemes) ---------------------------
    scheme(31, "it_vs_sp_within_pre2post", "Control for 30: within-subject, train pre, test post",
           "C", "Scheme 30 decodes it vs sp within subject, but it and sp are separate recordings. "
           "Trained only on pre-stimulus windows (no language information, only recording "
           "identity) and tested post-stimulus: high accuracy means 30 reflects the recording.",
           **_ITSP_FW, cv="pre2post"),
    scheme(32, "fw_vs_bw_paired_pre", "Control for 23: paired fw - bw on pre-stimulus windows",
           "C", "The sp fw/bw effect (8, 10, 22, 23) could be a recording difference rather than "
           "a stimulus effect; before onset only the recording differs.",
           {f"{l}pos": "fw-bw" for l in "it sp ja".split()} |
           {f"{l}neg": "bw-fw" for l in "it sp ja".split()},
           {l: {f"{l}pos": "fw-bw", f"{l}neg": "bw-fw"} for l in "it sp ja".split()},
           transform="paired_diff", windows="pre"),
    scheme(33, "fw_vs_bw_paired_post", "Scheme 23 on post-stimulus windows only", "Q3",
           "Replication of 23 restricted to the stimulus period: a stimulus-driven effect "
           "should hold or strengthen.",
           {f"{l}pos": "fw-bw" for l in "it sp ja".split()} |
           {f"{l}neg": "bw-fw" for l in "it sp ja".split()},
           {l: {f"{l}pos": "fw-bw", f"{l}neg": "bw-fw"} for l in "it sp ja".split()},
           transform="paired_diff", windows="post"),
    scheme(34, "fw_vs_bw_paired_6bands", "Scheme 23 with 6 frequency bands", "Q3",
           "Replication of 23 with a different feature construction (split theta / beta): "
           "is the sp effect tied to the 4-band definition?",
           {f"{l}pos": "fw-bw" for l in "it sp ja".split()} |
           {f"{l}neg": "bw-fw" for l in "it sp ja".split()},
           {l: {f"{l}pos": "fw-bw", f"{l}neg": "bw-fw"} for l in "it sp ja".split()},
           transform="paired_diff", features="fine"),
    scheme(35, "it_vs_sp_global_plv_subjz", "Scheme 29 with per-subject z-scoring", "Q1",
           "29 failed because between-subject offsets dominate one-value-per-condition data; "
           "z-scoring within subject turns it into a paired comparison.",
           **_ITSP_FW, features="global_plv", models=["SPLV"], transform="subject_z"),
    # ---- H. requested additions ------------------------------------------------------
    scheme(36, "itfw_vs_rest_all6", "itfw vs the other 5 conditions (all 6 conditions)", "Q4",
           "Native forward speech against everything else (sp/ja fw, all bw). The condition "
           "scores show how 'native-forward-like' each other condition looks. (itfw vs "
           "non-itfw on forward conditions only is scheme 21.)",
           {c: ("itfw" if c == "itfw" else "other") for c in CONDITIONS},
           {"all": {c: ("itfw" if c == "itfw" else "other") for c in CONDITIONS}}),
    scheme(37, "condition_matrix", "6 x 6 condition matrix (one-vs-rest per condition)", "Q4",
           "One model per condition (that condition vs the other 5), trained on 11 subjects and "
           "applied to every condition of 3 held-out subjects; 10 fixed held-out triplets, "
           "common to all models. Cell (row c, column d) = share of d's windows that model c "
           "calls c (diagonal = hits, off-diagonal = false alarms): a cross-subject confusion "
           "matrix showing which conditions look alike.",
           {c: c for c in CONDITIONS}, {c: {c: c} for c in CONDITIONS},
           kind="matrix", cv="triplets", n_folds=10, fold_size=3, n_permutations=100),
]

# ---- I. scheme 30 for the other itfw pairs: within-subject decoding (38-41) and, for each,
#      its recording-identity control (train pre-stimulus, test post-stimulus; 42-45) -----
_ITFW_PAIRS = [  # (other condition, question, what the pair contrasts besides recording)
    ("jafw", "Q2", "native vs unrecognisable language (forward)"),
    ("itbw", "Q3", "native speech vs its time reversal (same language)"),
    ("spbw", "Q4", "native speech vs reversed similar language"),
    ("jabw", "Q4", "native speech vs reversed unrecognisable language"),
]
for _i, (_c, _q, _what) in enumerate(_ITFW_PAIRS):
    _m = {"itfw": "itfw", _c: _c}
    _LIST.append(scheme(
        38 + _i, f"itfw_vs_{_c}_within", f"itfw vs {_c}, within-subject decoding", _q,
        f"Scheme 30 (itfw vs spfw) for itfw vs {_c}: {_what}. Each subject separately, 5 "
        "contiguous time blocks, 0.5 s gap. Every condition is a separate recording, so read it "
        f"against its control (scheme {42 + _i}) and against scheme 30.",
        _m, {"pair": _m}, cv="within"))
    _LIST.append(scheme(
        42 + _i, f"itfw_vs_{_c}_within_pre2post",
        f"Control for {38 + _i}: itfw vs {_c}, within-subject, train pre, test post", "C",
        f"As scheme 31: trained only on pre-stimulus windows (recording identity, no stimulus) "
        f"and tested post-stimulus. Accuracy close to scheme {38 + _i} means its within-subject "
        "score reflects the recording rather than the stimulus.",
        _m, {"pair": _m}, cv="pre2post"))

# Same within-subject design for the two non-native forward languages.
_m = {"spfw": "spfw", "jafw": "jafw"}
_LIST.append(scheme(
    46, "spfw_vs_jafw_within", "spfw vs jafw, within-subject decoding", "Q4",
    "Scheme 30 for spfw vs jafw: similar vs unrecognisable non-native language (forward). Each "
    "subject separately, 5 contiguous time blocks, 0.5 s gap. Every condition is a separate "
    "recording, so read it against its control (scheme 47) and against scheme 30.",
    _m, {"pair": _m}, cv="within"))
_LIST.append(scheme(
    47, "spfw_vs_jafw_within_pre2post",
    "Control for 46: spfw vs jafw, within-subject, train pre, test post", "C",
    "As scheme 31: trained only on pre-stimulus windows (recording identity, no stimulus) and "
    "tested post-stimulus. Accuracy close to scheme 46 means its within-subject score reflects "
    "the recording rather than the stimulus.",
    _m, {"pair": _m}, cv="pre2post"))

SCHEMES = {s["key"]: s for s in _LIST}


def get_scheme(key):
    """Scheme by key ("01_it_vs_sp_fw"), id (1) or name."""
    if isinstance(key, (int, np.integer)):
        for s in SCHEMES.values():
            if s["id"] == key:
                return s
    if key in SCHEMES:
        return SCHEMES[key]
    for s in SCHEMES.values():
        if s["name"] == key:
            return s
    raise KeyError(key)


# --------------------------------------------------------------------------------------
# Feature tables
# --------------------------------------------------------------------------------------

FEATURE_SETS = {"base": (ROIS, BANDS), "extended": (ROIS_EXTENDED, BANDS),
                "fine": (ROIS, BANDS_FINE)}


def load_feature_set(features, cache_dir, tables_dir, global_plv_dir=None):
    """Feature table of a feature set; built from the ROI spectra cache on first use and
    saved as ``<tables_dir>/<features>/features/features.csv``."""
    import pandas as pd
    out = os.path.join(tables_dir, features)
    path = os.path.join(out, "features", "features.csv")
    if not os.path.exists(path):
        if features == "global_plv":
            _build_global_plv(global_plv_dir, out)
        else:
            rois, bands = FEATURE_SETS[features]
            build_features_from_spectra(cache_dir, out, rois, bands)
    from .features import load_features
    return load_features(out)


def _build_global_plv(splv_dir, out_dir, tag="plv_global"):
    """Global PLV (one window) -> 5-ROI x 4-band SPLV features, one row per condition."""
    import pandas as pd
    from .data_io import iter_conditions
    from .features import roi_spectrum_tensor, spectra_to_features, feature_info
    from .pipeline import result_stem
    from .splv import SPLVResult
    names = feature_names(ROIS, BANDS, measures=("splv",))
    rows = []
    for s, l, d in iter_conditions():
        r = SPLVResult.load(result_stem(splv_dir, s, l, d, tag), mmap_mode=None)
        spec = roi_spectrum_tensor(r.values, r.sources, ROIS)
        X = spectra_to_features(dict(splv=spec, rois=np.array(list(ROIS)), freqs=r.freqs),
                                ROIS, BANDS, measures=("splv",))
        rows.append(dict(subject=s, language=l, direction=d, label=f"{l}{d}", window=0,
                         time=float(r.times[0]), **dict(zip(names, X[0]))))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(out_dir, "features"), exist_ok=True)
    df.to_csv(os.path.join(out_dir, "features", "features.csv"), index=False,
              float_format="%.6g")
    fi = feature_info()
    fi[fi.measure == "splv"].to_csv(os.path.join(out_dir, "features", "feature_info.csv"),
                                    index=False)


# --------------------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------------------

def _feature_cols(df):
    return [c for c in df.columns if c not in META_COLUMNS and c != "cond"]


def prepare(df, spec):
    """Apply the scheme's transform and window selection; adds a ``cond`` column (the
    condition name used in ``train`` / ``tests``)."""
    import pandas as pd
    df = df.copy()
    df["cond"] = df["label"]
    feats = _feature_cols(df)
    tr = spec["transform"]
    if tr in ("diff", "paired_diff"):
        out = []
        for (s, l), g in df.groupby(["subject", "language"]):
            fw = g[g.direction == "fw"].set_index("window")
            bw = g[g.direction == "bw"].set_index("window")
            common = fw.index.intersection(bw.index)
            d = fw.loc[common, feats] - bw.loc[common, feats]
            meta = fw.loc[common, ["subject", "language", "time"]].reset_index()
            signs = [("diff", 1)] if tr == "diff" else [("pos", 1), ("neg", -1)]
            for suffix, sg in signs:
                m = meta.copy()
                m["direction"], m["label"] = suffix, f"{l}{suffix}"
                m["cond"] = m["label"]
                out.append(pd.concat([m, (sg * d).reset_index(drop=True)], axis=1))
        df = pd.concat(out, ignore_index=True)[META_COLUMNS + ["cond"] + feats]
    if tr == "baseline":
        pre = df[df.time <= PRE_END].groupby(["subject", "cond"])[feats].mean()
        base = pre.loc[list(zip(df.subject, df.cond))].to_numpy()
        df[feats] = df[feats].to_numpy() - base
    w = spec["windows"]
    if w == "post":
        df = df[df.time >= POST_START]
    elif w == "pre":
        df = df[df.time <= PRE_END]
    elif isinstance(w, (tuple, list)):
        df = df[(df.time >= w[0]) & (df.time <= w[1])]
    if tr == "subject_z":
        used = set(spec["train"]) | {c for t in spec["tests"].values() for c in t}
        m = df.cond.isin(used)
        g = df[m].groupby("subject")[feats]
        mu, sd = g.transform("mean"), g.transform("std")
        df.loc[m, feats] = (df.loc[m, feats] - mu) / sd.replace(0, 1)
        df = df[m]
    if tr == "mean":
        df = (df.groupby(["subject", "language", "direction", "label", "cond"])[feats].mean()
              .reset_index())
        df["window"], df["time"] = 0, np.nan
        df = df[META_COLUMNS + ["cond"] + feats]
    return df.reset_index(drop=True)


def _labels(df, mapping, spec):
    """(row mask, y) for a {condition: label} mapping (labels from time if time_labels)."""
    m = df.cond.isin(list(mapping)).to_numpy()
    y = np.full(len(df), None, dtype=object)
    if spec["time_labels"]:
        t = df.time.to_numpy()
        tm = np.zeros(len(df), bool)
        for lab, (lo, hi) in spec["time_labels"].items():
            k = (t >= lo) & (t <= hi)
            y[k] = lab
            tm |= k
        m &= tm
    else:
        y[m] = df.cond[m].map(mapping).to_numpy()
    return m, y


# --------------------------------------------------------------------------------------
# Classifiers
# --------------------------------------------------------------------------------------

def _estimator(kind, C=1.0):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=C, max_iter=1000, class_weight="balanced")  # no-op when balanced
    elif kind == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif kind == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=15,
                                             l2_regularization=1.0, early_stopping=False,
                                             random_state=0)
    else:
        raise ValueError(kind)
    return Pipeline([("scale", StandardScaler()), ("clf", clf)])


def _fit(kind, X, y, groups, Cs, n_jobs, inner_splits=5):
    """Fit (tuning C for "lr" with a group-wise inner CV); returns (model, C)."""
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        if kind != "lr":
            return _estimator(kind).fit(X, y), np.nan
        from sklearn.model_selection import GridSearchCV, GroupKFold
        n_groups = len(np.unique(groups))
        gs = GridSearchCV(_estimator("lr"), {"clf__C": list(Cs)},
                          cv=GroupKFold(min(inner_splits, n_groups)),
                          scoring="balanced_accuracy", n_jobs=n_jobs)
        gs.fit(X, y, groups=groups)
        return gs.best_estimator_, gs.best_params_["clf__C"]


def _bacc(y, p):
    from sklearn.metrics import balanced_accuracy_score
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(balanced_accuracy_score(y, p))


# --------------------------------------------------------------------------------------
# Splits: LOSO (subject held out) or within subject (time blocks held out)
# --------------------------------------------------------------------------------------

def _splits(df, spec, n_blocks=5, gap=0.5):
    """Yield (fold name, train mask, test mask, inner groups) on the prepared table."""
    subj = df.subject.to_numpy()
    if spec["cv"] == "loso":
        for s in np.unique(subj):
            yield s, subj != s, subj == s, subj
        return
    t = df.time.to_numpy()
    if spec["cv"] == "pre2post":
        # per subject: train on pre-stimulus windows, test on post-stimulus ones (no
        # overlap: PRE_END and POST_START are 0.5 s apart). Inner groups: 5 pre blocks.
        pre = t <= PRE_END
        edges = np.linspace(t[pre].min(), t[pre].max() + 1e-9, n_blocks + 1)
        groups = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_blocks - 1)
        for s in np.unique(subj):
            yield f"{s}|pre2post", (subj == s) & pre, (subj == s) & (t >= POST_START), groups
        return
    # within subject: contiguous time blocks, training windows within `gap` s of the
    # test block are dropped (overlapping windows)
    t = df.time.to_numpy()
    edges = np.linspace(np.nanmin(t), np.nanmax(t) + 1e-9, n_blocks + 1)
    block = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_blocks - 1)
    for s in np.unique(subj):
        for b in range(n_blocks):
            te = (subj == s) & (block == b)
            lo, hi = edges[b] - gap, edges[b + 1] + gap
            tr = (subj == s) & (block != b) & ((t < lo) | (t > hi))
            yield f"{s}|b{b}", tr, te, block


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def _evaluate(df, spec, feats, Cs, n_jobs, verbose):
    """One pass over the folds. Returns (fold rows, prediction frames, fold settings)."""
    import pandas as pd
    X = df[feats].to_numpy(np.float64)
    tr_m, y_tr_all = _labels(df, spec["train"], spec)
    tests = {k: _labels(df, v, spec) for k, v in spec["tests"].items()}
    classes = sorted({v for v in y_tr_all[tr_m]}, key=str)
    first = _first_label(spec)
    folds, preds, settings = [], [], {}
    for fold, trs, tes, groups in _splits(df, spec):
        m = trs & tr_m
        if len(np.unique(y_tr_all[m])) < 2 or not tes.any():
            continue
        model, C = _fit(spec["classifier"], X[m], y_tr_all[m].astype(str), groups[m], Cs,
                        n_jobs)
        settings[fold] = dict(C=C, train=m)
        cls = list(model.classes_)
        for name, (tm, yt) in tests.items():
            k = tes & tm
            if not k.any():
                continue
            pr = model.predict(X[k])
            proba = model.predict_proba(X[k])[:, cls.index(first)]
            folds.append(dict(fold=fold, subject=fold.split("|")[0], test=name, C=C,
                              n=int(k.sum()), bacc=_bacc(yt[k].astype(str), pr)))
            preds.append(pd.DataFrame(dict(
                fold=fold, subject=df.subject[k].to_numpy(), cond=df.cond[k].to_numpy(),
                window=df.window[k].to_numpy(), time=df.time[k].to_numpy(), test=name,
                y_true=yt[k].astype(str), y_pred=pr, p_first=proba)))
        # condition scores: P(first class) on every condition of the held-out part
        k = tes
        sc = model.predict_proba(X[k])[:, cls.index(first)]
        preds.append(pd.DataFrame(dict(
            fold=fold, subject=df.subject[k].to_numpy(), cond=df.cond[k].to_numpy(),
            window=df.window[k].to_numpy(), time=df.time[k].to_numpy(), test="_score",
            y_true="", y_pred="", p_first=sc)))
        if verbose:
            print(f"    {fold}: C={C}", flush=True)
    return folds, preds, settings, classes


def _first_label(spec):
    if spec["time_labels"]:
        return list(spec["time_labels"])[0]
    return list(spec["train"].values())[0]


def _perm_chunk(X, df_cols, spec, settings, perm_ids, seed):
    """Null statistic (mean over folds of balanced accuracy, per test) for some perms."""
    from sklearn.exceptions import ConvergenceWarning
    df = df_cols
    tr_m, y_all = _labels(df, spec["train"], spec)
    tests = {k: _labels(df, v, spec) for k, v in spec["tests"].items()}
    subj = df.subject.to_numpy()
    block = None
    out = {p: {k: [] for k in tests} for p in perm_ids}
    for f, (fold, trs, tes, groups) in enumerate(_splits(df, spec)):
        if fold not in settings:
            continue
        m = settings[fold]["train"]
        C = settings[fold]["C"]
        y0 = y_all[m].astype(str)
        g = groups[m]
        units = subj[m] if spec["cv"] == "loso" else g
        for p in perm_ids:
            rng = np.random.default_rng([seed, p, f])
            yp = y0.copy()
            if spec["cv"] == "loso":
                for u in np.unique(units):           # shuffle within training subject
                    k = units == u
                    yp[k] = rng.permutation(yp[k])
            else:                                     # within: permute labels per block
                labs = np.unique(y0)
                for u in np.unique(units):
                    k = units == u
                    perm = dict(zip(labs, rng.permutation(labs)))
                    yp[k] = [perm[v] for v in yp[k]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", UserWarning)
                model = _estimator(spec["classifier"], 1.0 if np.isnan(C) else C)
                model.fit(X[m], yp)
            for name, (tm, yt) in tests.items():
                k = tes & tm
                if k.any():
                    out[p][name].append(_bacc(yt[k].astype(str), model.predict(X[k])))
    return [dict(perm=p, **{k: float(np.mean(v)) for k, v in out[p].items() if v})
            for p in perm_ids]


def _permutations(df, spec, feats, settings, n_perm, seed, n_jobs, path, verbose):
    import pandas as pd
    from joblib import Parallel, delayed
    from .connectivity import _n_workers
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["perm"])
    todo = [p for p in range(n_perm) if p not in set(done["perm"])]
    if todo:
        X = df[feats].to_numpy(np.float64)
        light = df[["subject", "cond", "time"]].copy()
        workers = _n_workers(n_jobs)
        chunk = max(1, min(10, int(np.ceil(len(todo) / workers))))
        batches = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
        t0 = time.perf_counter()
        for b0 in range(0, len(batches), workers):
            part = Parallel(n_jobs=workers)(
                delayed(_perm_chunk)(X, light, spec, settings, ids, seed)
                for ids in batches[b0:b0 + workers])
            new = pd.DataFrame([r for rows in part for r in rows])
            new.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            if verbose:
                n = sum(len(b) for b in batches[:b0 + workers])
                el = time.perf_counter() - t0
                print(f"    permutations {len(done) + n}/{n_perm} ({el:.0f} s)", flush=True)
    return pd.read_csv(path).sort_values("perm").head(n_perm)


def _p(null, obs):
    null = np.asarray(null, float)
    null = null[~np.isnan(null)]
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + null.size)) if null.size else np.nan


# --------------------------------------------------------------------------------------
# Run one scheme
# --------------------------------------------------------------------------------------

def scheme_dir(schemes_dir, spec):
    return os.path.join(schemes_dir, spec["key"])


def run_scheme(key, schemes_dir, cache_dir, tables_dir, global_plv_dir=None, Cs=DEFAULT_CS,
               n_permutations=None, seed=0, n_jobs=-1, overwrite=False, report=True,
               verbose=True):
    """Evaluate a scheme and save it to ``<schemes_dir>/<key>/``:

    ``spec.json``, ``folds.csv`` (per held-out subject / block, model and test: balanced
    accuracy, C), ``predictions.csv`` (held-out windows; ``test == "_score"`` rows hold
    P(first class) for every condition), ``permutations_<model>.csv``, ``results.csv``
    (model x test: mean balanced accuracy, p, good), ``condition_scores.csv``,
    ``summary.json``, ``page.png`` / ``page.pdf``. Then rebuilds the PDF report.
    """
    import pandas as pd
    spec = dict(get_scheme(key))
    if n_permutations is not None:
        spec["n_permutations"] = n_permutations
    if spec.get("kind") == "matrix":
        return run_matrix_scheme(spec, schemes_dir, cache_dir, tables_dir, global_plv_dir,
                                 Cs=Cs, seed=seed, n_jobs=n_jobs, overwrite=overwrite,
                                 report=report, verbose=verbose)
    out = scheme_dir(schemes_dir, spec)
    if overwrite and os.path.isdir(out):
        import shutil
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "spec.json"), "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2, default=str)
    t_start = time.perf_counter()
    if verbose:
        print(f"[{spec['key']}] {spec['title']}", flush=True)

    base = load_feature_set(spec["features"], cache_dir, tables_dir, global_plv_dir)
    data = prepare(base, spec)
    bins = [None]
    if spec["time_bins"]:
        w = spec["time_bins"]
        t = data.time.to_numpy()
        start = np.floor(np.nanmin(t) / w) * w
        bins = [(round(a, 3), round(a + w, 3)) for a in np.arange(start, np.nanmax(t), w)]

    fold_rows, pred_frames, res_rows = [], [], []
    for model in spec["models"]:
        feats = [c for c in _feature_cols(data) if c.split("_", 1)[0] in MODELS[model]]
        for b in bins:
            d = data if b is None else data[(data.time >= b[0]) & (data.time < b[1])]
            d = d.reset_index(drop=True)
            tag = model if b is None else f"{model}@{b[0]:+.2f}"
            fpath = os.path.join(out, f"folds_{_slug(tag)}.csv")
            ppath = os.path.join(out, f"pred_{_slug(tag)}.csv")
            if os.path.exists(fpath) and os.path.exists(ppath):
                folds = pd.read_csv(fpath, dtype={"subject": str, "fold": str})
                preds = pd.read_csv(ppath, dtype={"subject": str, "fold": str})
                settings = None
            else:
                if verbose:
                    print(f"  {tag}: {len(d)} windows x {len(feats)} features", flush=True)
                f, p, settings, _ = _evaluate(d, spec, feats, Cs, n_jobs, False)
                folds, preds = pd.DataFrame(f), pd.concat(p, ignore_index=True)
                folds.to_csv(fpath, index=False, float_format="%.5g")
                preds.to_csv(ppath, index=False, float_format="%.4g")
            folds["model"], preds["model"] = model, model
            folds["bin"] = preds["bin"] = "" if b is None else f"{b[0]:+.2f}..{b[1]:+.2f}"
            fold_rows.append(folds)
            pred_frames.append(preds)
            # permutation test
            null = None
            permpath = os.path.join(out, f"permutations_{_slug(tag)}.csv")
            n_perm = spec["n_permutations"]
            have = len(pd.read_csv(permpath)) if os.path.exists(permpath) else 0
            if n_perm and have < n_perm:
                if settings is None:   # rebuild training masks / C from the saved folds
                    settings = _settings_from_folds(d, spec, folds)
                null = _permutations(d, spec, feats, settings, n_perm, seed, n_jobs,
                                     permpath, verbose)
            elif n_perm:
                null = pd.read_csv(permpath).sort_values("perm").head(n_perm)
            n_classes = _n_classes(spec)
            p_good = GOOD_P / len(bins)          # Bonferroni over time bins
            for test, g in folds.groupby("test", sort=False):
                per_subj = g.groupby("subject")["bacc"].mean()
                obs = float(per_subj.mean()) if spec["cv"] != "loso" else float(g["bacc"].mean())
                p = _p(null[test], obs) if null is not None and test in null else np.nan
                chance = 1.0 / n_classes
                res_rows.append(dict(
                    model=model, bin=folds["bin"].iloc[0], test=test, bacc=obs,
                    bacc_sd=float(per_subj.std()), chance=chance, n_subjects=len(per_subj),
                    p=p, null_mean=float(null[test].mean()) if null is not None and test in null else np.nan,
                    null_95=float(null[test].quantile(0.95)) if null is not None and test in null else np.nan,
                    good=bool(p < p_good and obs >= chance + GOOD_MARGIN)
                    if not np.isnan(p) else False))
    folds = pd.concat(fold_rows, ignore_index=True)
    preds = pd.concat(pred_frames, ignore_index=True)
    results = pd.DataFrame(res_rows)
    folds.to_csv(os.path.join(out, "folds.csv"), index=False, float_format="%.5g")
    results.to_csv(os.path.join(out, "results.csv"), index=False, float_format="%.4g")
    sc = preds[preds.test == "_score"]
    cscores = (sc.groupby(["model", "bin", "cond", "subject"])["p_first"].mean()
               .reset_index())
    cscores.to_csv(os.path.join(out, "condition_scores.csv"), index=False,
                   float_format="%.4g")
    # held-out predictions, one file (time-resolved schemes keep per-bin files only)
    if not spec["time_bins"]:
        preds[preds.test != "_score"].to_csv(os.path.join(out, "predictions.csv"),
                                             index=False, float_format="%.4g")
    summary = _summary(spec, results, time.perf_counter() - t_start)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    render_page(out, save=True)
    if report:
        build_report(schemes_dir)
    if verbose:
        print(f"  done in {summary['seconds']:.0f} s; primary: {summary['headline']}",
              flush=True)
    return summary


def _slug(s):
    return s.lower().replace("+", "_").replace("@", "_").replace(".", "p")


def _n_classes(spec):
    if spec["time_labels"]:
        return len(spec["time_labels"])
    return len(set(spec["train"].values()))


def _settings_from_folds(d, spec, folds):
    tr_m, _ = _labels(d, spec["train"], spec)
    settings = {}
    for fold, trs, tes, groups in _splits(d, spec):
        r = folds[folds.fold.astype(str) == str(fold)]
        if len(r):
            settings[fold] = dict(C=float(r["C"].iloc[0]), train=trs & tr_m)
    return settings


def _summary(spec, results, seconds):
    r = results[results.bin == ""] if (results.bin == "").any() else results
    primary = list(spec["tests"])[0]
    prim = r[r.test == primary].sort_values("bacc", ascending=False)
    best = prim.iloc[0]
    other_good = results[results.good & ~((results.test == primary) & (results.bin == ""))]
    return dict(
        id=spec["id"], key=spec["key"], title=spec["title"], question=spec["question"],
        primary_test=primary, best_model=best["model"], bacc=float(best["bacc"]),
        chance=float(best["chance"]), p=float(best["p"]),
        good=bool(prim["good"].any()), n_good=int(results["good"].sum()),
        other_good=[f"{a['model']}:{a['test']}{(' ' + a['bin']) if a['bin'] else ''}"
                    for _, a in other_good.iterrows()],
        seconds=seconds,
        headline=f"{best['model']} {primary} bacc={best['bacc']:.3f} "
                 f"(chance {best['chance']:.2f}), p={best['p']:.3g}")


# --------------------------------------------------------------------------------------
# One-page summary and PDF report
# --------------------------------------------------------------------------------------

def _describe(spec):
    def fmt(m):
        if spec["time_labels"]:
            return ", ".join(m) + "  [labels: " + ", ".join(
                f"{k} {lo:g}..{hi:g} s" for k, (lo, hi) in spec["time_labels"].items()) + "]"
        inv = {}
        for c, l in m.items():
            inv.setdefault(l, []).append(c)
        return "  vs  ".join(f"{l} = {'+'.join(cs)}" for l, cs in inv.items())
    lines = [f"Question: {spec['question']} - {QUESTIONS[spec['question']]}",
             f"Train: {fmt(spec['train'])}"]
    for k, v in spec["tests"].items():
        lines.append(f"Test '{k}' (held-out {'subject' if spec['cv'] == 'loso' else 'time block'}): {fmt(v)}")
    lines.append(f"Features: {spec['features']} | windows: {spec['windows']} | transform: "
                 f"{spec['transform']} | classifier: {spec['classifier']} | CV: {spec['cv']}"
                 f"{' | time bins: ' + str(spec['time_bins']) + ' s' if spec['time_bins'] else ''}"
                 f" | permutations: {spec['n_permutations']}")
    lines.append(f"Why: {spec['rationale']}")
    return lines


def render_page(folder, save=True):
    """Draw the one-page summary of a saved scheme (same layout for every scheme)."""
    import textwrap
    import matplotlib
    import matplotlib.pyplot as plt
    import pandas as pd
    with open(os.path.join(folder, "spec.json"), encoding="utf-8") as fh:
        spec = json.load(fh)
    if spec.get("kind") == "matrix":
        return render_matrix_page(folder, save=save)
    for k in ("time_labels",):
        if spec.get(k):
            spec[k] = {a: tuple(float(x) for x in v) for a, v in spec[k].items()}
    res = pd.read_csv(os.path.join(folder, "results.csv"), keep_default_na=False,
                      na_values=["nan", "NaN"])
    folds = pd.read_csv(os.path.join(folder, "folds.csv"), dtype={"subject": str},
                        keep_default_na=False, na_values=["nan", "NaN"])
    cs = pd.read_csv(os.path.join(folder, "condition_scores.csv"), dtype={"subject": str},
                     keep_default_na=False, na_values=["nan", "NaN"])
    with open(os.path.join(folder, "summary.json"), encoding="utf-8") as fh:
        summ = json.load(fh)
    main = "SDTF+SPLV" if "SDTF+SPLV" in spec["models"] else spec["models"][0]
    colors = {"SDTF": "C0", "SPLV": "C1", "SDTF+SPLV": "C2"}

    plt.rcParams.update({"axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fig = plt.figure(figsize=(11.69, 8.27))
    mark = "  [GOOD]" if summ["good"] else ""
    fig.suptitle(f"Scheme {spec['id']:02d} - {spec['title']}{mark}", fontsize=14,
                 fontweight="bold", x=0.02, ha="left", y=0.985)
    text = "\n".join(textwrap.fill(l, 175, subsequent_indent="    ") for l in _describe(spec))
    fig.text(0.02, 0.945, text, fontsize=7.5, va="top", family="monospace")

    # table: model x test (time-resolved: main model per bin)
    ax_t = fig.add_axes([0.02, 0.50, 0.96, 0.33]); ax_t.axis("off")
    cols = ["model", "bin", "test", "bal. acc", "sd (subj)", "chance", "null 95%", "p", "good"]
    rows = [[r.model, r.bin, r.test, f"{r.bacc:.3f}", f"{r.bacc_sd:.3f}", f"{r.chance:.2f}",
             "" if pd.isna(r.null_95) else f"{r.null_95:.3f}",
             "" if pd.isna(r.p) else f"{r.p:.3g}", "YES" if r.good else ""]
            for r in res.itertuples()]
    if not spec.get("time_bins"):
        cols.remove("bin"); rows = [r[:1] + r[2:] for r in rows]
    if len(rows) > 14:
        rows = rows[:14] + [["..."] * len(cols)]
    tb = ax_t.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.15)
    for (i, j), cell in tb.get_celld().items():
        if i > 0 and rows[i - 1][-1] == "YES":
            cell.set_facecolor("#d8f0d8")

    # plot 1: per-subject balanced accuracy, model x test
    ax1 = fig.add_axes([0.05, 0.07, 0.27, 0.38])
    f0 = folds[folds.bin == ""] if (folds.bin == "").any() else folds[folds.model == main]
    tests = list(dict.fromkeys(f0.test))
    width = 0.8 / max(1, len(spec["models"]))
    for i, m in enumerate(spec["models"]):
        for j, t in enumerate(tests):
            g = f0[(f0.model == m) & (f0.test == t)].groupby("subject")["bacc"].mean()
            x = j + (i - (len(spec["models"]) - 1) / 2) * width
            ax1.scatter(np.full(len(g), x) + np.random.default_rng(0).uniform(-.05, .05, len(g)),
                        g, s=10, color=colors.get(m, "k"), alpha=0.6,
                        label=m if j == 0 else None)
            ax1.plot([x - width / 2.5, x + width / 2.5], [g.mean()] * 2, color=colors.get(m, "k"), lw=2.5)
            q = res[(res.model == m) & (res.test == t)]["null_95"]
            if len(q) and not pd.isna(q.iloc[0]) and (res.bin == "").any():
                ax1.plot([x - width / 2.5, x + width / 2.5], [q.iloc[0]] * 2, "k:", lw=1.2)
    ax1.axhline(res["chance"].iloc[0], color="0.4", lw=1)
    ax1.set(xticks=range(len(tests)), xticklabels=tests, ylabel="balanced accuracy",
            title="Per held-out subject\n(bar = mean, dotted = null 95%)")
    ax1.legend(fontsize=7, loc="upper right")

    # plot 2: accuracy over time (main model)
    ax2 = fig.add_axes([0.38, 0.07, 0.27, 0.38])
    pfile = os.path.join(folder, "predictions.csv")
    pr = None
    if os.path.exists(pfile):
        pr = pd.read_csv(pfile, usecols=["model", "test", "time", "y_true", "y_pred"],
                         keep_default_na=False, na_values=["nan", "NaN"])
        pr = pr[pr.model == main]
    if spec.get("time_bins"):
        rb = res[res.model == main].copy()
        rb["t"] = rb["bin"].str.split(r"\.\.").str[0].astype(float) + spec["time_bins"] / 2
        for t, g in rb.groupby("test", sort=False):
            ax2.plot(g["t"], g["bacc"], "o-", label=t)
            ax2.plot(g["t"], g["null_95"], ":", color="0.3")
        ax2.axhline(rb["chance"].iloc[0], color="0.4", lw=1)
        ax2.legend(fontsize=7)
    elif pr is not None and pr["time"].notna().any() and pr["time"].nunique() > 3:
        for t, g in pr.groupby("test", sort=False):
            acc = (g.assign(ok=g.y_true == g.y_pred).groupby(["time", "y_true"])["ok"].mean()
                   .groupby("time").mean())
            sm = acc.rolling(9, center=True, min_periods=1).mean()
            ax2.plot(sm.index, sm.values, label=t)
        ax2.axhline(res["chance"].iloc[0], color="0.4", lw=1)
        ax2.axvline(0, color="k", ls="--", lw=0.8)
        ax2.legend(fontsize=7)
    else:
        ax2.text(0.5, 0.5, "no time dimension\n(one sample per condition)", ha="center",
                 va="center", transform=ax2.transAxes)
    ax2.set(xlabel="window centre (s)", ylabel="balanced accuracy",
            title=f"Accuracy over time\n({main}, pooled subjects, 9-window running mean)")

    # plot 3: condition scores = P(first class) per condition (main model)
    ax3 = fig.add_axes([0.71, 0.07, 0.27, 0.38])
    first = (list(spec["time_labels"])[0] if spec.get("time_labels")
             else list(spec["train"].values())[0])
    c = cs[(cs.model == main)]
    if spec.get("time_bins"):
        c = c.groupby(["cond", "subject"])["p_first"].mean().reset_index()
    conds = [k for k in CONDITIONS + sorted(set(c.cond) - set(CONDITIONS)) if k in set(c.cond)]
    for i, k in enumerate(conds):
        v = c[c.cond == k]["p_first"]
        ax3.bar(i, v.mean(), color="0.8", edgecolor="k")
        ax3.scatter(np.full(len(v), i), v, s=8, color="k", zorder=3)
    ax3.axhline(0.5 if _n_classes(spec) == 2 else 1 / _n_classes(spec), color="0.4", lw=1)
    ax3.set(xticks=range(len(conds)), xticklabels=conds, ylim=(0, 1),
            ylabel=f"P('{first}')", title=f"Condition scores ({main})\nmean P('{first}') per held-out subject")
    ax3.tick_params(axis="x", labelsize=7, rotation=30)

    if save:
        fig.savefig(os.path.join(folder, "page.png"), dpi=110)
        fig.savefig(os.path.join(folder, "page.pdf"))
    return fig


def summary_table(schemes_dir):
    """DataFrame of every saved scheme's summary.json, ordered by id."""
    import pandas as pd
    rows = []
    for d in sorted(os.listdir(schemes_dir)):
        p = os.path.join(schemes_dir, d, "summary.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                rows.append(json.load(fh))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("id").reset_index(drop=True)
    return df


def build_report(schemes_dir, path=None):
    """Summary page + one page per saved scheme -> ``schemes_report.pdf``."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    path = path or os.path.join(schemes_dir, "schemes_report.pdf")
    df = summary_table(schemes_dir)
    if not len(df):
        return None
    df.to_csv(os.path.join(schemes_dir, "summary.csv"), index=False, float_format="%.4g")
    tmp = path + ".tmp"
    with PdfPages(tmp) as pdf:
        fig = plt.figure(figsize=(11.69, 8.27))
        fig.suptitle("Classification schemes - summary", fontsize=14, fontweight="bold",
                     x=0.02, ha="left")
        fig.text(0.02, 0.935,
                 "Balanced accuracy (mean over held-out subjects) of the best model on the "
                 "primary test; p from a within-subject label permutation test. GOOD = p < "
                 f"{GOOD_P} and >= chance + {GOOD_MARGIN:.2f}. 'Other good' lists further "
                 "model:test rows (e.g. transfer tests) meeting the same criterion; YES* = GOOD only on "
                 "such a non-primary test (listed). Controls (Q = C) are expected to be GOOD "
                 "(24, 26) or not (25, 32); see the conclusions page.",
                 fontsize=8, wrap=True, va="top")
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.85]); ax.axis("off")
        cols = ["#", "scheme", "Q", "primary test", "best model", "bal. acc", "chance", "p",
                "GOOD", "other good"]
        rows = [[f"{r.id:02d}", r.title[:62], r.question, r.primary_test, r.best_model,
                 f"{r.bacc:.3f}", f"{r.chance:.2f}", f"{r.p:.3g}", "YES" if r.good else ("YES*" if len(r.other_good) else ""),
                 ", ".join(r.other_good)[:45]] for r in df.itertuples()]
        tb = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="left",
                      colWidths=[0.03, 0.33, 0.03, 0.08, 0.08, 0.06, 0.05, 0.06, 0.05, 0.23])
        tb.auto_set_font_size(False); tb.set_fontsize(7); tb.scale(1, 1.08)
        for (i, j), cell in tb.get_celld().items():
            if i > 0 and rows[i - 1][8] == "YES":
                cell.set_facecolor("#d8f0d8")
            elif i > 0 and rows[i - 1][8] == "YES*":
                cell.set_facecolor("#ebf7eb")
        pdf.savefig(fig); plt.close(fig)
        notes = os.path.join(schemes_dir, "conclusions.txt")
        if os.path.exists(notes):           # optional free-text page after the summary
            with open(notes, encoding="utf-8") as fh:
                text = fh.read()
            fig = plt.figure(figsize=(11.69, 8.27))
            fig.text(0.03, 0.96, text, fontsize=8.6, va="top", ha="left",
                     family="DejaVu Sans Mono", linespacing=1.35)
            pdf.savefig(fig); plt.close(fig)
        for r in df.itertuples():
            fig = render_page(os.path.join(schemes_dir, r.key), save=False)
            pdf.savefig(fig); plt.close(fig)
    try:
        os.replace(tmp, path)
    except PermissionError:   # the PDF is open in a viewer
        alt = path.replace(".pdf", f"_{time.strftime('%H%M%S')}.pdf")
        os.replace(tmp, alt)
        warnings.warn(f"{path} is open; report written to {alt}")
        path = alt
    return path


# --------------------------------------------------------------------------------------
# Scheme kind "matrix": one one-vs-rest model per condition, tested on every condition of
# held-out subject triplets -> 6 x 6 matrix of "says c" rates
# --------------------------------------------------------------------------------------

def triplet_folds(subjects, n_folds=10, size=3, seed=0):
    """``n_folds`` distinct held-out groups of ``size`` subjects, drawn from concatenated
    random orders of the subjects, so every subject is held out equally often (+/- 1)."""
    rng = np.random.default_rng(seed)
    subjects = sorted(subjects)
    for _ in range(10000):
        seq = []
        while len(seq) < n_folds * size:
            seq += list(rng.permutation(subjects))
        folds = [sorted(str(x) for x in seq[i * size:(i + 1) * size]) for i in range(n_folds)]
        if all(len(set(f)) == size for f in folds) and len({tuple(f) for f in folds}) == n_folds:
            return folds
    raise RuntimeError("could not draw distinct folds")


def _matrix_rates(pred, cond_te, subj_te):
    """[(test condition d, subject, rate of 'says c')]."""
    out = []
    for d in CONDITIONS:
        for s in np.unique(subj_te):
            k = (cond_te == d) & (subj_te == s)
            if k.any():
                out.append((d, s, float(pred[k].mean())))
    return out


def _matrix_fit_task(X, cond, subj, test_subj, c, Cs):
    te = np.isin(subj, test_subj)
    y = cond == c
    model, C = _fit("lr", X[~te], y[~te], subj[~te], Cs, n_jobs=1)
    pred = model.predict(X[te])
    return C, _matrix_rates(pred, cond[te], subj[te])


def _matrix_perm_task(X, cond, subj, folds, Cs_best, perm, seed):
    """One permutation: condition labels shuffled within each training subject (same
    shuffle for the 6 models of a fold); returns {"c|d": rate averaged over folds}."""
    from sklearn.exceptions import ConvergenceWarning
    acc = {}
    for f, test_subj in enumerate(folds):
        te = np.isin(subj, test_subj)
        rng = np.random.default_rng([seed, perm, f])
        cp = cond.copy()
        for s in np.unique(subj[~te]):
            k = np.where(subj == s)[0]
            cp[k] = rng.permutation(cp[k])
        for c in CONDITIONS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                m = _estimator("lr", Cs_best[(f, c)]).fit(X[~te], cp[~te] == c)
            pred = m.predict(X[te])
            for d in CONDITIONS:
                acc.setdefault((c, d), []).append(float(pred[cond[te] == d].mean()))
    out = {f"{c}|{d}": float(np.mean(v)) for (c, d), v in acc.items()}
    out["perm"] = perm
    return out


def _bacc_from_matrix(M):
    """One-vs-rest balanced accuracy of each row model from a {(c, d): rate} matrix
    (the five 'rest' conditions have equal window counts)."""
    return {c: 0.5 * (M[(c, c)] + np.mean([1 - M[(c, d)] for d in CONDITIONS if d != c]))
            for c in CONDITIONS}


def run_matrix_scheme(spec, schemes_dir, cache_dir, tables_dir, global_plv_dir=None,
                      Cs=DEFAULT_CS, seed=0, n_jobs=-1, overwrite=False, report=True,
                      verbose=True):
    """Run a ``kind="matrix"`` scheme. Saves ``spec.json``, ``triplets.csv``,
    ``rates_<model>.csv`` (fold x model-condition c x test condition d x subject, with C),
    ``permutations_<model>.csv`` (one column per cell "c|d"), ``matrix.csv`` (model x c x d:
    rate, sd over folds, null mean / 2.5% / 97.5%, two-sided p), ``folds.csv`` (fold x c:
    one-vs-rest balanced accuracy), ``results.csv``, ``summary.json``, page. Resumable."""
    import pandas as pd
    from joblib import Parallel, delayed
    from .connectivity import _n_workers
    out = scheme_dir(schemes_dir, spec)
    if overwrite and os.path.isdir(out):
        import shutil
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "spec.json"), "w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2, default=str)
    t_start = time.perf_counter()
    if verbose:
        print(f"[{spec['key']}] {spec['title']}", flush=True)
    data = prepare(load_feature_set(spec["features"], cache_dir, tables_dir, global_plv_dir),
                   spec)
    data = data[data.cond.isin(CONDITIONS)].reset_index(drop=True)
    subj, cond = data.subject.to_numpy(), data.cond.to_numpy()
    folds = triplet_folds(np.unique(subj), spec["n_folds"], spec["fold_size"], seed)
    pd.DataFrame([dict(fold=f, subjects=" ".join(t)) for f, t in enumerate(folds)]).to_csv(
        os.path.join(out, "triplets.csv"), index=False)
    workers = _n_workers(n_jobs)
    mat_rows, res_rows, fold_rows = [], [], []
    for model in spec["models"]:
        feats = [c for c in _feature_cols(data) if c.split("_", 1)[0] in MODELS[model]]
        X = data[feats].to_numpy(np.float64)
        rpath = os.path.join(out, f"rates_{_slug(model)}.csv")
        if os.path.exists(rpath):
            rates = pd.read_csv(rpath, dtype={"subject": str})
        else:
            if verbose:
                print(f"  {model}: {len(data)} windows x {len(feats)} features, "
                      f"{len(folds)} folds x 6 models", flush=True)
            t0 = time.perf_counter()
            tasks = [(f, c) for f in range(len(folds)) for c in CONDITIONS]
            res = Parallel(n_jobs=workers)(
                delayed(_matrix_fit_task)(X, cond, subj, folds[f], c, Cs) for f, c in tasks)
            rates = pd.DataFrame([dict(fold=f, c=c, C=C, d=d, subject=s, rate=r)
                                  for (f, c), (C, rows) in zip(tasks, res)
                                  for d, s, r in rows])
            rates.to_csv(rpath, index=False, float_format="%.5g")
            if verbose:
                print(f"    fits done ({time.perf_counter() - t0:.0f} s)", flush=True)
        fold_rates = rates.groupby(["fold", "c", "d"])["rate"].mean()
        cells = fold_rates.groupby(["c", "d"]).agg(["mean", "std"])
        M = {k: float(v) for k, v in cells["mean"].items()}
        sd = {k: float(v) for k, v in cells["std"].items()}
        Cs_best = {(int(f), c): float(C) for (f, c), C in
                   rates.groupby(["fold", "c"])["C"].first().items()}
        # permutations (resumable, appended in batches)
        ppath = os.path.join(out, f"permutations_{_slug(model)}.csv")
        n_perm = spec["n_permutations"]
        done = pd.read_csv(ppath) if os.path.exists(ppath) else pd.DataFrame(columns=["perm"])
        todo = [p for p in range(n_perm) if p not in set(done["perm"])]
        t0 = time.perf_counter()
        for b in range(0, len(todo), workers):
            part = Parallel(n_jobs=workers)(
                delayed(_matrix_perm_task)(X, cond, subj, folds, Cs_best, p, seed)
                for p in todo[b:b + workers])
            pd.DataFrame(part).to_csv(ppath, mode="a", header=not os.path.exists(ppath),
                                      index=False, float_format="%.5g")
            if verbose:
                print(f"    permutations {len(done) + b + len(part)}/{n_perm} "
                      f"({time.perf_counter() - t0:.0f} s)", flush=True)
        null = pd.read_csv(ppath).sort_values("perm").head(n_perm)
        null_bacc = pd.DataFrame([_bacc_from_matrix({(c, d): r[f"{c}|{d}"] for c in CONDITIONS
                                                     for d in CONDITIONS})
                                  for _, r in null.iterrows()])
        # row-centred values (rate minus the mean rate of that model over the 6 conditions):
        # a model that is shifted as a whole on new subjects (says "c" more or less often for
        # everything) is not discriminating; only deviations within a row are informative.
        row_mean = {c: np.mean([M[(c, d)] for d in CONDITIONS]) for c in CONDITIONS}
        null_row = {c: null[[f"{c}|{d}" for d in CONDITIONS]].mean(axis=1).to_numpy()
                    for c in CONDITIONS}
        for c in CONDITIONS:
            for d in CONDITIONS:
                nv = null[f"{c}|{d}"].to_numpy()
                dev = np.abs(nv - nv.mean())
                nc = nv - null_row[c]
                oc = M[(c, d)] - row_mean[c]
                mat_rows.append(dict(
                    model=model, c=c, d=d, rate=M[(c, d)], rate_sd=sd[(c, d)],
                    null_mean=nv.mean(), null_lo=np.quantile(nv, 0.025),
                    null_hi=np.quantile(nv, 0.975),
                    p_two=float((1 + np.sum(dev >= abs(M[(c, d)] - nv.mean()) - 1e-12))
                                / (1 + len(nv))),
                    rate_centred=oc, null_centred_lo=np.quantile(nc, 0.025),
                    null_centred_hi=np.quantile(nc, 0.975),
                    p_centred=float((1 + np.sum(np.abs(nc - nc.mean())
                                                >= abs(oc - nc.mean()) - 1e-12))
                                    / (1 + len(nc)))))
        # per-fold one-vs-rest balanced accuracy
        for f in range(len(folds)):
            Mfold = {(c, d): float(fold_rates.loc[(f, c, d)]) for c in CONDITIONS
                     for d in CONDITIONS}
            for c, b in _bacc_from_matrix(Mfold).items():
                fold_rows.append(dict(fold=f, subjects=" ".join(folds[f]), model=model,
                                      test=c, C=Cs_best[(f, c)], bacc=b))
        obs = _bacc_from_matrix(M)
        fb = pd.DataFrame(fold_rows)
        for c in CONDITIONS:
            p = _p(null_bacc[c], obs[c])
            res_rows.append(dict(
                model=model, bin="", test=c, bacc=obs[c],
                bacc_sd=float(fb[(fb.model == model) & (fb.test == c)].bacc.std()),
                chance=0.5, n_subjects=len(np.unique(subj)), p=p,
                null_mean=float(null_bacc[c].mean()),
                null_95=float(null_bacc[c].quantile(0.95)),
                good=bool(p < GOOD_P and obs[c] >= 0.5 + GOOD_MARGIN)))
    pd.DataFrame(mat_rows).to_csv(os.path.join(out, "matrix.csv"), index=False,
                                  float_format="%.4g")
    pd.DataFrame(fold_rows).to_csv(os.path.join(out, "folds.csv"), index=False,
                                   float_format="%.5g")
    results = pd.DataFrame(res_rows)
    results.to_csv(os.path.join(out, "results.csv"), index=False, float_format="%.4g")
    summary = _summary(spec, results, time.perf_counter() - t_start)
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=float)
    render_matrix_page(out, save=True)
    if report:
        build_report(schemes_dir)
    if verbose:
        print(f"  done in {summary['seconds']:.0f} s; primary: {summary['headline']}",
              flush=True)
    return summary


def render_matrix_page(folder, save=True):
    """One page for a matrix scheme: description, one-vs-rest table, one 6 x 6 heatmap per
    model (cells: rate of 'says c'; * = outside the permutation null, two-sided p < .05)."""
    import textwrap
    import matplotlib.pyplot as plt
    import pandas as pd
    with open(os.path.join(folder, "spec.json"), encoding="utf-8") as fh:
        spec = json.load(fh)
    with open(os.path.join(folder, "summary.json"), encoding="utf-8") as fh:
        summ = json.load(fh)
    res = pd.read_csv(os.path.join(folder, "results.csv"))
    mat = pd.read_csv(os.path.join(folder, "matrix.csv"))
    trip = pd.read_csv(os.path.join(folder, "triplets.csv"), dtype=str)
    plt.rcParams.update({"axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8})
    fig = plt.figure(figsize=(11.69, 8.27))
    mark = "  [GOOD]" if summ["good"] else ""
    fig.suptitle(f"Scheme {spec['id']:02d} - {spec['title']}{mark}", fontsize=14,
                 fontweight="bold", x=0.02, ha="left", y=0.985)
    lines = [f"Question: {spec['question']} - {QUESTIONS[spec['question']]}",
             "Models: one per condition c (c vs the other 5, class-balanced logistic regression,"
             f" C tuned by subject-grouped inner CV); features {spec['features']}, windows "
             f"{spec['windows']}; permutations: {spec['n_permutations']} (condition labels "
             "shuffled within each training subject).",
             "Held-out triplets: " + "; ".join(trip.subjects),
             f"Why: {spec['rationale']}"]
    text = "\n".join(textwrap.fill(l, 175, subsequent_indent="    ") for l in lines)
    fig.text(0.02, 0.945, text, fontsize=7.5, va="top", family="monospace")
    ax_t = fig.add_axes([0.02, 0.64, 0.96, 0.15]); ax_t.axis("off")
    rows = []
    for m in spec["models"]:
        r = res[res.model == m].set_index("test")
        rows.append([m] + [f"{r.loc[c, 'bacc']:.3f} (p={r.loc[c, 'p']:.3g})"
                           + (" GOOD" if r.loc[c, "good"] else "") for c in CONDITIONS])
    tb = ax_t.table(cellText=rows, colLabels=["one-vs-rest bal. acc"] + CONDITIONS,
                    loc="upper center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.4)
    for (i, j), cell in tb.get_celld().items():
        if i > 0 and j > 0 and "GOOD" in rows[i - 1][j]:
            cell.set_facecolor("#d8f0d8")
    n = len(spec["models"])
    axes = []
    for k, m in enumerate(spec["models"]):
        ax = fig.add_axes([0.06 + k * (0.88 / n), 0.09, 0.88 / n - 0.06, 0.47])
        axes.append(ax)
        g = mat[mat.model == m]
        R = g.pivot(index="c", columns="d", values="rate").loc[CONDITIONS, CONDITIONS]
        RC = g.pivot(index="c", columns="d", values="rate_centred").loc[CONDITIONS, CONDITIONS]
        P = g.pivot(index="c", columns="d", values="p_centred").loc[CONDITIONS, CONDITIONS]
        im = ax.imshow(RC.to_numpy(), cmap="RdBu_r", vmin=-0.15, vmax=0.15)
        for i in range(6):
            for j in range(6):
                star = "*" if P.iat[i, j] < 0.05 else ""
                ax.text(j, i, f"{R.iat[i, j]:.2f}{star}\n({RC.iat[i, j]:+.2f})", ha="center",
                        va="center", fontsize=6.5,
                        fontweight="bold" if i == j else "normal")
        ax.set(xticks=range(6), xticklabels=CONDITIONS, yticks=range(6),
               yticklabels=CONDITIONS, xlabel="test condition d (held-out subjects)",
               ylabel="model c (c vs rest)" if k == 0 else "",
               title=f"{m}: P(model c says c | condition d)")
        ax.tick_params(axis="x", rotation=30)
    fig.colorbar(im, ax=axes, shrink=0.6, label="rate - row mean")
    fig.text(0.02, 0.012, textwrap.fill(
        "Cell: share of condition d's windows that model c labels as c (mean over folds); in "
        "brackets and as colour: minus the row mean (whole-row shifts on new subjects carry no "
        "discrimination). * = row-centred value outside the permutation null, two-sided "
        "p < .05, uncorrected (36 cells: ~2 expected by chance). A working model has a red "
        "diagonal.", 200), fontsize=7)
    if save:
        fig.savefig(os.path.join(folder, "page.png"), dpi=110)
        fig.savefig(os.path.join(folder, "page.pdf"))
    return fig
