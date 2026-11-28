"""PDF report of the main analysis (``results_analysis.ipynb``): classification problems
(a)-(d), model comparisons, classifier weights and the step-4 band statistics.

Only reads the files saved under ``<result_dir>`` (``classification/``, ``band_stats/``,
``features/``); nothing is recomputed. ``build_results_report(result_dir)`` writes
``<result_dir>/results_report.pdf`` (A4 landscape, one topic per page).
"""
import json
import os
import textwrap
import time
import warnings

import numpy as np

from .features import BANDS, ROIS, CONDITIONS, roi_table

MODELS = ["SDTF", "SPLV", "SDTF+SPLV"]
MODEL_COLORS = {"SDTF": "C0", "SPLV": "C1", "SDTF+SPLV": "C2"}
LANG_COLORS = {"it": "#0072B2", "sp": "#D55E00", "ja": "#009E73"}
GOOD_P, GOOD_MARGIN = 0.01, 0.10          # same criterion as the schemes report
PROBLEM_TITLES = {
    "6class": "(a) Six conditions (it/sp/ja x fw/bw)",
    "fw_vs_bw": "(b) Forward vs backward, pooled over languages",
    "it_vs_nonit": "(d) Italian vs non-Italian (forward speech only)",
}
A4 = (11.69, 8.27)


def _slug(model):
    return model.lower().replace("+", "_")


def _read(result_dir, problem, model, what):
    import pandas as pd
    p = os.path.join(result_dir, "classification", problem, _slug(model), f"{what}.csv")
    return pd.read_csv(p, dtype={"subject": str}) if os.path.exists(p) else None


def _summary(result_dir, problem, model):
    p = os.path.join(result_dir, "classification", problem, _slug(model), "summary.json")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _smooth(y, k=9):
    y, w = np.asarray(y, float), np.ones(k)
    return np.convolve(y, w, mode="same") / np.convolve(np.ones_like(y), w, mode="same")


def _mark(p, score, chance):
    if p is None or not np.isfinite(p):
        return ""
    if p < GOOD_P and score >= chance + GOOD_MARGIN:
        return "GOOD"
    return "p<.05" if p < 0.05 else ""


def _header(fig, title, lines, y=0.94, width=175):
    fig.suptitle(title, fontsize=14, fontweight="bold", x=0.02, ha="left", y=0.985)
    text = "\n".join(textwrap.fill(l, width, subsequent_indent="    ") for l in lines)
    fig.text(0.02, y, text, fontsize=7.5, va="top", family="monospace")


def _table(ax, rows, cols, highlight_col=None, fontsize=7.5, scale=1.25, widths=None):
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center",
                  colWidths=widths)
    tb.auto_set_font_size(False); tb.set_fontsize(fontsize); tb.scale(1, scale)
    if highlight_col is not None:
        for (i, j), cell in tb.get_celld().items():
            if i > 0:
                v = rows[i - 1][highlight_col]
                if v == "GOOD":
                    cell.set_facecolor("#d8f0d8")
                elif v == "p<.05":
                    cell.set_facecolor("#f2f8e6")
    return tb


def _time_accuracy(pred, group=None):
    """mean over subjects of the per-(subject, time) accuracy; optional grouping column."""
    p = pred.assign(ok=(pred.y_true == pred.y_pred).astype(float))
    keys = ([group] if group else []) + ["subject", "time"]
    a = p.groupby(keys)["ok"].mean()
    return a.groupby(([group] if group else []) + ["time"]).mean()


# --------------------------------------------------------------------------------------
# pages
# --------------------------------------------------------------------------------------

def _page_summary(result_dir):
    import matplotlib.pyplot as plt
    import pandas as pd
    c = os.path.join(result_dir, "classification")
    summ = pd.read_csv(os.path.join(c, "summary.csv"))
    perl = pd.read_csv(os.path.join(c, "per_language.csv"))
    fi = pd.read_csv(os.path.join(result_dir, "features", "feature_info.csv"))
    n_win = int(summ[summ.problem == "6class"].n_windows.iloc[0])
    fig = plt.figure(figsize=A4)
    _header(fig, "Main analysis - summary", [
        "Data: 14 native Italian listeners, 6 conditions (Italian / Spanish / Japanese speech, "
        "forward / time-reversed), sliding windows every 10 ms (centres -1.25 .. 3.25 s), "
        f"{n_win} windows in total.",
        f"Features: ROI-averaged connectivity, 5 ROIs x 4 bands: SDTF (directed, "
        f"{(fi.measure == 'sdtf').sum()}) and SPLV (undirected, {(fi.measure == 'splv').sum()}); "
        "models use SDTF, SPLV or both.",
        "Classifier: standardised logistic regression, leave-one-subject-out (LOSO); C tuned by "
        "subject-grouped inner CV. p: permutation test (1000 permutations, labels shuffled "
        "within each training subject).",
        f"Marks: GOOD = p < {GOOD_P} and score >= chance + {GOOD_MARGIN:.2f} (as in the schemes "
        "report); p<.05 = significant but small. Score = accuracy (a-c; balanced classes) or "
        "ROC AUC (d, no permutation test).",
    ])
    rows = []
    for r in summ.itertuples():
        auc = r.auc if np.isfinite(r.auc) else np.nan
        score = r.accuracy if r.problem != "it_vs_nonit" else auc
        p = r.p_permutation if np.isfinite(r.p_permutation) else np.nan
        rows.append([PROBLEM_TITLES[r.problem].split(" ", 1)[0] + " " + r.problem, r.model,
                     f"{r.accuracy:.3f}", f"{r.accuracy_sd:.3f}",
                     "" if np.isnan(auc) else f"{auc:.3f}", f"{r.chance:.3f}",
                     "" if np.isnan(p) else f"{p:.3g}",
                     "" if np.isnan(r.null_mean) else f"{r.null_mean:.3f}",
                     _mark(p, score, r.chance)])
    fig.text(0.02, 0.775, "Classification (main problems)", fontsize=10, fontweight="bold")
    _table(fig.add_axes([0.02, 0.43, 0.96, 0.34]), rows,
           ["problem", "model", "accuracy", "sd (subj)", "AUC", "chance", "p (perm.)",
            "null mean", "mark"], highlight_col=8)
    rows = [[f"(c) fw vs bw, {r.language}", r.model, f"{r.accuracy:.3f}", f"{r.f1_macro:.3f}",
             "0.500", f"{r.p_permutation:.3g}", _mark(r.p_permutation, r.accuracy, 0.5)]
            for r in perl.itertuples()]
    fig.text(0.02, 0.405, "(c) Forward vs backward within each language (model of (b), scored "
             "per language)", fontsize=10, fontweight="bold")
    _table(fig.add_axes([0.02, 0.04, 0.60, 0.36]), rows,
           ["problem", "model", "accuracy", "F1", "chance", "p (perm.)", "mark"],
           highlight_col=6)
    sig = [f"{r[0]} {r[1]}: {r[2]} (p={r[5]})" for r in rows if r[6]]
    txt = ("Reading: nothing reaches GOOD. The 6-class problem (a), pooled fw vs bw (b) and "
           "it vs non-it (d) are at chance. ")
    txt += ("Significant (p < .05): " + "; ".join(sig) + ". ") if sig else ""
    txt += ("The only consistent signal is forward vs backward for SPANISH; the classification "
            "schemes (output/schemes/schemes_report.pdf) confirm it with stronger "
            "representations (schemes 22, 23, 33, 34: 0.61-0.68, p = .002).")
    fig.text(0.65, 0.39, textwrap.fill(txt, 60), fontsize=8.5, va="top")
    return fig


def _page_features(result_dir):
    import matplotlib.pyplot as plt
    import pandas as pd
    from .explore import plot_rois
    fig = plt.figure(figsize=A4)
    _header(fig, "Features: ROIs and bands", [
        "Each feature is the mean of the channel-pair connectivity over the electrodes of two "
        "ROIs and the frequency bins of one band (within-ROI pairs exclude a channel with "
        "itself). SDTF features are directed (A->B, all 25 ordered ROI pairs); SPLV features "
        "are undirected (15 pairs incl. within-ROI). Names: sdtf_<band>_<A>-><B>, "
        "splv_<band>_<A>-<B>.",
        "ROI electrodes: 10-10 labels mapped to HydroCel channels (HYDROCEL128_1010). Note: for "
        "FC5, FC6, CP5, CP6 this mapping uses a neighbouring electrode, not the official EGI "
        "equivalent (FC5 E28, FC6 E117, CP5 E47, CP6 E98; Luu & Ferree 2005).",
    ])
    ax = fig.add_axes([0.02, 0.03, 0.46, 0.80])
    plot_rois(ROIS, ax=ax, fontsize=8)
    rt = roi_table(ROIS)
    rows = [[r.roi, r.label_1010, r.channel] for r in rt.itertuples()]
    _table(fig.add_axes([0.68, 0.40, 0.28, 0.43]), rows, ["ROI", "10-10", "HydroCel"],
           fontsize=7.5, scale=1.1)
    bb = os.path.join(result_dir, "features", "band_bins.csv")
    if os.path.exists(bb):
        rows = [[r.band, f"{r.lo_hz:g}-{r.hi_hz:g}",
                 " .. ".join(str(r.bins_hz).split()[::max(1, len(str(r.bins_hz).split()) - 1)]),
                 r.n_bins]
                for r in pd.read_csv(bb).itertuples()]
    else:
        rows = [[k, f"{lo}-{hi}", "", ""] for k, (lo, hi) in BANDS.items()]
    _table(fig.add_axes([0.68, 0.12, 0.28, 0.22]), rows,
           ["band", "range (Hz)", "bins (Hz)", "n bins"], fontsize=7.5, scale=1.2)
    return fig


def _null_panel(ax, result_dir, problem, column="all", models=MODELS):
    for m in models:
        perm = _read(result_dir, problem, m, "permutations")
        if perm is None or column not in perm:
            continue
        folds = _read(result_dir, problem, m, "folds")
        obs = folds["accuracy" if column == "all" else f"accuracy_{column}"].mean()
        ax.hist(perm[column], bins=40, histtype="step", color=MODEL_COLORS[m], lw=1.2)
        ax.axvline(obs, color=MODEL_COLORS[m], lw=2, label=f"{m}: {obs:.3f}")
    ax.set(xlabel="mean accuracy (LOSO)", ylabel="permutations",
           title="Permutation null (step) and observed (line)")
    ax.legend(fontsize=7)


def _subject_panel(ax, result_dir, problem, metric="accuracy", chance=0.5, columns=None):
    """dots = subjects, bar = mean; columns: list of (label, model, column)."""
    rng = np.random.default_rng(0)
    columns = columns or [(m, m, metric) for m in MODELS]
    for i, (lab, m, col) in enumerate(columns):
        f = _read(result_dir, problem, m, "folds")
        if f is None or col not in f:
            continue
        v = f[col].to_numpy(float)
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=12, color=MODEL_COLORS[m],
                   alpha=0.7)
        ax.hlines(v.mean(), i - 0.3, i + 0.3, color="k", lw=2)
    ax.axhline(chance, color="0.4", lw=1, ls="--")
    ax.set_xticks(range(len(columns)), [c[0] for c in columns], fontsize=7)
    ax.set(ylabel=metric, title="Per held-out subject (bar = mean, dashed = chance)")


def _time_panel(ax, result_dir, problem, chance, group=None, model="SDTF+SPLV"):
    pred = _read(result_dir, problem, model, "predictions")
    if group:
        acc = _time_accuracy(pred, group)
        for g, s in acc.groupby(level=0):
            s = s.droplevel(0)
            ax.plot(s.index, _smooth(s.values), color=LANG_COLORS.get(g), label=f"{g}")
    else:
        for m in MODELS:
            pr = pred if m == model else _read(result_dir, problem, m, "predictions")
            s = _time_accuracy(pr)
            ax.plot(s.index, _smooth(s.values), color=MODEL_COLORS[m], label=m)
    ax.axhline(chance, color="0.4", lw=1, ls="--")
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.set(xlabel="window centre (s)", ylabel="accuracy",
           title=f"Accuracy over time ({model if group else 'all models'}; mean over "
                 "subjects, 9-window running mean)")
    ax.legend(fontsize=7)


def _problem_rows(result_dir, problem):
    rows = []
    for m in MODELS:
        s = _summary(result_dir, problem, m)
        perm = _read(result_dir, problem, m, "permutations")
        p = s.get("p_permutation")
        p = np.nan if p is None else p
        n95 = perm["all"].quantile(0.95) if perm is not None else np.nan
        score = s["accuracy"] if problem != "it_vs_nonit" else s.get("auc", np.nan)
        rows.append([m, s["n_features"], f"{s['accuracy']:.3f}", f"{s['accuracy_sd']:.3f}",
                     "" if s.get("auc") is None else f"{s['auc']:.3f}", f"{s['chance']:.3f}",
                     "" if np.isnan(n95) else f"{n95:.3f}", "" if np.isnan(p) else f"{p:.3g}",
                     ", ".join(f"{k}:{v}" for k, v in s.get("best_C", {}).items()),
                     _mark(p, score, s["chance"])])
    return rows


PROBLEM_COLS = ["model", "n feat.", "accuracy", "sd (subj)", "AUC", "chance", "null 95%",
                "p", "chosen C (n folds)", "mark"]


def _page_6class(result_dir):
    import matplotlib.pyplot as plt
    import pandas as pd
    fig = plt.figure(figsize=A4)
    _header(fig, PROBLEM_TITLES["6class"], [
        "Question: can the six conditions be told apart from connectivity in a subject the "
        "model has never seen? Chance = 1/6. Score = accuracy over all held-out windows.",
    ])
    _table(fig.add_axes([0.02, 0.73, 0.96, 0.16]), _problem_rows(result_dir, "6class"),
           PROBLEM_COLS, highlight_col=9, widths=[.09, .06, .08, .08, .06, .07, .08, .07, .3, .06])
    _subject_panel(fig.add_axes([0.05, 0.38, 0.27, 0.30]), result_dir, "6class",
                   chance=1 / 6)
    _null_panel(fig.add_axes([0.38, 0.38, 0.27, 0.30]), result_dir, "6class")
    _time_panel(fig.add_axes([0.05, 0.05, 0.60, 0.25]), result_dir, "6class", 1 / 6)
    ax = fig.add_axes([0.72, 0.08, 0.26, 0.58])
    conf = _read(result_dir, "6class", "SDTF+SPLV", "confusion")
    conf = pd.read_csv(os.path.join(result_dir, "classification", "6class", "sdtf_splv",
                                    "confusion.csv"), index_col=0)
    M = conf.to_numpy(float)
    M = M / M.sum(1, keepdims=True)
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=max(0.35, M.max()))
    labs = [c.replace("true_", "") for c in conf.index]
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="w" if M[i, j] < 0.25 else "k")
    ax.set_xticks(range(len(labs)), labs, rotation=45, fontsize=7)
    ax.set_yticks(range(len(labs)), labs, fontsize=7)
    ax.set(xlabel="predicted", ylabel="true",
           title="Confusion (SDTF+SPLV, row-normalised;\nchance 0.17)")
    plt.colorbar(im, ax=ax, shrink=0.6)
    return fig


def _page_fwbw(result_dir):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=A4)
    _header(fig, PROBLEM_TITLES["fw_vs_bw"], [
        "Question: does time reversal (speech vs non-speech with the same spectrum) change "
        "connectivity in a way that generalises to new subjects? One model on all three "
        "languages; chance = 0.5.",
    ])
    _table(fig.add_axes([0.02, 0.73, 0.96, 0.16]), _problem_rows(result_dir, "fw_vs_bw"),
           PROBLEM_COLS, highlight_col=9, widths=[.09, .06, .08, .08, .06, .07, .08, .07, .3, .06])
    _subject_panel(fig.add_axes([0.05, 0.38, 0.40, 0.30]), result_dir, "fw_vs_bw")
    _null_panel(fig.add_axes([0.55, 0.38, 0.40, 0.30]), result_dir, "fw_vs_bw")
    _time_panel(fig.add_axes([0.05, 0.05, 0.90, 0.25]), result_dir, "fw_vs_bw", 0.5)
    return fig


def _page_per_language(result_dir):
    import matplotlib.pyplot as plt
    import pandas as pd
    fig = plt.figure(figsize=A4)
    _header(fig, "(c) Forward vs backward within each language", [
        "The pooled fw-vs-bw model of (b), scored separately on each language of the held-out "
        "subject; p from the same permutations (null per language). Only Spanish departs "
        "from chance.",
    ])
    perl = pd.read_csv(os.path.join(result_dir, "classification", "per_language.csv"))
    rows = [[r.language, r.model, f"{r.accuracy:.3f}", f"{r.f1_macro:.3f}",
             f"{r.p_permutation:.3g}", _mark(r.p_permutation, r.accuracy, 0.5)]
            for r in perl.itertuples()]
    _table(fig.add_axes([0.02, 0.50, 0.40, 0.38]), rows,
           ["language", "model", "accuracy", "F1", "p", "mark"], highlight_col=5, scale=1.15)
    cols = [(f"{l}\n{m}", m, f"accuracy_{l}") for l in ("it", "sp", "ja") for m in MODELS]
    _subject_panel(fig.add_axes([0.48, 0.52, 0.50, 0.34]), result_dir, "fw_vs_bw",
                   columns=cols)
    ax = fig.add_axes([0.05, 0.06, 0.35, 0.36])
    for l in ("it", "sp", "ja"):
        perm = _read(result_dir, "fw_vs_bw", "SDTF", "permutations")
        f = _read(result_dir, "fw_vs_bw", "SDTF", "folds")
        ax.hist(perm[l], bins=40, histtype="step", color=LANG_COLORS[l], lw=1.2)
        ax.axvline(f[f"accuracy_{l}"].mean(), color=LANG_COLORS[l], lw=2,
                   label=f"{l}: {f[f'accuracy_{l}'].mean():.3f}")
    ax.set(xlabel="mean accuracy", title="SDTF model: null (step) and observed per language")
    ax.legend(fontsize=7)
    _time_panel(fig.add_axes([0.47, 0.06, 0.51, 0.36]), result_dir, "fw_vs_bw", 0.5,
                group="language", model="SDTF")
    return fig


def _page_itnonit(result_dir):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=A4)
    _header(fig, PROBLEM_TITLES["it_vs_nonit"], [
        "Question (side result): is the native language (Italian, forward) distinguishable "
        "from the two foreign ones (Spanish + Japanese, forward)? Class-balanced; scored by "
        "ROC AUC (0.5 = chance); no permutation test was planned for this problem.",
    ])
    _table(fig.add_axes([0.02, 0.73, 0.96, 0.16]), _problem_rows(result_dir, "it_vs_nonit"),
           PROBLEM_COLS, highlight_col=9, widths=[.09, .06, .08, .08, .06, .07, .08, .07, .3, .06])
    _subject_panel(fig.add_axes([0.05, 0.38, 0.40, 0.30]), result_dir, "it_vs_nonit",
                   metric="auc")
    _subject_panel(fig.add_axes([0.55, 0.38, 0.40, 0.30]), result_dir, "it_vs_nonit",
                   metric="accuracy")
    _time_panel(fig.add_axes([0.05, 0.05, 0.90, 0.25]), result_dir, "it_vs_nonit", 0.5)
    return fig


def _page_comparison(result_dir):
    import matplotlib.pyplot as plt
    import pandas as pd
    fig = plt.figure(figsize=A4)
    _header(fig, "Model comparisons (SDTF vs SPLV vs SDTF+SPLV)", [
        "Paired Wilcoxon signed-rank tests across the 14 held-out subjects on the per-subject "
        "score; BH correction within each problem / metric; r_rb = rank-biserial effect size "
        "(positive = model a better).",
    ])
    mc = pd.read_csv(os.path.join(result_dir, "classification", "model_comparison.csv"))
    rows = [[r.problem, r.metric, r.a, r.b, f"{r.mean_a:.3f}", f"{r.mean_b:.3f}",
             f"{r.median_diff:+.4f}", f"{r.W:g}", f"{r.p:.3g}", f"{r.p_bh:.3g}",
             "yes" if r.reject else "", f"{r.r_rb:+.2f}"] for r in mc.itertuples()]
    _table(fig.add_axes([0.02, 0.10, 0.96, 0.78]), rows,
           ["problem", "metric", "model a", "model b", "mean a", "mean b", "median diff", "W",
            "p", "p (BH)", "reject", "r_rb"], scale=1.25)
    fig.text(0.02, 0.05, "No comparison survives correction: adding SPLV to SDTF (or vice "
             "versa) does not change the cross-subject scores.", fontsize=9)
    return fig


def _page_coefficients(result_dir, problem="fw_vs_bw", model="SDTF+SPLV", vmax=0.25):
    import matplotlib.pyplot as plt
    from .explore import plot_roi_network, feature_matrix, add_colorbar
    coef = _read(result_dir, problem, model, "coefficients").set_index("feature")
    col = [c for c in coef.columns if c.endswith("_mean")][0]
    fig = plt.figure(figsize=A4)
    _header(fig, f"Classifier weights on the head: {problem}, {model}", [
        f"Mean logistic-regression coefficient over the 14 LOSO folds ({col}; features are "
        "z-scored, so weights are comparable). SDTF pairs = arrows (from -> to), SPLV pairs = "
        "lines, ROI disc fill = within-ROI value. With the problem at chance across subjects, "
        "these weights describe what the model used, not a reliable effect.",
    ])
    axs = np.array([[fig.add_axes([0.02 + j * 0.225, 0.47 - i * 0.44, 0.21, 0.40])
                     for j in range(4)] for i in range(2)])
    for j, band in enumerate(BANDS):
        for i, measure in enumerate(["sdtf", "splv"]):
            plot_roi_network(feature_matrix(coef[col], measure, band), ax=axs[i, j], vmax=vmax,
                             colorbar=False, title=f"{measure.upper()} {band}")
    add_colorbar(fig, axs, vmax, label=f"coefficient ({col})", shrink=0.5)
    return fig


def _page_band_stats(result_dir):
    import matplotlib.pyplot as plt
    import pandas as pd
    from .stats import PRESPECIFIED
    b = os.path.join(result_dir, "band_stats")
    w = pd.read_csv(os.path.join(b, "wilcoxon.csv"))
    vals = pd.read_csv(os.path.join(b, "feature_values.csv"), dtype={"subject": str})
    fig = plt.figure(figsize=A4)
    _header(fig, "Step 4: pre-specified band features, forward vs backward", [
        "Five literature-based features (mean over all windows per subject and condition). "
        "Wilcoxon signed-rank fw vs bw across the 14 subjects: pooled (mean of the three "
        "languages) and per language; BH correction over the 5 features within each scope.",
    ])
    rows = [[r.scope, r.feature, f"{r.mean_fw:.4f}", f"{r.mean_bw:.4f}",
             f"{r.median_diff:+.4f}", f"{r.W:g}", f"{r.p:.3g}", f"{r.p_bh:.3g}",
             "yes" if r.reject else "", f"{r.r_rb:+.2f}"] for r in w.itertuples()]
    tb = _table(fig.add_axes([0.02, 0.36, 0.60, 0.53]), rows,
                ["scope", "feature", "mean fw", "mean bw", "median diff", "W", "p", "p (BH)",
                 "reject", "r_rb"], fontsize=6.5, scale=1.05,
                widths=[.06, .19, .08, .08, .1, .05, .08, .08, .07, .07])
    for (i, j), cell in tb.get_celld().items():
        if i > 0 and float(rows[i - 1][6]) < 0.05:
            cell.set_facecolor("#f2f8e6")
    ax = fig.add_axes([0.66, 0.40, 0.32, 0.48]); ax.axis("off")
    ax.text(0, 1, "Features and references\n\n" + "\n\n".join(
        textwrap.fill(f"{k}: {v.split('(', 1)[-1].rstrip(')')}", 55)
        for k, v in PRESPECIFIED.items()) + "\n\n" + textwrap.fill(
        "No test survives BH. Uncorrected p < .05 (shaded): Spanish SDTF LF->LT theta "
        "(fw > bw) and Japanese SPLV LF-LT theta (fw < bw).", 55), fontsize=7.5, va="top")
    feats = list(PRESPECIFIED)
    for k, f in enumerate(feats):
        ax = fig.add_axes([0.04 + k * 0.193, 0.06, 0.16, 0.24])
        v = vals[vals.feature == f]
        for i, l in enumerate(("it", "sp", "ja")):
            fw = v[(v.language == l) & (v.direction == "fw")].set_index("subject").value
            bw = v[(v.language == l) & (v.direction == "bw")].set_index("subject").value
            d = (fw - bw.reindex(fw.index)).to_numpy()
            ax.scatter(np.full(len(d), i) + np.random.default_rng(k).uniform(-.12, .12, len(d)),
                       d, s=10, color=LANG_COLORS[l])
            ax.hlines(np.median(d), i - .3, i + .3, color="k", lw=2)
        ax.axhline(0, color="0.4", lw=0.8)
        ax.set_xticks(range(3), ["it", "sp", "ja"], fontsize=7)
        ax.set_title(f, fontsize=7.5)
        ax.tick_params(axis="y", labelsize=6)
        if k == 0:
            ax.set_ylabel("fw - bw per subject\n(bar = median)", fontsize=7)
    return fig


def build_results_report(result_dir, path=None):
    """Write ``<result_dir>/results_report.pdf`` from the saved results; returns its path."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    path = path or os.path.join(result_dir, "results_report.pdf")
    pages = [_page_summary, _page_features, _page_6class, _page_fwbw, _page_per_language,
             _page_itnonit, _page_comparison, _page_coefficients, _page_band_stats]
    plt.rcParams.update({"axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5})
    tmp = path + ".tmp"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with PdfPages(tmp) as pdf:
            for k, page in enumerate(pages, 1):
                fig = page(result_dir)
                fig.text(0.98, 0.01, f"{k}/{len(pages)}", ha="right", fontsize=7, color="0.5")
                pdf.savefig(fig)
                plt.close(fig)
    try:
        os.replace(tmp, path)
    except PermissionError:        # open in a viewer
        alt = path.replace(".pdf", f"_{time.strftime('%H%M%S')}.pdf")
        os.replace(tmp, alt)
        path = alt
    return path


# --------------------------------------------------------------------------------------
# Dedicated reports (PDF + one PNG per page + CSV tables, for slides / write-up)
# --------------------------------------------------------------------------------------

class _ReportWriter:
    """Collects pages; each page is also saved as ``figures/<NN>_<name>.png`` (200 dpi) and
    tables as ``tables/<name>.csv``."""

    def __init__(self, out_dir, pdf_name):
        os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
        self.out_dir, self.pdf_name, self.figs = out_dir, pdf_name, []

    def table(self, df, name):
        df.to_csv(os.path.join(self.out_dir, "tables", f"{name}.csv"), index=False,
                  float_format="%.5g")

    FACE = "#F5F8FB"

    @classmethod
    def style(cls, fig):
        """Slide style: light background on the figure and every axes; grid on line /
        scatter plots only (not on bar charts, heatmaps, tables, head plots, colorbars)."""
        from matplotlib.container import BarContainer
        fig.set_facecolor(cls.FACE)
        for ax in fig.axes:
            ax.set_facecolor(cls.FACE)
            plot_like = (ax.axison and ax.get_label() != "<colorbar>" and not ax.images
                         and not any(isinstance(c, BarContainer) for c in ax.containers)
                         and not ax.patches)
            if plot_like and (ax.lines or ax.collections):
                ax.grid(True, alpha=0.4)
                ax.set_axisbelow(True)

    def add(self, fig, name):
        """Style the page, save it (``figures/NN_name.png``) and each of its plots on its
        own (``figures/panels/NN_name_<k>_<title>.png``, tight crop incl. labels)."""
        import re
        k = len(self.figs) + 1
        self.style(fig)
        fig.savefig(os.path.join(self.out_dir, "figures", f"{k:02d}_{name}.png"), dpi=200,
                    facecolor=fig.get_facecolor())
        pdir = os.path.join(self.out_dir, "figures", "panels")
        os.makedirs(pdir, exist_ok=True)
        renderer = fig.canvas.get_renderer()
        n = 0
        for ax in fig.axes:
            if not ax.axison or ax.get_label() == "<colorbar>":
                continue
            n += 1
            # include this axes' colorbar (if any) in the crop
            extra = [c for c in fig.axes if c.get_label() == "<colorbar>"
                     and getattr(c, "_colorbar", None) is not None
                     and getattr(c._colorbar, "mappable", None) is not None
                     and getattr(c._colorbar.mappable, "axes", None) is ax]
            bb = ax.get_tightbbox(renderer)
            for c in extra:
                bb = type(bb).union([bb, c.get_tightbbox(renderer)])
            bb = bb.transformed(fig.dpi_scale_trans.inverted()).expanded(1.04, 1.06)
            title = re.sub(r"[^A-Za-z0-9]+", "_", ax.get_title().split("\n")[0]).strip("_")
            fig.savefig(os.path.join(pdir, f"{k:02d}_{name}_{n}{'_' + title[:40] if title else ''}.png"),
                        dpi=200, bbox_inches=bb, facecolor=fig.get_facecolor())
        self.figs.append(fig)

    def close(self):
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        path = os.path.join(self.out_dir, self.pdf_name)
        tmp = path + ".tmp"
        with PdfPages(tmp) as pdf:
            for k, fig in enumerate(self.figs, 1):
                fig.text(0.98, 0.01, f"{k}/{len(self.figs)}", ha="right", fontsize=7,
                         color="0.5")
                pdf.savefig(fig)
                plt.close(fig)
        try:
            os.replace(tmp, path)
        except PermissionError:
            path = path.replace(".pdf", f"_{time.strftime('%H%M%S')}.pdf")
            os.replace(tmp, path)
        return path


def _pval_stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def build_step4_report(result_dir, out_dir=None, smooth=9):
    """Dedicated report of step 4 (band-level fw vs bw statistics on the 5 pre-specified
    features) -> ``<result_dir>/band_stats/report/``: ``step4_report.pdf``, ``figures/*.png``,
    ``tables/*.csv`` (wilcoxon, descriptives per condition, per-subject values, time
    courses)."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from .stats import PRESPECIFIED
    from .features import load_features
    from .explore import COND_COLORS
    out_dir = out_dir or os.path.join(result_dir, "band_stats", "report")
    R = _ReportWriter(out_dir, "step4_report.pdf")
    b = os.path.join(result_dir, "band_stats")
    w = pd.read_csv(os.path.join(b, "wilcoxon.csv"))
    vals = pd.read_csv(os.path.join(b, "feature_values.csv"), dtype={"subject": str})
    feats = list(PRESPECIFIED)
    refs = {k: v.split("(", 1)[-1].rstrip(")") for k, v in PRESPECIFIED.items()}
    short = {k: v.split(" (", 1)[0] for k, v in PRESPECIFIED.items()}
    scopes = ["pooled", "it", "sp", "ja"]
    scol = {"pooled": "0.45", **LANG_COLORS}
    plt.rcParams.update({"axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5})

    # ---- tables
    R.table(w, "wilcoxon")
    desc = (vals.groupby(["feature", "label", "language", "direction"])["value"]
            .agg(["mean", "std", "sem", "median", "count"]).reset_index())
    desc["label"] = pd.Categorical(desc["label"], CONDITIONS)
    desc = desc.sort_values(["feature", "label"])
    R.table(desc, "descriptives_per_condition")
    wide = vals.pivot_table(index=["feature", "subject"], columns="label",
                            values="value").reset_index()
    langs = ("it", "sp", "ja")
    for l in langs:
        wide[f"{l}_fw_minus_bw"] = wide[f"{l}fw"] - wide[f"{l}bw"]
    wide["pooled_fw"] = wide[[f"{l}fw" for l in langs]].mean(1)
    wide["pooled_bw"] = wide[[f"{l}bw" for l in langs]].mean(1)
    wide["pooled_fw_minus_bw"] = wide["pooled_fw"] - wide["pooled_bw"]
    R.table(wide, "per_subject_values")

    # ---- page 1: overview + effect sizes
    fig = plt.figure(figsize=A4)
    _header(fig, "Step 4 - band-level statistics: forward vs backward (parallel track)", [
        "Five pre-specified, literature-based connectivity features (defined before looking at "
        "the data). For each subject and condition: mean of the feature over all windows "
        "(10 ms steps, -1.25..3.25 s). Test: Wilcoxon signed-rank, forward vs backward, "
        "across the 14 subjects; pooled (mean of it/sp/ja per direction) and per language. "
        "BH-FDR over the 5 features within each scope. Effect size: rank-biserial r "
        "(+ = forward larger).",
        "Result: no test survives BH correction. Uncorrected p < .05: Spanish SDTF LF->LT "
        "theta (fw > bw, r = +0.64) and Japanese SPLV LF-LT theta (fw < bw, r = -0.66).",
    ])
    rows = [[r.scope, short[r.feature], f"{r.mean_fw:.4f}", f"{r.mean_bw:.4f}",
             f"{r.median_diff:+.4f}", f"{r.W:g}", f"{r.p:.3f}{_pval_stars(r.p)}",
             f"{r.p_bh:.3f}", "yes" if r.reject else "no", f"{r.r_rb:+.2f}"]
            for r in w.itertuples()]
    tb = _table(fig.add_axes([0.02, 0.05, 0.58, 0.78]), rows,
                ["scope", "feature", "mean fw", "mean bw", "median diff", "W", "p", "p (BH)",
                 "BH sig.", "r_rb"], fontsize=6.8, scale=1.25,
                widths=[.07, .22, .08, .08, .1, .05, .09, .08, .07, .07])
    for (i, j), cell in tb.get_celld().items():
        if i > 0 and w.p.iloc[i - 1] < 0.05:
            cell.set_facecolor("#f2f8e6")
    ax = fig.add_axes([0.74, 0.08, 0.24, 0.74])
    ypos, ylab = [], []
    for k, f in enumerate(feats):
        for s_i, s in enumerate(scopes):
            r = w[(w.scope == s) & (w.feature == f)].iloc[0]
            y = k * 5.5 + s_i
            ax.barh(y, r.r_rb, color=scol[s], height=0.8)
            if r.p < 0.05:
                ax.text(r.r_rb + 0.04 * np.sign(r.r_rb), y, "*", va="center",
                        ha="left" if r.r_rb > 0 else "right", fontsize=11)
            ypos.append(y)
            ylab.append(s)
        ax.text(-1.25, k * 5.5 + 1.5, textwrap.fill(short[f], 14), fontsize=6.5, ha="right",
                va="center", fontweight="bold")
    ax.set_yticks(ypos, ylab, fontsize=6.5)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlim=(-1, 1), xlabel="rank-biserial r (+ = fw > bw)",
           title="Effect size per feature and scope\n(* uncorrected p < .05; none survive BH)")
    R.add(fig, "overview")

    # ---- page 2: effect-size chart alone, full size
    fig = plt.figure(figsize=A4)
    ax = fig.add_axes([0.32, 0.08, 0.64, 0.84])
    ypos, ylab = [], []
    for k, f in enumerate(feats):
        for s_i, s in enumerate(scopes):
            r = w[(w.scope == s) & (w.feature == f)].iloc[0]
            y = k * 5.5 + s_i
            ax.barh(y, r.r_rb, color=scol[s], height=0.8)
            if r.p < 0.05:
                ax.text(r.r_rb + 0.03 * np.sign(r.r_rb), y, f"* p={r.p:.3f}", va="center",
                        ha="left" if r.r_rb > 0 else "right", fontsize=8)
            ypos.append(y)
            ylab.append(s)
        ax.text(-1.17, k * 5.5 + 1.5, short[f] + "\n" + textwrap.fill(f"({refs[f]})", 30),
                fontsize=8.5, ha="right", va="center", fontweight="bold")
    ax.set_yticks(ypos, ylab, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("rank-biserial r  (+ = forward > backward)", fontsize=9)
    ax.set_title("Step 4: forward vs backward effect size per feature and scope\n"
                 "(Wilcoxon, 14 subjects; * uncorrected p < .05, none survive BH)", fontsize=10)
    R.add(fig, "effect_sizes")

    # ---- page 3: condition means
    fig = plt.figure(figsize=A4)
    _header(fig, "Feature values per condition (mean +/- SEM over the 14 subjects)", [
        "Bars: mean over subjects of the per-subject condition mean (+/- SEM); dots: subjects. "
        "Same values as tables/descriptives_per_condition.csv.",
    ])
    for k, f in enumerate(feats):
        ax = fig.add_axes([0.06 + (k % 3) * 0.32, 0.50 - (k // 3) * 0.45, 0.26, 0.34])
        d = desc[desc.feature == f].set_index("label").loc[CONDITIONS]
        x = np.arange(6)
        ax.bar(x, d["mean"], yerr=d["sem"], color=[COND_COLORS[c] for c in CONDITIONS],
               capsize=3, edgecolor="k", lw=0.5)
        v = vals[vals.feature == f]
        for i, c in enumerate(CONDITIONS):
            y = v[v.label == c].value
            ax.scatter(np.full(len(y), i) + np.random.default_rng(i).uniform(-.15, .15, len(y)),
                       y, s=5, color="k", alpha=0.5, zorder=3)
        lo, hi = v.value.min(), v.value.max()
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.set_xticks(x, CONDITIONS, fontsize=7.5)
        ax.set_title(f"{short[f]}\n({refs[f]})", fontsize=8)
        ax.set_ylabel(f.split("_")[0].upper())
    R.add(fig, "condition_means")

    # ---- page 4: the same five plots side by side in one row, no text header
    fig = plt.figure(figsize=(22, 5.2))
    for k, f in enumerate(feats):
        ax = fig.add_axes([0.035 + k * 0.195, 0.12, 0.16, 0.70])
        d = desc[desc.feature == f].set_index("label").loc[CONDITIONS]
        x = np.arange(6)
        ax.bar(x, d["mean"], yerr=d["sem"], color=[COND_COLORS[c] for c in CONDITIONS],
               capsize=3, edgecolor="k", lw=0.5)
        v = vals[vals.feature == f]
        for i, c in enumerate(CONDITIONS):
            y = v[v.label == c].value
            ax.scatter(np.full(len(y), i) + np.random.default_rng(i).uniform(-.15, .15, len(y)),
                       y, s=5, color="k", alpha=0.5, zorder=3)
        lo, hi = v.value.min(), v.value.max()
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.set_xticks(x, CONDITIONS, fontsize=8)
        ax.set_title(f"{short[f]}\n({refs[f]})", fontsize=9)
        ax.set_ylabel(f.split("_")[0].upper())
    fig.text(0.5, 0.015, "Mean +/- SEM over the 14 subjects (dots = subjects)", fontsize=10,
             ha="center")
    R.add(fig, "condition_means_plots")

    # ---- per-feature pages: paired plots + time course
    df = load_features(result_dir, columns=feats)
    tcs = []
    for f in feats:
        g = df.groupby(["label", "subject", "time"])[f].mean().reset_index()
        tc = g.groupby(["label", "time"])[f].agg(["mean", "sem"]).reset_index()
        tc["feature"] = f
        tcs.append(tc)
    tc_all = pd.concat(tcs, ignore_index=True)[["feature", "label", "time", "mean", "sem"]]
    R.table(tc_all, "timecourse_mean_sem")
    for f in feats:
        fig = plt.figure(figsize=A4)
        _header(fig, f"{short[f]}  ({f})", [
            f"Reference: {refs[f]}. Top: per-subject condition means, forward vs backward "
            "(lines = subjects; black = median), with the Wilcoxon result. Bottom: time course "
            f"of the feature, mean +/- SEM over subjects ({smooth}-window running mean; dotted "
            "line = stimulus onset).",
        ])
        wf = wide[wide.feature == f]
        for s_i, s in enumerate(scopes):
            ax = fig.add_axes([0.06 + s_i * 0.24, 0.50, 0.18, 0.33])
            fw, bw = (wf["pooled_fw"], wf["pooled_bw"]) if s == "pooled" else \
                (wf[f"{s}fw"], wf[f"{s}bw"])
            for a, c in zip(fw, bw):
                ax.plot([0, 1], [a, c], color=scol[s], alpha=0.5, lw=1, marker="o", ms=3)
            ax.plot([0, 1], [np.median(fw), np.median(bw)], color="k", lw=2.5, marker="o")
            r = w[(w.scope == s) & (w.feature == f)].iloc[0]
            ax.set_xticks([0, 1], ["fw", "bw"])
            ax.set_xlim(-0.3, 1.3)
            ax.set_title(f"{s}: W={r.W:g}, p={r.p:.3f}{_pval_stars(r.p)}\n"
                         f"p(BH)={r.p_bh:.3f}, r={r.r_rb:+.2f}", fontsize=8)
            if s_i == 0:
                ax.set_ylabel(f.split("_")[0].upper())
        for l_i, l in enumerate(langs):
            ax = fig.add_axes([0.06 + l_i * 0.32, 0.07, 0.27, 0.32])
            for dname, ls in (("fw", "-"), ("bw", "--")):
                t = tc_all[(tc_all.feature == f) & (tc_all.label == f"{l}{dname}")]
                m, e = _smooth(t["mean"], smooth), _smooth(t["sem"], smooth)
                ax.plot(t.time, m, ls=ls, color=LANG_COLORS[l], label=f"{l}{dname}")
                ax.fill_between(t.time, m - e, m + e, color=LANG_COLORS[l], alpha=0.15, lw=0)
            ax.axvline(0, color="k", lw=0.8, ls=":")
            ax.set(xlabel="window centre (s)", title=f"{l}: time course")
            ax.legend(fontsize=7)
        R.add(fig, "feature_" + f.replace("->", "_to_").replace("-", "_"))
    return R.close()


def build_scheme30_report(schemes_dir, out_dir=None, smooth=9):
    """Dedicated report of scheme 30 (it vs sp, forward, within-subject decoding) with the
    schemes needed to interpret it: 31 (train pre-stimulus / test post-stimulus, same
    subject), 1 (same contrast across subjects, LOSO) and 25 (pre-stimulus, LOSO).
    -> ``<schemes_dir>/30_it_vs_sp_within/report/``: ``scheme30_report.pdf``, figures, tables."""
    import matplotlib.pyplot as plt
    import pandas as pd
    from .schemes import get_scheme, scheme_dir
    s30 = scheme_dir(schemes_dir, get_scheme(30))
    out_dir = out_dir or os.path.join(s30, "report")
    R = _ReportWriter(out_dir, "scheme30_report.pdf")
    plt.rcParams.update({"axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5})
    order = [30, 31, 1, 25]
    S = {k: scheme_dir(schemes_dir, get_scheme(k)) for k in order}
    names = {30: "30 within-subject (time blocks)",
             31: "31 within-subject, train pre -> test post",
             1: "1 across subjects (LOSO)", 25: "25 across subjects, pre-stimulus (LOSO)"}

    def rd(k, f):
        return pd.read_csv(os.path.join(S[k], f), dtype={"subject": str, "fold": str})

    res = pd.concat([rd(k, "results.csv").assign(scheme=k) for k in order], ignore_index=True)
    res = res[["scheme", "model", "test", "bacc", "bacc_sd", "chance", "n_subjects", "p",
               "null_mean", "null_95", "good"]]
    R.table(res, "results_30_31_1_25")
    ps = []
    for k in order:
        f = rd(k, "folds.csv")
        ps.append(f.groupby(["model", "subject"])["bacc"].mean().rename(f"scheme{k}"))
    per_subj = pd.concat(ps, axis=1).reset_index()
    R.table(per_subj, "per_subject_bacc")
    f30 = rd(30, "folds.csv")
    f30["block"] = f30.fold.str.split("|").str[1]
    pred30 = rd(30, "predictions.csv")
    pred30["block"] = pred30.fold.str.split("|").str[1]
    span = pred30.groupby("block").time.agg(["min", "max"]).reset_index()
    blk = (f30.groupby(["model", "block"])["bacc"].agg(["mean", "sem", "count"]).reset_index()
           .merge(span, on="block").rename(columns={"min": "t_from", "max": "t_to"}))
    R.table(blk, "scheme30_per_block")
    R.table(f30[["model", "subject", "block", "bacc", "n", "C"]], "scheme30_per_subject_block")
    b0 = blk[blk.block == "b0"].set_index("model")["mean"]
    post = f30[f30.block != "b0"].groupby("model")["bacc"].mean()

    # ---- page 1: summary
    fig = plt.figure(figsize=A4)
    _header(fig, "Scheme 30 - Italian vs Spanish (forward), within-subject decoding", [
        "Scheme 30: for each subject separately, a classifier (logistic regression) is trained "
        "on four of five contiguous time blocks of its itfw and spfw windows and tested on the "
        "fifth (training windows within 0.5 s of the test block are dropped, as windows "
        "overlap). Balanced accuracy averaged over blocks, then subjects; p from 500 "
        "permutations (labels swapped per block).",
        "Controls: 31 = same subjects, trained only on PRE-stimulus windows (<= -0.25 s, no "
        "language playing) and tested on post-stimulus windows (>= 0.25 s); 1 = the same "
        "contrast across subjects (LOSO); 25 = across subjects on pre-stimulus windows.",
        f"Reading: 30 decodes it vs sp within a subject (SDTF+SPLV {res[(res.scheme == 30) & (res.model == 'SDTF+SPLV')].bacc.iloc[0]:.2f}), "
        f"but 31 reaches {res[(res.scheme == 31) & (res.model == 'SDTF+SPLV')].bacc.iloc[0]:.2f} from pre-stimulus training alone, and block b0 of 30 "
        f"(entirely before onset) is decoded at {b0['SDTF+SPLV']:.2f} vs {post['SDTF+SPLV']:.2f} for the post-onset blocks. itfw and spfw "
        "are separate recordings: the classifier mostly identifies the recording, not the "
        "language. Across subjects (1) the contrast is at chance.",
    ], width=180)
    rows = [[names[r.scheme], r.model, f"{r.bacc:.3f}", f"{r.bacc_sd:.3f}",
             f"{r.null_95:.3f}", f"{r.p:.3g}", "GOOD" if r.good else ""]
            for r in res.itertuples()]
    _table(fig.add_axes([0.02, 0.10, 0.55, 0.56]), rows,
           ["scheme", "model", "bal. acc", "sd (subj)", "null 95%", "p", "mark"],
           highlight_col=6, fontsize=7, scale=1.3, widths=[.36, .12, .09, .1, .1, .09, .08])
    ax = fig.add_axes([0.64, 0.12, 0.34, 0.50])
    width = 0.26
    for i, m in enumerate(MODELS):
        r = res[res.model == m].set_index("scheme").loc[order]
        x = np.arange(4) + (i - 1) * width
        ax.bar(x, r.bacc, width, color=MODEL_COLORS[m], label=m,
               yerr=r.bacc_sd / np.sqrt(r.n_subjects), capsize=2)
        ax.scatter(x, r.null_95, marker="_", color="k", s=60, zorder=3)
    ax.axhline(0.5, color="0.4", lw=1, ls="--")
    ax.set_xticks(range(4), ["30\nwithin", "31\npre->post", "1\nLOSO", "25\nLOSO pre"])
    ax.set(ylim=(0.35, 0.9), ylabel="balanced accuracy (mean +/- SEM over subjects)",
           title="Within vs across subjects (black tick = null 95%)")
    ax.legend(fontsize=7)
    R.add(fig, "summary")

    # ---- page 2: the comparison chart alone, full size
    fig = plt.figure(figsize=A4)
    _header(fig, "Scheme 30 - within vs across subjects", [
        "Balanced accuracy (mean +/- SEM over the 14 subjects) per scheme and model; black "
        "tick = 95th percentile of the permutation null; dashed line = chance.",
    ])
    ax = fig.add_axes([0.08, 0.10, 0.88, 0.72])
    for i, m in enumerate(MODELS):
        r = res[res.model == m].set_index("scheme").loc[order]
        x = np.arange(4) + (i - 1) * width
        ax.bar(x, r.bacc, width, color=MODEL_COLORS[m], label=m,
               yerr=r.bacc_sd / np.sqrt(r.n_subjects), capsize=3)
        ax.scatter(x, r.null_95, marker="_", color="k", s=150, linewidths=2, zorder=3)
    ax.axhline(0.5, color="0.4", lw=1, ls="--")
    ax.set_xticks(range(4), ["30: within-subject\n(time blocks)",
                             "31: within-subject\ntrain pre -> test post",
                             "1: across subjects\n(LOSO)",
                             "25: across subjects\npre-stimulus (LOSO)"], fontsize=9)
    ax.set(ylim=(0.35, 0.85), ylabel="balanced accuracy (mean +/- SEM over subjects)",
           title="Italian vs Spanish (forward): within vs across subjects "
                 "(black tick = null 95%)")
    ax.legend(fontsize=9)
    R.add(fig, "within_vs_across")

    # ---- page 3: per subject
    fig = plt.figure(figsize=A4)
    _header(fig, "Per-subject balanced accuracy", [
        "Left: every scheme, per subject and model (bar = mean). Right: each subject's "
        "within-subject score (30) against its pre->post control (31), SDTF+SPLV: points near "
        "the diagonal mean the within-subject score is matched by recording identity alone.",
    ])
    ax = fig.add_axes([0.06, 0.08, 0.50, 0.75])
    rng = np.random.default_rng(0)
    for i, k in enumerate(order):
        for j, m in enumerate(MODELS):
            v = per_subj[per_subj.model == m][f"scheme{k}"].dropna()
            x = i + (j - 1) * 0.25
            ax.scatter(x + rng.uniform(-.05, .05, len(v)), v, s=12, color=MODEL_COLORS[m],
                       alpha=0.7, label=m if i == 0 else None)
            ax.hlines(v.mean(), x - .1, x + .1, color="k", lw=2)
    ax.axhline(0.5, color="0.4", ls="--", lw=1)
    ax.set_xticks(range(4), [textwrap.fill(names[k], 18) for k in order], fontsize=7)
    ax.set_ylabel("balanced accuracy")
    ax.legend(fontsize=7)
    ax = fig.add_axes([0.64, 0.12, 0.32, 0.65])
    p = per_subj[per_subj.model == "SDTF+SPLV"]
    ax.scatter(p.scheme31, p.scheme30, color="C2")
    for r in p.itertuples():
        ax.annotate(r.subject, (r.scheme31, r.scheme30), fontsize=6, xytext=(3, 2),
                    textcoords="offset points")
    lim = (0.3, 1.0)
    ax.plot(lim, lim, color="0.5", lw=0.8)
    ax.axhline(0.5, color="0.8", lw=0.8)
    ax.axvline(0.5, color="0.8", lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel="31: train pre -> test post",
           ylabel="30: within-subject blocks", title="SDTF+SPLV, one dot per subject")
    R.add(fig, "per_subject")

    # ---- page 3: per block + time
    fig = plt.figure(figsize=A4)
    _header(fig, "Scheme 30 by time block, and accuracy over time", [
        "Left: accuracy of each held-out block (mean +/- SEM over subjects). Block b0 lies "
        "entirely BEFORE stimulus onset: its accuracy cannot come from the language heard. "
        "Right: accuracy of held-out windows over time (pooled over subjects; "
        f"{smooth}-window running mean), scheme 30 and its control 31.",
    ])
    ax = fig.add_axes([0.06, 0.10, 0.38, 0.70])
    for i, m in enumerate(MODELS):
        d = blk[blk.model == m].sort_values("block")
        x = np.arange(len(d)) + (i - 1) * 0.25
        ax.bar(x, d["mean"], 0.25, yerr=d["sem"], color=MODEL_COLORS[m], label=m, capsize=2)
    d = blk[blk.model == MODELS[0]].sort_values("block")
    ax.set_xticks(range(len(d)), [f"{bl}\n{a:+.2f}..{c:+.2f} s" for bl, a, c in
                                  zip(d.block, d.t_from, d.t_to)], fontsize=7)
    ax.axhline(0.5, color="0.4", ls="--", lw=1)
    ax.axvspan(-0.5, 0.5, color="0.9", zorder=0)
    ax.text(0, 0.97, "pre-stimulus", ha="center", fontsize=7,
            transform=ax.get_xaxis_transform())
    ax.set(ylim=(0.3, 1.0), ylabel="balanced accuracy", title="Scheme 30 per held-out block")
    ax.legend(fontsize=7, loc="lower right")
    ax = fig.add_axes([0.52, 0.10, 0.45, 0.70])
    rows = []
    for k, ls in ((30, "-"), (31, "--")):
        pr = rd(k, "predictions.csv")
        pr = pr[pr.test != "_score"]
        for m in MODELS:
            q = pr[pr.model == m]
            q = q.assign(ok=(q.y_true == q.y_pred).astype(float))
            a = q.groupby(["time", "y_true"])["ok"].mean().groupby("time").mean()
            ax.plot(a.index, _smooth(a.values, smooth), ls=ls, color=MODEL_COLORS[m],
                    label=f"{k} {m}")
            rows.append(pd.DataFrame(dict(scheme=k, model=m, time=a.index, bacc=a.values)))
    R.table(pd.concat(rows, ignore_index=True), "accuracy_over_time_30_31")
    ax.axhline(0.5, color="0.4", ls="--", lw=1)
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.set(xlabel="window centre (s)", ylabel="balanced accuracy",
           title="Accuracy over time (solid = 30, dashed = 31, tested post-stimulus only)")
    ax.legend(fontsize=6.5, ncol=2)
    R.add(fig, "blocks_and_time")

    # ---- page 4: accuracy over time, scheme 30 only
    fig = plt.figure(figsize=A4)
    _header(fig, "Scheme 30 - accuracy over time", [
        "Balanced accuracy of the held-out windows of scheme 30 at each window centre (pooled "
        f"over subjects; {smooth}-window running mean), per model. Dotted line = stimulus "
        "onset; windows before it are already decoded well above chance (recording identity).",
    ])
    ax = fig.add_axes([0.08, 0.10, 0.88, 0.72])
    at = pd.concat(rows, ignore_index=True)
    for m in MODELS:
        a = at[(at.scheme == 30) & (at.model == m)].sort_values("time")
        ax.plot(a.time, _smooth(a.bacc.to_numpy(), smooth), color=MODEL_COLORS[m], label=m)
    ax.axhline(0.5, color="0.4", ls="--", lw=1)
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.set(xlabel="window centre (s)", ylabel="balanced accuracy",
           title="Scheme 30: accuracy of held-out windows over time")
    ax.legend(fontsize=8)
    R.add(fig, "accuracy_over_time_30")

    # ---- page 4: permutation nulls
    fig = plt.figure(figsize=A4)
    _header(fig, "Permutation nulls", [
        "Null distribution of the mean balanced accuracy (500 permutations) with the observed "
        "value, per model, for schemes 30 and 31.",
    ])
    for i, k in enumerate((30, 31)):
        for j, m in enumerate(MODELS):
            ax = fig.add_axes([0.06 + j * 0.32, 0.50 - i * 0.43, 0.26, 0.32])
            null = pd.read_csv(os.path.join(S[k], f"permutations_{_slug(m)}.csv"))["fw"]
            r = res[(res.scheme == k) & (res.model == m)].iloc[0]
            ax.hist(null, bins=40, color="0.7")
            ax.axvline(r.bacc, color=MODEL_COLORS[m], lw=2, label=f"observed {r.bacc:.3f}")
            ax.axvline(r.null_95, color="k", ls="--", lw=1, label=f"null 95% {r.null_95:.3f}")
            ax.set(title=f"scheme {k}, {m} (p = {r.p:.3g})", xlabel="balanced accuracy")
            ax.legend(fontsize=7)
    R.add(fig, "nulls")
    return R.close()
