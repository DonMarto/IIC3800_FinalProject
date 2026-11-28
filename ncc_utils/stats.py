"""Paired non-parametric statistics used by the analysis (Steps 3.7 and 4)."""

from __future__ import annotations

import numpy as np


def rank_biserial(a, b):
    """Matched-pairs rank-biserial correlation of ``a - b`` (zero differences dropped).

    ``r = (R+ - R-) / (R+ + R-)`` in [-1, 1]; positive when ``a`` tends to exceed ``b``.
    """
    from scipy.stats import rankdata
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    r = rankdata(np.abs(d))
    rp, rn = r[d > 0].sum(), r[d < 0].sum()
    return float((rp - rn) / (rp + rn))


def wilcoxon_paired(a, b):
    """Two-sided Wilcoxon signed-rank test of ``a`` vs ``b``.

    Returns dict(n, mean_a, mean_b, median_diff, W, p, r_rb) where ``W = min(R+, R-)``
    (scipy's statistic) and ``r_rb`` the rank-biserial correlation (effect size).
    """
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.all(d == 0):
        W, p = np.nan, 1.0
    else:
        W, p = wilcoxon(a, b)
    return dict(n=len(a), mean_a=a.mean(), mean_b=b.mean(), median_diff=float(np.median(d)),
                W=float(W), p=float(p), r_rb=rank_biserial(a, b))


def bh_correct(p_values, alpha=0.05):
    """Benjamini-Hochberg FDR: (reject, p_corrected)."""
    from statsmodels.stats.multitest import multipletests
    p = np.asarray(p_values, float)
    reject, p_corr, _, _ = multipletests(p, alpha=alpha, method="fdr_bh")
    return reject, p_corr


def paired_table(pairs, alpha=0.05):
    """Wilcoxon + BH over a family of comparisons.

    ``pairs``: list of ``(name_a, name_b, values_a, values_b)`` (paired, same order).
    Returns a DataFrame with one row per comparison.
    """
    import pandas as pd
    rows = [dict(a=na, b=nb, **wilcoxon_paired(va, vb)) for na, nb, va, vb in pairs]
    df = pd.DataFrame(rows)
    df["reject"], df["p_bh"] = bh_correct(df["p"].fillna(1.0), alpha)
    cols = ["a", "b", "n", "mean_a", "mean_b", "median_diff", "W", "p", "p_bh", "reject", "r_rb"]
    return df[cols]


# --------------------------------------------------------------------------------------
# Step 4: pre-specified band-level features, forward vs backward
# --------------------------------------------------------------------------------------

#: The five literature-grounded features (column names of the feature table).
PRESPECIFIED = {
    "splv_theta_LF-LT": "SPLV LF<->LT theta (Meyer et al. 2015; Bastiaansen & Hagoort 2006)",
    "sdtf_theta_LF->LT": "SDTF LF->LT theta (Friederici & Singer 2015)",
    "sdtf_theta_LT->LF": "SDTF LT->LF theta (Giraud & Poeppel 2012)",
    "splv_alpha_LT-RT": "SPLV LT<->RT alpha (Weisz et al. 2011)",
    "sdtf_beta_LF->LT": "SDTF LF->LT beta (Bonhage et al. 2015)",
}


def condition_means(df, features=None):
    """Mean over windows per subject and condition: long table
    (subject, label, language, direction, feature, value)."""
    import pandas as pd
    features = list(PRESPECIFIED) if features is None else list(features)
    g = df.groupby(["subject", "label", "language", "direction"], sort=True)[features].mean()
    return g.reset_index().melt(id_vars=["subject", "label", "language", "direction"],
                                var_name="feature", value_name="value")


def fw_bw_tests(means, alpha=0.05):
    """Wilcoxon fw vs bw per feature: pooled (subject mean of the three languages) and per
    language. BH correction within each scope (family of features)."""
    import pandas as pd
    features = list(dict.fromkeys(means["feature"]))
    out = []
    scopes = ["pooled"] + sorted(means["language"].unique(), key=["it", "sp", "ja"].index)
    for scope in scopes:
        sub = means if scope == "pooled" else means[means["language"] == scope]
        w = sub.groupby(["feature", "subject", "direction"])["value"].mean().unstack("direction")
        pairs = []
        for f in features:
            wf = w.loc[f].dropna()
            pairs.append((f"{f}|fw", f"{f}|bw", wf["fw"].to_numpy(), wf["bw"].to_numpy()))
        tab = paired_table(pairs, alpha)
        tab.insert(0, "feature", features)
        tab.insert(0, "scope", scope)
        tab = tab.drop(columns=["a", "b"]).rename(columns={"mean_a": "mean_fw",
                                                           "mean_b": "mean_bw"})
        out.append(tab)
    res = pd.concat(out, ignore_index=True)
    res["description"] = res["feature"].map(PRESPECIFIED).fillna("")
    return res


def run_band_stats(df, result_dir, features=None):
    """Step 4 end to end; writes ``<result_dir>/band_stats/feature_values.csv`` (long),
    ``feature_values_wide.csv`` (subject x condition per feature) and ``wilcoxon.csv``."""
    import os
    features = list(PRESPECIFIED) if features is None else list(features)
    bdir = os.path.join(result_dir, "band_stats")
    os.makedirs(bdir, exist_ok=True)
    means = condition_means(df, features)
    means.to_csv(os.path.join(bdir, "feature_values.csv"), index=False, float_format="%.6g")
    wide = means.pivot_table(index=["feature", "subject"], columns="label", values="value")
    wide.to_csv(os.path.join(bdir, "feature_values_wide.csv"), float_format="%.6g")
    tests = fw_bw_tests(means)
    tests.to_csv(os.path.join(bdir, "wilcoxon.csv"), index=False, float_format="%.4g")
    return means, tests
