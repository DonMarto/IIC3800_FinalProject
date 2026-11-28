"""Final batch: one evaluation regime for every model (point 10 of the request).

Every model, whatever its input, is judged the same way:

* Output = probability of the SECOND condition of the task (``p``; e.g. SPFW in
  "ITFW vs SPFW"), from a logistic output (LR, or a single-logit linear head + sigmoid).
  (User convention, checkpoint 1: an ITFW vs SPFW model should give ~0 on ITFW, ~1 on SPFW.)
* Model selection only on the validation set (C for LR, early-stopping epoch for NNs), with
  the same criterion: class-balanced validation cross-entropy. The test set is never used
  for any choice; the model is trained on the training set only (validation not merged).
* Test metrics on the task conditions of the test set: balanced accuracy (primary; the
  classes are nearly balanced), accuracy, macro F1, F1 of each class, ROC AUC, log-loss,
  Brier score; per subject: accuracy, balanced accuracy, mean p of each class.
* Chance: every task is binary and nearly balanced -> chance balanced accuracy = 0.5. As
  the test sets are finite, the table also gives the one-sided binomial 95 % threshold for
  the number of test epochs (accuracy needed to beat a coin at p < .05, assuming
  independent epochs -- optimistic, epochs of a subject are correlated) and a sign test over
  subjects (fraction of test subjects above 0.5; the honest unit for across-subject
  generalisation; with 3 test subjects its smallest p is .125).
* Six-category evaluation: the model trained on A vs B is also applied to the four other
  conditions of the same test subjects / test blocks. For each of the 6 conditions the
  table gives the MEAN OUTPUT ``p`` (primary, user's choice at checkpoint 1: ~0 on the first
  condition, ~1 on the second, 0.5 = undecided) and the fraction with p >= 0.5.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest

from .final_data import CONDS6, OUT, replace_retry

RUNS = f"{OUT}/runs"


def binomial_threshold(n, alpha=0.05):
    """Smallest accuracy k/n with P(X >= k) <= alpha under X ~ Bin(n, 0.5)."""
    if n <= 0:
        return np.nan
    k = int(binom.isf(alpha, n, 0.5)) + 1
    return k / n


def _bce(y, p, w=None):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    l = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.average(l, weights=w))


def balanced_weights(y):
    y = np.asarray(y)
    w = np.ones(len(y))
    for c in (0, 1):
        n = (y == c).sum()
        if n:
            w[y == c] = len(y) / (2.0 * n)
    return w


def metrics(preds):
    """Metrics on the task rows (``set == 'test'``) of a predictions table."""
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                                 f1_score, roc_auc_score)
    t = preds[preds.set == "test"]
    y, p = t.y.values.astype(int), t.p.values
    yhat = (p >= 0.5).astype(int)
    out = dict(
        n_test=int(len(t)), n_first=int((y == 0).sum()), n_second=int((y == 1).sum()),
        bacc=float(balanced_accuracy_score(y, yhat)), acc=float(accuracy_score(y, yhat)),
        f1_macro=float(f1_score(y, yhat, average="macro")),
        f1_first=float(f1_score(y, yhat, pos_label=0)),
        f1_second=float(f1_score(y, yhat, pos_label=1)),
        auc=float(roc_auc_score(y, p)) if len(set(y)) == 2 else np.nan,
        logloss=_bce(y, p, balanced_weights(y)), brier=float(brier_score_loss(y, p)),
        chance=0.5, binom95=binomial_threshold(len(t)))
    subj = []
    for s, g in t.groupby("subject"):
        yy, pp = g.y.values.astype(int), g.p.values
        hh = (pp >= 0.5).astype(int)
        subj.append(dict(subject=s, n=len(g), acc=float((hh == yy).mean()),
                         bacc=float(balanced_accuracy_score(yy, hh)) if len(set(yy)) == 2
                         else np.nan,
                         p_on_first=float(pp[yy == 0].mean()),
                         p_on_second=float(pp[yy == 1].mean())))
    sb = np.array([d["bacc"] for d in subj])
    n_above, n_below = int((sb > 0.5).sum()), int((sb < 0.5).sum())
    out.update(n_subjects=len(subj), subj_above=n_above, subj_below=n_below,
               subj_bacc_mean=float(np.nanmean(sb)), subj_bacc_sd=float(np.nanstd(sb)),
               sign_p=float(binomtest(n_above, n_above + n_below, 0.5,
                                      alternative="greater").pvalue)
               if n_above + n_below else np.nan)
    return out, subj


def six_category(preds):
    """Mean p (primary) and fraction p >= 0.5 per condition over the test + other rows."""
    t = preds[preds.set.isin(["test", "other"])]
    rows = {}
    for c in CONDS6:
        g = t[t.cond == c]
        rows[f"mean_{c}"] = float(g.p.mean()) if len(g) else np.nan
        rows[f"frac_{c}"] = float((g.p >= 0.5).mean()) if len(g) else np.nan
        rows[f"n_{c}"] = int(len(g))
    return rows


def run_dir(group, run):
    return f"{RUNS}/{group}/{run}"


def is_done(group, run):
    return os.path.exists(f"{run_dir(group, run)}/metrics.json")


def save_run(group, run, info, preds, history=None, extra=None):
    """Write ``preds.csv.gz``, ``metrics.json`` (info + metrics + six-category + per-subject)."""
    d = run_dir(group, run)
    os.makedirs(d, exist_ok=True)
    preds.to_csv(f"{d}/preds.csv.gz", index=False)
    m, subj = metrics(preds)
    res = dict(info, **m, **six_category(preds), per_subject=subj,
               history=history or [], **(extra or {}))
    tmp = f"{d}/metrics.tmp.json"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, default=float)
    replace_retry(tmp, f"{d}/metrics.json")
    return res


def preds_table(rows, p):
    """Prediction table from the sample rows (``final_data.sample_sets``) and p = P(second)."""
    t = rows[["gid", "subject", "cond", "epoch", "set", "y"]].copy()
    t["p"] = np.asarray(p, float)
    return t


def collect(path=None):
    """All finished runs -> one DataFrame (no per-subject / history columns)."""
    import glob
    rows = []
    for f in glob.glob(f"{RUNS}/*/*/metrics.json"):
        m = json.load(open(f))
        m.pop("history", None)
        m.pop("per_subject", None)
        m.pop("relation_attention", None)
        rows.append(m)
    df = pd.DataFrame(rows)
    if path:
        df.to_csv(path, index=False)
    return df
