"""Steps 2-3 of the analysis: LOSO logistic-regression classification of the window features.

- Leave-one-subject-out (LOSO) outer loop; inside each training pool a z-scoring
  ``StandardScaler`` + L2 ``LogisticRegression`` whose ``C`` is tuned by a 5-fold
  *subject-grouped* inner CV (``GroupKFold``), so overlapping windows of one subject never
  sit on both sides of an inner split.
- Permutation test: labels are shuffled within each training subject, the model is refit
  with the ``C`` chosen for that fold, and scored on the untouched test subject. The
  statistic is the mean per-fold (per-subject) accuracy, as for the observed score.

Results are written to ``<result_dir>/classification/<problem>/<model>/`` as CSV/JSON
(predictions, folds, coefficients, confusion matrix, permutation null) and summarised by
:func:`summarize`.
"""

from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np

from .features import CONDITIONS, META_COLUMNS
from .data_io import LANGUAGES

#: Feature groups of the three models.
MODELS = {"SDTF": ("sdtf",), "SPLV": ("splv",), "SDTF+SPLV": ("sdtf", "splv")}

#: Classification problems (instructions 3.2).
PROBLEMS = {
    # (a) six conditions
    "6class": dict(target="label", classes=CONDITIONS, forward_only=False,
                   class_weight=None, scoring="accuracy", positive=None, permute=True),
    # (b) forward vs backward pooled over languages; (c) = the same model per language
    "fw_vs_bw": dict(target="direction", classes=["fw", "bw"], forward_only=False,
                     class_weight=None, scoring="accuracy", positive="fw", permute=True),
    # (d) side result: Italian vs non-Italian, forward speech only, AUC
    "it_vs_nonit": dict(target="it_vs_nonit", classes=["it", "non-it"], forward_only=True,
                        class_weight="balanced", scoring="roc_auc", positive="it",
                        permute=False),
}

DEFAULT_CS = (0.001, 0.01, 0.1, 1, 10)


def model_slug(model):
    return model.lower().replace("+", "_")


def problem_dir(result_dir, problem, model):
    return os.path.join(result_dir, "classification", problem, model_slug(model))


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def problem_data(df, problem, model):
    """(X, y, groups, meta) for a problem / model from the feature table."""
    spec = PROBLEMS[problem]
    if spec["forward_only"]:
        df = df[df["direction"] == "fw"]
    feats = [c for c in df.columns if c not in META_COLUMNS
             and c.split("_", 1)[0] in MODELS[model]]
    if spec["target"] == "it_vs_nonit":
        y = np.where(df["language"] == "it", "it", "non-it")
    else:
        y = df[spec["target"]].to_numpy().astype(str)
    X = df[feats].to_numpy(np.float64)
    groups = df["subject"].to_numpy().astype(str)
    meta = df[META_COLUMNS].reset_index(drop=True)
    return X, y, groups, meta, feats


def _pipeline(C=1.0, class_weight=None, max_iter=1000):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("scale", StandardScaler()),
                     ("lr", LogisticRegression(C=C, class_weight=class_weight,
                                               max_iter=max_iter))])


# --------------------------------------------------------------------------------------
# LOSO with nested tuning
# --------------------------------------------------------------------------------------

def loso(X, y, groups, Cs=DEFAULT_CS, inner_splits=5, scoring="accuracy", class_weight=None,
         max_iter=1000, n_jobs=-1, verbose=True):
    """Leave-one-subject-out evaluation with a subject-grouped inner grid search over ``C``.

    Returns dict(pred, proba, classes, folds [list of dict], coef [n_folds, k, p],
    intercept [n_folds, k]).
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import GridSearchCV, GroupKFold
    subjects = np.unique(groups)
    classes = np.unique(y)
    pred = np.empty(len(y), dtype=y.dtype)
    proba = np.empty((len(y), len(classes)))
    folds, coefs, inters = [], [], []
    for k, s in enumerate(subjects):
        t0 = time.perf_counter()
        te = groups == s
        tr = ~te
        gs = GridSearchCV(_pipeline(class_weight=class_weight, max_iter=max_iter),
                          {"lr__C": list(Cs)}, cv=GroupKFold(inner_splits),
                          scoring=scoring, n_jobs=n_jobs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gs.fit(X[tr], y[tr], groups=groups[tr])
        model = gs.best_estimator_
        pred[te] = model.predict(X[te])
        proba[te] = model.predict_proba(X[te])
        lr = model.named_steps["lr"]
        coefs.append(lr.coef_.copy())
        inters.append(lr.intercept_.copy())
        folds.append(dict(subject=s, best_C=gs.best_params_["lr__C"],
                          inner_score=gs.best_score_, n_train=int(tr.sum()),
                          n_test=int(te.sum())))
        if verbose:
            print(f"  fold {k + 1:2d}/{len(subjects)} (s{s}): C={folds[-1]['best_C']:g}, "
                  f"acc={np.mean(pred[te] == y[te]):.3f} ({time.perf_counter() - t0:.1f} s)")
    return dict(pred=pred, proba=proba, classes=classes, folds=folds,
                coef=np.stack(coefs), intercept=np.stack(inters))


# --------------------------------------------------------------------------------------
# Permutation test
# --------------------------------------------------------------------------------------

def _perm_chunk(X, y, groups, best_C, perm_ids, seed, subsets, class_weight, max_iter):
    """Null scores of the permutations ``perm_ids`` (one worker task)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    keys = ["all"] + list(subsets)
    scores = {p: {k: [] for k in keys} for p in perm_ids}
    for f, (s, C) in enumerate(best_C.items()):
        te = groups == s
        tr = ~te
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        ytr0, gtr, yte = y[tr], groups[tr], y[te]
        sub_te = {k: m[te] for k, m in subsets.items()}
        for p in perm_ids:
            rng = np.random.default_rng([seed, p, f])
            ytr = ytr0.copy()
            for g in np.unique(gtr):
                m = gtr == g
                ytr[m] = rng.permutation(ytr[m])
            lr = LogisticRegression(C=C, class_weight=class_weight, max_iter=max_iter)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                lr.fit(Xtr, ytr)
            ok = lr.predict(Xte) == yte
            scores[p]["all"].append(ok.mean())
            for k, m in sub_te.items():
                if m.any():
                    scores[p][k].append(ok[m].mean())
    return [dict(perm=p, **{k: float(np.mean(v)) for k, v in scores[p].items()})
            for p in perm_ids]


def permutation_null(X, y, groups, best_C, n_permutations=1000, seed=0, subsets=None,
                     class_weight=None, max_iter=1000, n_jobs=-1, path=None, chunk=None,
                     verbose=True):
    """Null distribution of the mean per-subject accuracy (within-subject label shuffles).

    ``best_C``: ``{subject: C}`` from :func:`loso`. ``subsets``: ``{name: row mask}`` also
    scored on (e.g. per language). With ``path`` (CSV) results are appended as they are
    produced and an interrupted run resumes where it stopped. Returns a DataFrame
    (``perm``, ``all``, one column per subset).
    """
    import pandas as pd
    from joblib import Parallel, delayed
    from .connectivity import _n_workers
    subsets = subsets or {}
    done = pd.DataFrame()
    if path is not None and os.path.exists(path):
        done = pd.read_csv(path)
    todo = [p for p in range(n_permutations) if p not in set(done.get("perm", []))]
    if not todo:
        return done.sort_values("perm").head(n_permutations).reset_index(drop=True)
    workers = _n_workers(n_jobs)
    chunk = chunk or max(1, min(10, int(np.ceil(len(todo) / workers))))
    batches = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    t0 = time.perf_counter()
    rows = []
    # write a batch of results each time `workers` chunks have finished
    for b0 in range(0, len(batches), workers):
        part = Parallel(n_jobs=workers)(
            delayed(_perm_chunk)(X, y, groups, best_C, ids, seed, subsets, class_weight,
                                 max_iter) for ids in batches[b0:b0 + workers])
        new = pd.DataFrame([r for chunk_rows in part for r in chunk_rows])
        rows.append(new)
        if path is not None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            new.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        if verbose:
            n = sum(len(r) for r in rows)
            el = time.perf_counter() - t0
            print(f"  permutations {len(done) + n}/{n_permutations} "
                  f"({el:.0f} s, ~{el / n * (len(todo) - n):.0f} s left)")
    out = pd.concat([done] + rows, ignore_index=True)
    return out.sort_values("perm").reset_index(drop=True)


def perm_p_value(null, observed):
    """``(1 + #{null >= observed}) / (1 + n)`` (never exactly 0)."""
    null = np.asarray(null, float)
    return float((1 + np.sum(null >= observed - 1e-12)) / (1 + null.size))


# --------------------------------------------------------------------------------------
# One problem x model, saved to disk
# --------------------------------------------------------------------------------------

def _fold_metrics(y, pred, proba, classes, groups, positive=None, subsets=None):
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    rows = []
    for s in np.unique(groups):
        m = groups == s
        r = dict(subject=s, accuracy=accuracy_score(y[m], pred[m]),
                 f1_macro=f1_score(y[m], pred[m], average="macro", labels=classes,
                                   zero_division=0))
        if positive is not None and len(np.unique(y[m])) == 2:
            r["auc"] = roc_auc_score(y[m] == positive,
                                     proba[m, list(classes).index(positive)])
        for k, sm in (subsets or {}).items():
            mm = m & sm
            if mm.any():
                r[f"accuracy_{k}"] = accuracy_score(y[mm], pred[mm])
        rows.append(r)
    return rows


def run_problem(df, problem, model, result_dir, Cs=DEFAULT_CS, n_permutations=1000,
                seed=0, n_jobs=-1, overwrite=False, verbose=True):
    """Evaluate one model on one problem and save everything to
    ``<result_dir>/classification/<problem>/<model>/``.

    Files: ``predictions.csv``, ``folds.csv``, ``coefficients.csv``, ``confusion.csv``,
    ``permutations.csv`` (problems with a permutation test) and ``summary.json``.
    The LOSO step is skipped if its files exist (unless ``overwrite``); the permutation
    test resumes from ``permutations.csv``. Returns the summary dict.
    """
    import pandas as pd
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
    spec = PROBLEMS[problem]
    out = problem_dir(result_dir, problem, model)
    os.makedirs(out, exist_ok=True)
    X, y, groups, meta, feats = problem_data(df, problem, model)
    classes_order = list(spec["classes"])
    subsets = ({l: (meta["language"] == l).to_numpy() for l in LANGUAGES}
               if problem == "fw_vs_bw" else {})
    if verbose:
        print(f"[{problem} | {model}] {X.shape[0]} windows x {X.shape[1]} features, "
              f"{len(np.unique(groups))} subjects")

    pred_path = os.path.join(out, "predictions.csv")
    folds_path = os.path.join(out, "folds.csv")
    if overwrite or not (os.path.exists(pred_path) and os.path.exists(folds_path)):
        for f in ("permutations.csv",):
            if overwrite and os.path.exists(os.path.join(out, f)):
                os.remove(os.path.join(out, f))
        r = loso(X, y, groups, Cs, scoring=spec["scoring"],
                 class_weight=spec["class_weight"], n_jobs=n_jobs, verbose=verbose)
        classes = list(r["classes"])
        preds = meta.copy()
        preds["y_true"], preds["y_pred"] = y, r["pred"]
        for k, c in enumerate(classes):
            preds[f"proba_{c}"] = r["proba"][:, k]
        preds.to_csv(pred_path, index=False, float_format="%.5g")
        folds = pd.DataFrame(r["folds"]).merge(
            pd.DataFrame(_fold_metrics(y, r["pred"], r["proba"], classes, groups,
                                       spec["positive"], subsets)), on="subject")
        folds.to_csv(folds_path, index=False, float_format="%.5g")
        # coefficients (standardised features), mean / sd over the LOSO folds
        coef = r["coef"]                                       # [folds, k, p]
        rows_k = classes if coef.shape[1] > 1 else [classes[1]]
        ctab = pd.DataFrame({"feature": feats})
        for k, c in enumerate(rows_k):
            ctab[f"coef_{c}_mean"] = coef[:, k].mean(0)
            ctab[f"coef_{c}_sd"] = coef[:, k].std(0)
        if coef.shape[1] == 1:
            ctab["abs_mean"] = np.abs(coef[:, 0].mean(0))
        else:
            ctab["abs_mean"] = np.abs(coef.mean(0)).mean(0)   # mean |coef| over classes
        ctab.sort_values("abs_mean", ascending=False).to_csv(
            os.path.join(out, "coefficients.csv"), index=False, float_format="%.5g")
    preds = pd.read_csv(pred_path, dtype={"subject": str})
    folds = pd.read_csv(folds_path, dtype={"subject": str})
    y_pred = preds["y_pred"].astype(str).to_numpy()

    cm = confusion_matrix(y, y_pred, labels=classes_order)
    pd.DataFrame(cm, index=[f"true_{c}" for c in classes_order],
                 columns=[f"pred_{c}" for c in classes_order]).to_csv(
        os.path.join(out, "confusion.csv"))

    summary = dict(problem=problem, model=model, n_windows=int(len(y)),
                   n_features=int(X.shape[1]), n_subjects=int(len(folds)),
                   chance=1.0 / len(classes_order),
                   accuracy=float(folds["accuracy"].mean()),
                   accuracy_sd=float(folds["accuracy"].std()),
                   accuracy_pooled=float(accuracy_score(y, y_pred)),
                   f1_macro=float(f1_score(y, y_pred, average="macro", labels=classes_order)),
                   f1_macro_folds=float(folds["f1_macro"].mean()),
                   best_C=folds["best_C"].value_counts().to_dict(),
                   confusion_matrix=cm.tolist(), labels=classes_order)
    if spec["positive"] is not None:
        pos = spec["positive"]
        summary["auc"] = float(folds["auc"].mean()) if "auc" in folds else None
        summary["auc_pooled"] = float(roc_auc_score(y == pos, preds[f"proba_{pos}"]))
    if spec["class_weight"] == "balanced":
        from sklearn.metrics import balanced_accuracy_score
        summary["balanced_accuracy"] = float(balanced_accuracy_score(y, y_pred))
    for l in subsets:
        m = (meta["language"] == l).to_numpy()
        summary[f"accuracy_{l}"] = float(folds[f"accuracy_{l}"].mean())
        summary[f"f1_macro_{l}"] = float(f1_score(y[m], y_pred[m], average="macro"))

    if spec["permute"] and n_permutations:
        best_C = dict(zip(folds["subject"], folds["best_C"]))
        null = permutation_null(X, y, groups, best_C, n_permutations, seed, subsets,
                                spec["class_weight"], n_jobs=n_jobs,
                                path=os.path.join(out, "permutations.csv"), verbose=verbose)
        summary["n_permutations"] = int(len(null))
        summary["null_mean"] = float(null["all"].mean())
        summary["p_permutation"] = perm_p_value(null["all"], summary["accuracy"])
        for l in subsets:
            summary[f"p_permutation_{l}"] = perm_p_value(null[l], summary[f"accuracy_{l}"])
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


# --------------------------------------------------------------------------------------
# Summaries across models / problems
# --------------------------------------------------------------------------------------

def load_summary(result_dir, problem, model):
    path = os.path.join(problem_dir(result_dir, problem, model), "summary.json")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_folds(result_dir, problem, model):
    import pandas as pd
    return pd.read_csv(os.path.join(problem_dir(result_dir, problem, model), "folds.csv"),
                       dtype={"subject": str})


def compare_models(result_dir, problem, metric="accuracy", models=None):
    """Wilcoxon signed-rank (BH-corrected) between models on the per-subject scores."""
    from .stats import paired_table
    models = list(MODELS) if models is None else models
    order = ["SDTF+SPLV", "SDTF", "SPLV"]
    models = [m for m in order if m in models] + [m for m in models if m not in order]
    scores = {m: load_folds(result_dir, problem, m).sort_values("subject")[metric].to_numpy()
              for m in models}
    pairs = [(a, b, scores[a], scores[b]) for i, a in enumerate(models)
             for b in models[i + 1:]]
    tab = paired_table(pairs)
    tab.insert(0, "metric", metric)
    tab.insert(0, "problem", problem)
    return tab


def summarize(result_dir, problems=None, models=None):
    """Collect every saved problem x model into readable tables in
    ``<result_dir>/classification/``: ``summary.csv``, ``per_language.csv``,
    ``model_comparison.csv`` and ``results.json`` (nested model -> problem dict)."""
    import pandas as pd
    problems = list(PROBLEMS) if problems is None else problems
    models = list(MODELS) if models is None else models
    cdir = os.path.join(result_dir, "classification")
    rows, lang_rows, comps, nested = [], [], [], {}
    for p in problems:
        avail = [m for m in models if os.path.exists(
            os.path.join(problem_dir(result_dir, p, m), "summary.json"))]
        for m in avail:
            s = load_summary(result_dir, p, m)
            rows.append({k: s.get(k) for k in (
                "problem", "model", "n_windows", "n_features", "chance", "accuracy",
                "accuracy_sd", "accuracy_pooled", "f1_macro", "auc", "auc_pooled",
                "balanced_accuracy", "n_permutations", "null_mean", "p_permutation")})
            for l in LANGUAGES:
                if f"accuracy_{l}" in s:
                    lang_rows.append(dict(problem="per_language (c)", model=m, language=l,
                                          accuracy=s[f"accuracy_{l}"],
                                          f1_macro=s[f"f1_macro_{l}"],
                                          p_permutation=s.get(f"p_permutation_{l}")))
            nested.setdefault(m, {})[p] = dict(
                accuracy=s["accuracy"], f1=s["f1_macro"],
                confusion_matrix=dict(labels=s["labels"], counts=s["confusion_matrix"]),
                auc=s.get("auc"), p_permutation=s.get("p_permutation"))
            if p == "fw_vs_bw":
                nested[m]["per_language"] = {
                    l: dict(accuracy=s[f"accuracy_{l}"], f1=s[f"f1_macro_{l}"],
                            p_permutation=s.get(f"p_permutation_{l}")) for l in LANGUAGES}
        if len(avail) >= 2:
            metric = "auc" if PROBLEMS[p]["scoring"] == "roc_auc" else "accuracy"
            comp = compare_models(result_dir, p, metric, avail)
            comps.append(comp)
            for _, r in comp.iterrows():
                for m in (r["a"], r["b"]):
                    nested[m][p].setdefault("comparison_stats", []).append(
                        {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()})
            if p == "fw_vs_bw":
                for l in LANGUAGES:
                    comps.append(compare_models(result_dir, p, f"accuracy_{l}", avail))
    summary = pd.DataFrame(rows).dropna(axis=1, how="all")
    summary.to_csv(os.path.join(cdir, "summary.csv"), index=False, float_format="%.4g")
    per_lang = pd.DataFrame(lang_rows)
    if len(per_lang):
        per_lang.to_csv(os.path.join(cdir, "per_language.csv"), index=False,
                        float_format="%.4g")
    comparison = pd.concat(comps, ignore_index=True) if comps else pd.DataFrame()
    if len(comparison):
        comparison.to_csv(os.path.join(cdir, "model_comparison.csv"), index=False,
                          float_format="%.4g")
    with open(os.path.join(cdir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(nested, fh, indent=2, default=float)
    return summary, per_lang, comparison
