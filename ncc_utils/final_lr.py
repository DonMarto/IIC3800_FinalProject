"""Final batch: logistic regression (the "direct" models, points 7-8).

Construction and decisions
--------------------------
* Model: L2-regularised logistic regression (``sklearn.linear_model.LogisticRegression``,
  lbfgs, ``class_weight="balanced"``), output ``p = P(second condition of the task)`` in
  [0, 1] (``predict_proba``; the decision function is the log-odds, -inf..inf; 0.5 / 0 =
  undecided).
* Features: the subject-centred, z-scored (training statistics, per feature) connectivity
  tensor of ``final_data.load_conn``, flattened. DTF: every ordered off-diagonal pair
  (directed); PLV: each unordered pair once (symmetric). PLV+DTF = concatenation.
  Variants: ``full`` (dynamic cases a / b: every window is a separate feature, T x pairs x
  bands), ``avg`` (mean over the windows first, as a static tensor), ``static`` (c-f).
* Exactness with ~1e6 features: the L2 solution lies in the span of the training samples
  (representer theorem), so the problem is solved exactly through the linear kernel
  ``K = X X' / d`` (built on the GPU column chunk by column chunk, never materialising the
  flattened matrix). With ``K_tr = Q L Q'``, the training samples are mapped to
  ``Phi = Q sqrt(L)`` and any sample to ``K_x,tr Q / sqrt(L)``; plain L2 logistic
  regression on ``Phi`` is the same model as on ``X / sqrt(d)`` (same predictions). The
  kernel of PLV+DTF is the sum of both kernels.
* C: grid 1e-4 .. 1e4 (17 values), chosen by class-balanced validation cross-entropy
  (the selection rule of every model, ``final_eval``). Trained on the training set only.
* Deterministic: one run per cell (the "3 seeds" rule applies to the stochastic models).
"""

from __future__ import annotations

import time as _time

import numpy as np

from .final_eval import balanced_weights, preds_table, save_run, _bce

CS = np.logspace(-4, 4, 17)


def pair_masks(mask):
    """(dtf_mask, plv_mask) over an allowed-edge mask [n, n] (source, target)."""
    n = mask.shape[0]
    i, j = np.indices((n, n))
    plv = mask & ~(mask.T & (i > j))
    return mask, plv


def kernels(X, mask, measures=("plv", "dtf"), device="cuda"):
    """Linear kernels of a standardised tensor ``X`` float16 ``[N, T, n, n, M, F]``.

    Returns {measure: K float64 [N, N]} with K = X_m X_m' / d_m."""
    import torch
    dmask, pmask = pair_masks(mask)
    out = {}
    for mi, m in enumerate(measures):
        pi, pj = np.where(dmask if m == "dtf" else pmask)
        G = torch.zeros(X.shape[0], X.shape[0], dtype=torch.float64, device=device)
        d = 0
        for t in range(X.shape[1]):
            xc = torch.as_tensor(np.ascontiguousarray(X[:, t][:, pi, pj, mi]), device=device)
            xc = xc.reshape(len(xc), -1).float()
            G += (xc @ xc.T).double()
            d += xc.shape[1]
        out[m] = (G / d).cpu().numpy()
    return out


def fit_predict(K, rows):
    """L2 logistic regression through the kernel; returns (p for all rows, info)."""
    from sklearn.linear_model import LogisticRegression
    import warnings
    tr = (rows.set == "train").values
    va = (rows.set == "val").values
    y = rows.y.values
    Ktt = K[np.ix_(tr, tr)]
    L, Q = np.linalg.eigh((Ktt + Ktt.T) / 2)
    keep = L > 1e-10 * L.max()
    proj = Q[:, keep] / np.sqrt(L[keep])
    Phi = K[:, tr] @ proj
    best = None
    curve = []
    for C in CS:
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=20000, tol=1e-6)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(Phi[tr], y[tr])
        pv = clf.predict_proba(Phi[va])[:, 1]
        loss = _bce(y[va], pv, balanced_weights(y[va]))
        curve.append(dict(C=float(C), val_loss=loss,
                          val_bacc=float((((pv >= .5) == y[va]).astype(float)
                                          * balanced_weights(y[va])).mean())))
        if best is None or loss < best[0] - 1e-12:
            best = (loss, C, clf)
    p = best[2].predict_proba(Phi)[:, 1]
    return p, dict(C=float(best[1]), val_loss=float(best[0]), rank=int(keep.sum()),
                   c_curve=curve)


def run_cell(K_by_measure, rows, group, base_info, measures_sets=None):
    """Fit / save the LR of every measure set (``plv``, ``dtf``, ``both``) of a group."""
    measures_sets = measures_sets or {"plv": ["plv"], "dtf": ["dtf"], "both": ["plv", "dtf"]}
    for name, ms in measures_sets.items():
        run = f"lr-{base_info['variant']}-{name}"
        from .final_eval import is_done
        if is_done(group, run):
            continue
        t0 = _time.perf_counter()
        K = sum(K_by_measure[m] for m in ms)
        p, info = fit_predict(K, rows)
        save_run(group, run, dict(base_info, model="lr", measure=name, seed=0,
                                  n_train=int((rows.set == "train").sum()),
                                  n_val=int((rows.set == "val").sum()),
                                  seconds=round(_time.perf_counter() - t0, 2)),
                 preds_table(rows, p)[lambda t: t.set.isin(["test", "other"])],
                 extra=dict(C=info["C"], val_loss=info["val_loss"],
                            kernel_rank=info["rank"], c_curve=info["c_curve"]))
