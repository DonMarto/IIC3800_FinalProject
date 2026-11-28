"""Final batch: result tables (CSV, easy to read) from the run folders.

``python -m ncc_utils.final_tables`` writes to ``output/final/tables/``:

``runs.csv``            one row per run (all metrics, no per-subject / history columns)
``summary.csv``         one row per cell (model, variant, measure, time case, task, cv,
                        restriction): mean / sd over seeds of bacc, acc, macro F1, AUC, log-loss,
                        Brier; binomial threshold; subjects above 0.5; n seeds
``bacc_<task>_<cv>.csv``  pivot: rows = model-variant-measure, columns = time cases a-f
``six_<task>_<cv>_<case>.csv``  rows = model-variant-measure, columns = the 6 conditions,
                        values = mean output p (= P(second condition)), averaged over seeds
``per_subject.csv``     one row per run x test subject
``restricted.csv``      restricted runs (point 11), mean over seeds
``relation_attention.csv``  HeteroGAT 5 x 5 relation weights, mean over seeds, per cell
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from .final_data import CONDS6, OUT
from .final_eval import RUNS

TABLES = f"{OUT}/tables"
CELL = ["model", "variant", "measure", "time_case", "task", "cv", "restriction"]
METRICS = ["bacc", "acc", "f1_macro", "auc", "logloss", "brier"]
MODEL_ORDER = ["lr", "labram_frozen", "labram_ft", "braingb", "gat", "hgat"]


def load_runs():
    rows, subj, rel = [], [], []
    for f in glob.glob(f"{RUNS}/*/*/metrics.json"):
        m = json.load(open(f))
        for s in m.pop("per_subject", []):
            subj.append(dict({k: m.get(k) for k in CELL + ["seed"]}, **s))
        ra = m.pop("relation_attention", None)
        if ra is not None:
            rel.append(dict({k: m.get(k) for k in CELL + ["seed"]},
                            matrix=np.asarray(ra, float)))
        for k in ("history", "c_curve", "cfg"):
            m.pop(k, None)
        rows.append(m)
    return pd.DataFrame(rows), pd.DataFrame(subj), rel


def _label(df):
    return df.model.astype(str) + "-" + df.variant.astype(str) + "-" + df.measure.astype(str)


def summary(runs):
    agg = {f"{k}_{s}": (k, s) for k in METRICS for s in ("mean", "std")}
    agg.update(n_seeds=("seed", "count"), binom95=("binom95", "first"),
               n_test=("n_test", "first"), subj_above=("subj_above", "mean"),
               n_subjects=("n_subjects", "first"))
    out = runs.groupby(CELL, dropna=False).agg(**agg).reset_index()
    out["model"] = pd.Categorical(out.model, MODEL_ORDER + sorted(
        set(out.model) - set(MODEL_ORDER)), ordered=True)
    return out.sort_values(CELL).round(4)


def write_all():
    os.makedirs(TABLES, exist_ok=True)
    runs, subj, rel = load_runs()
    if runs.empty:
        print("no runs yet")
        return
    runs.to_csv(f"{TABLES}/runs.csv", index=False)
    subj.to_csv(f"{TABLES}/per_subject.csv", index=False)
    s = summary(runs)
    s.to_csv(f"{TABLES}/summary.csv", index=False)
    full = s[s.restriction == "none"].copy()
    full["row"] = _label(full)
    for (task, cv), g in full.groupby(["task", "cv"]):
        g.pivot_table(index="row", columns="time_case", values="bacc_mean", observed=True) \
         .to_csv(f"{TABLES}/bacc_{task}_{cv}.csv")
    unres = runs[runs.restriction == "none"].copy()
    unres["row"] = _label(unres)
    cols = [f"mean_{c}" for c in CONDS6]
    for (task, cv, tc), g in unres.groupby(["task", "cv", "time_case"]):
        t = g.groupby("row")[cols].mean().round(3)
        t.columns = CONDS6
        t.to_csv(f"{TABLES}/six_{task}_{cv}_{tc}.csv")
    s[s.restriction != "none"].to_csv(f"{TABLES}/restricted.csv", index=False)
    if rel:
        recs = []
        df = pd.DataFrame(rel)
        for key, g in df.groupby(CELL, dropna=False):
            M = np.nanmean(np.stack(g.matrix.values), 0)
            for i, src in enumerate(["LF", "RF", "LT", "RT", "CP"]):
                recs.append(dict(zip(CELL, key), source=src,
                                 **{tgt: round(float(M[i, j]), 4) for j, tgt in
                                    enumerate(["LF", "RF", "LT", "RT", "CP"])}))
        pd.DataFrame(recs).to_csv(f"{TABLES}/relation_attention.csv", index=False)
    print(f"{len(runs)} runs -> {TABLES}")


if __name__ == "__main__":
    write_all()
