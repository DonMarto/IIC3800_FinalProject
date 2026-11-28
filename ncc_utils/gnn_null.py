"""Label-permutation null for the subject-level triplet CV (added 2026-11-26).

Why: in the triplet CV, the pre-stimulus control scored clearly BELOW chance for every
connectivity model (balanced accuracy ~0.35, AUC ~0.25-0.35, stable over seeds). With two
subject-centred samples per subject, leave-subjects-out CV can be biased below 0.5 under
the null, so 0.5 may be the wrong reference for the post-onset scores too.

What: ``TaskData(permute=p)`` swaps the itfw / spfw labels of each subject with probability
0.5 (seeded by p); the data are untouched. The full triplet CV (10 folds, training seed 0)
is rerun for each permutation p; the null distribution is the per-permutation mean
balanced accuracy / AUC. Runs go to ``output/gnn/runs_null`` (not mixed with the real
results); summary ``runs_null/null_summary.csv`` + ``null_table.csv`` (p-value = fraction
of null means >= the observed mean, with +1 correction).

CLI: python -m ncc_utils.gnn_null --n-perm 20 [--window post|pre] [--cells ...] [--suffix _x]
(finished runs are reused, so increasing --n-perm only adds the new permutations)
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .gnn_data import GNN_DIR
from .gnn_train import run_one
from .gnn_data import triplet_splits

CELLS = [("gatv2", "scratch", "both", "roi"), ("braingb", "frozen", "both", "roi"),
         ("braingb", "finetuned", "both", "roi"), ("labram_a", "frozen", "both", "roi"),
         ("labram_a", "frozen", "splv", "channel")]


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-perm", type=int, default=20)
    ap.add_argument("--window", default="post")
    ap.add_argument("--cells", nargs="*", default=None,
                    help="subset of CELLS as model-variant-measure-space, e.g. gatv2-scratch-both-roi")
    ap.add_argument("--suffix", default="", help="suffix of the summary / table file names")
    a = ap.parse_args(argv)
    out_root = f"{GNN_DIR}/runs_null"
    splits = [(f"triplet{i}", s) for i, s in enumerate(triplet_splits())]
    rows = []
    cells = [c for c in CELLS if a.cells is None or "-".join(c) in a.cells]
    for model, variant, measure, space in cells:
        for p in range(a.n_perm):
            for split_name, split in splits:
                try:
                    m = run_one(model, variant, measure, "subject", space, split, split_name, 0,
                                out_root, dict(permute=p, window=a.window), log=lambda s: None,
                                tag=f"{a.window}-perm{p}")
                except Exception as e:                     # noqa: BLE001
                    print("FAILED", model, variant, measure, space, p, split_name, e, flush=True)
                    continue
                rows.append(dict(model=model, variant=variant, measure=measure, space=space,
                                 window=a.window, perm=p, split=split_name,
                                 bacc=m["balanced_accuracy"], auc=m["auc"]))
            print(model, variant, measure, space, "perm", p, "done", flush=True)
    df = pd.DataFrame(rows)
    f = os.path.join(out_root, f"null_summary_{a.window}{a.suffix}.csv")
    df.to_csv(f, index=False)
    obs = pd.concat([pd.read_csv(f"{GNN_DIR}/runs/results_subject_{sp}.csv")
                     for sp in ("roi", "channel")])
    obs = obs[obs.split.str.startswith("triplet") & (obs.seed == 0)]
    tab = []
    for (model, variant, measure, space), g in df.groupby(["model", "variant", "measure", "space"]):
        null = g.groupby("perm")[["bacc", "auc"]].mean()
        row = f"{model}-{variant}" + ("" if a.window == "post" else "-pre")
        o = obs[(obs.row == row) & (obs.measure == measure) & (obs.space == space)]
        ob, oa = o.balanced_accuracy.mean(), o.auc.mean()
        tab.append(dict(model=model, variant=variant, measure=measure, space=space,
                        window=a.window, n_perm=len(null),
                        null_bacc_mean=null.bacc.mean(), null_bacc_sd=null.bacc.std(),
                        null_auc_mean=null.auc.mean(), null_auc_sd=null.auc.std(),
                        observed_bacc=ob, observed_auc=oa,
                        p_bacc=(1 + (null.bacc >= ob).sum()) / (1 + len(null)),
                        p_auc=(1 + (null.auc >= oa).sum()) / (1 + len(null))))
    tab = pd.DataFrame(tab).round(3)
    tab.to_csv(os.path.join(out_root, f"null_table_{a.window}{a.suffix}.csv"), index=False)
    print(tab.to_string(), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
