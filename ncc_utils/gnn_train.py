"""General training / evaluation for the GNN models (itfw vs spfw, held-out subjects).

Usage (from the project root, with the GNN environment)::

    D:/Universidad/2026_2/neuroia/envs/gnn/Scripts/python.exe -m ncc_utils.gnn_train \
        --models gatv2 braingb labram_a labram_b --measures sdtf splv both \
        --level subject --space channel --seeds 0 1 2 --split fixed

Design decisions (see also ``notes/gnn_notes.md``)
--------------------------------------------------
* Model modules (``gnn_gatv2``, ``gnn_braingb``, ``gnn_labram_a``, ``gnn_labram_b``) expose
  ``VARIANTS``, ``CONFIG`` (per-variant hyper-parameters), ``build(fold, variant, cfg)`` and
  ``loader(fold, idx, variant, batch_size, shuffle)``. Models implement
  ``set_stage(stage)`` (stage in "scratch" / "frozen" / "finetune": which parameters train)
  and ``is_backbone(param_name)`` (for the two learning rates).
* Split: the fixed split of the instructions (``gnn_data.subject_split``). Scratch and
  frozen variants train on train + val (11 subjects) for a fixed number of epochs (no
  validation set left for early stopping); finetuned variants train on 9, early-stop on the
  validation loss of the other 2 (patience 20, best state restored), after a frozen warm-up.
  ``--split triplets`` repeats everything over the 10 held-out triplets of scheme 37
  (supplementary: 6 test samples per fold at subject level are very noisy).
* Metrics on the test subjects: accuracy, balanced accuracy, ROC AUC, accuracy per test
  subject; at epoch level also "subject-vote" accuracy (mean probability per test
  subject x condition -> 6 decisions).
* Saved per run (``<GNN_DIR>/runs/<level>_<space>/<split>/<model>_<variant>_<measure>/
  seed<k>/``): ``metrics.json``, ``history.csv``, ``predictions.csv`` and ``model.pt``
  (trainable parameters and buffers only; pretrained frozen weights are not duplicated).
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import time
import traceback

import numpy as np

from .gnn_data import GNN_DIR, SUBJECTS, Fold, TaskData, subject_split, triplet_splits

MODELS = {"gatv2": "gnn_gatv2", "braingb": "gnn_braingb", "labram_a": "gnn_labram_a",
          "labram_b": "gnn_labram_b"}


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------------------
# Plain tensor batches (non-PyG models)
# --------------------------------------------------------------------------------------

class TensorBatch:
    """Minimal batch: tensor attributes + ``.to(device)``; always has ``y`` and ``idx``."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def to(self, dev):
        import torch
        for k, v in self.__dict__.items():
            if isinstance(v, torch.Tensor):
                setattr(self, k, v.to(dev, non_blocking=True))
        return self


class TensorLoader:
    """Iterates over ``idx`` in batches; ``make(batch_idx) -> TensorBatch``."""

    def __init__(self, idx, make, batch_size, shuffle, seed=0):
        self.idx, self.make, self.bs, self.shuffle = np.asarray(idx), make, batch_size, shuffle
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        order = self.rng.permutation(self.idx) if self.shuffle else self.idx
        for k in range(0, len(order), self.bs):
            yield self.make(order[k:k + self.bs])

    def __len__(self):
        return int(np.ceil(len(self.idx) / self.bs))


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def _optimizer(model, cfg, stage):
    import torch
    bb = [p for n, p in model.named_parameters() if p.requires_grad and model.is_backbone(n)]
    hd = [p for n, p in model.named_parameters() if p.requires_grad and not model.is_backbone(n)]
    groups = [g for g in ({"params": hd, "lr": cfg["lr"]},
                          {"params": bb, "lr": cfg.get("lr_backbone", cfg["lr"])}) if g["params"]]
    opt = torch.optim.AdamW if stage == "finetune" or cfg.get("adamw") else torch.optim.Adam
    return opt(groups, weight_decay=cfg.get("weight_decay", 1e-3))


def _run_epoch(model, loader, dev, opt=None):
    import torch
    import torch.nn.functional as F
    train = opt is not None
    model.train(train)
    if hasattr(model, "frozen_eval"):
        model.frozen_eval()            # keep frozen parts (BN / dropout) in eval mode
    tot, n, probs, idxs = 0.0, 0, [], []
    with torch.set_grad_enabled(train):
        for b in loader:
            b = b.to(dev)
            logits = model(b)
            y = b.y.view(-1).long()
            loss = F.cross_entropy(logits, y)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            tot += float(loss) * len(y)
            n += len(y)
            probs.append(torch.softmax(logits.detach().float(), -1)[:, 1].cpu().numpy())
            idxs.append(b.idx.view(-1).cpu().numpy())
    return tot / max(n, 1), np.concatenate(probs), np.concatenate(idxs)


def fit(model, mod, fold, variant, cfg, seed, log=print):
    """Train according to the variant; returns (model with best/final state, history)."""
    dev = device()
    bs = cfg["batch_size"]
    tr = mod.loader(fold, fold.itr, variant, bs, True, seed)
    va = mod.loader(fold, fold.iva, variant, bs, False, seed) if len(fold.iva) else None
    hist = []
    if variant == "finetuned":
        stages = [("frozen", cfg["warmup_epochs"]), ("finetune", cfg["epochs"])]
    else:
        stages = [("scratch" if variant == "scratch" else "frozen", cfg["epochs"])]
    best, best_loss, wait, ep = None, np.inf, 0, 0
    for stage, n_ep in stages:
        if n_ep <= 0:
            continue
        model.set_stage(stage)
        opt = _optimizer(model, cfg, stage)
        for _ in range(n_ep):
            ep += 1
            tl, tp, ti = _run_epoch(model, tr, dev, opt)
            row = dict(epoch=ep, stage=stage, train_loss=tl,
                       train_acc=float(np.mean((tp > 0.5) == fold.task.y[ti])))
            if va is not None:
                vl, vp, vi = _run_epoch(model, va, dev)
                row.update(val_loss=vl, val_acc=float(np.mean((vp > 0.5) == fold.task.y[vi])))
                if vl < best_loss - 1e-4:
                    best_loss, wait = vl, 0
                    best = copy.deepcopy({k: v.detach().cpu() for k, v in
                                          model.state_dict().items()})
                elif stage == "finetune":
                    wait += 1
            hist.append(row)
            if va is not None and stage == "finetune" and wait >= cfg.get("patience", 20):
                break
        if hist:
            log(f"    stage {stage} done at epoch {ep}: " +
                ", ".join(f"{k}={v:.3f}" for k, v in hist[-1].items() if isinstance(v, float)))
    if best is not None:
        model.load_state_dict(best)
    return model, hist


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------

def metrics(task, idx, prob):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
    y = task.y[idx]
    pred = (prob > 0.5).astype(int)
    out = dict(n_test=int(len(idx)), accuracy=float(accuracy_score(y, pred)),
               balanced_accuracy=float(balanced_accuracy_score(y, pred)),
               auc=float(roc_auc_score(y, prob)) if len(set(y)) > 1 else float("nan"))
    subj = task.subject[idx]
    out["per_subject_accuracy"] = {SUBJECTS[s]: float(np.mean(pred[subj == s] == y[subj == s]))
                                   for s in np.unique(subj)}
    if task.level == "epoch":
        keys = sorted(set(zip(subj.tolist(), y.tolist())))
        mp = np.array([prob[(subj == s) & (y == c)].mean() for s, c in keys])
        yc = np.array([c for _, c in keys])
        out["subject_vote_accuracy"] = float(np.mean((mp > 0.5) == yc))
        out["subject_vote_auc"] = float(roc_auc_score(yc, mp)) if len(set(yc)) > 1 else float("nan")
    return out


def run_one(model_name, variant, measure, level, space, split, split_name, seed, out_root,
            cfg_override=None, log=print, overwrite=False, tag=""):
    import pandas as pd
    import torch
    mod = importlib.import_module(f".{MODELS[model_name]}", __package__)
    run_dir = os.path.join(out_root, f"{level}_{space}", split_name,
                           f"{model_name}_{variant}{'-' + tag if tag else ''}_{measure}",
                           f"seed{seed}")
    if not overwrite and os.path.exists(os.path.join(run_dir, "metrics.json")):
        return json.load(open(os.path.join(run_dir, "metrics.json")))
    os.makedirs(run_dir, exist_ok=True)
    cfg = dict(mod.CONFIG[level][variant], **(cfg_override or {}))
    set_seed(seed)
    task = TaskData(level, space, measure, window=cfg.get("window", "post"),
                    permute=cfg.get("permute"))
    fold = Fold(task, split, center=cfg.get("center", True), k=cfg.get("k"),
                merge_val=variant != "finetuned")
    t0 = time.time()
    model = mod.build(fold, variant, cfg).to(device())
    model, hist = fit(model, mod, fold, variant, cfg, seed, log)
    _, prob, idx = _run_epoch(model, mod.loader(fold, fold.ite, variant, cfg["batch_size"],
                                                False, seed), device())
    m = metrics(task, idx, prob)
    m.update(model=model_name, variant=variant, measure=measure, level=level, space=space,
             split=split_name, seed=seed, tag=tag, seconds=round(time.time() - t0, 1),
             n_train=int(len(fold.itr)), n_val=int(len(fold.iva)), n_edges=int(fold.edges.shape[1]),
             n_nodes=len(task.nodes), epochs_run=len(hist), config=cfg,
             test_subjects=[SUBJECTS[s] for s in fold.test_subj],
             trainable_params=int(sum(p.numel() for p in model.parameters() if p.requires_grad)))
    pd.DataFrame(hist).to_csv(os.path.join(run_dir, "history.csv"), index=False)
    pd.DataFrame(dict(idx=idx, subject=[SUBJECTS[s] for s in task.subject[idx]],
                      cond=task.y[idx], epoch=task.epoch[idx], prob_spfw=prob,
                      pred=(prob > 0.5).astype(int))).to_csv(
        os.path.join(run_dir, "predictions.csv"), index=False)
    keep = model.checkpoint_keys() if hasattr(model, "checkpoint_keys") else None
    sd = {k: v.cpu() for k, v in model.state_dict().items() if keep is None or k in keep}
    torch.save(sd, os.path.join(run_dir, "model.pt"))
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(m, f, indent=1, default=str)
    return m


def summarize(out_root=None, level="subject", space="channel"):
    """Collect ``metrics.json`` into ``results_<level>_<space>.csv`` and a 7 x 3 table of
    balanced accuracy (mean over seeds / folds)."""
    import glob
    import pandas as pd
    out_root = out_root or f"{GNN_DIR}/runs"
    rows = []
    for p in glob.glob(os.path.join(out_root, f"{level}_{space}", "*", "*", "seed*",
                                    "metrics.json")):
        m = json.load(open(p))
        m.pop("config", None)
        m["per_subject_accuracy"] = json.dumps(m.get("per_subject_accuracy"))
        rows.append(m)
    if not rows:
        return None, None
    df = pd.DataFrame(rows)
    df["row"] = df.model + "-" + df.variant
    if "tag" in df:                           # optional run tag (e.g. a control), see --tag
        tg = df["tag"].fillna("").astype(str)
        df.loc[tg != "", "row"] = df.row + "-" + tg
    df.to_csv(os.path.join(out_root, f"results_{level}_{space}.csv"), index=False)
    piv = (df.groupby(["split", "row", "measure"]).balanced_accuracy
             .agg(lambda v: f"{np.mean(v):.2f} +/- {np.std(v):.2f} (n={len(v)})")
             .unstack("measure"))
    piv.to_csv(os.path.join(out_root, f"table_{level}_{space}.csv"))
    return df, piv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--measures", nargs="+", default=["sdtf", "splv", "both"])
    ap.add_argument("--level", default="subject")
    ap.add_argument("--space", default="channel")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--split", default="fixed", choices=["fixed", "triplets"])
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="cfg overrides key=value (json)")
    ap.add_argument("--tag", default="", help="suffix for the run directory / table row "
                    "(use with --set for controls, e.g. --tag pre --set patches=\"pre\")")
    a = ap.parse_args(argv)
    over = {k: json.loads(v) for k, v in (s.split("=", 1) for s in a.set)}
    splits = ([("fixed", subject_split())] if a.split == "fixed" else
              [(f"triplet{i}", s) for i, s in enumerate(triplet_splits())])
    out_root = f"{GNN_DIR}/runs"
    for name in a.models:
        mod = importlib.import_module(f".{MODELS[name]}", __package__)
        for variant in a.variants or mod.VARIANTS:
            if variant not in mod.VARIANTS:
                continue
            for measure in a.measures:
                if not mod.supports(measure, a.level, a.space):
                    print(f"skip {name} {variant} {measure} ({a.level}, {a.space}): unsupported",
                          flush=True)
                    continue
                for split_name, split in splits:
                    for seed in a.seeds:
                        print(f"RUN {name} {variant} {measure} {a.level} {a.space} "
                              f"{split_name} seed{seed}", flush=True)
                        try:
                            m = run_one(name, variant, measure, a.level, a.space, split,
                                        split_name, seed, out_root, over,
                                        log=lambda s: print(s, flush=True),
                                        overwrite=a.overwrite, tag=a.tag)
                            print(f"  -> bacc {m['balanced_accuracy']:.3f} auc {m['auc']:.3f} "
                                  f"per-subject {m['per_subject_accuracy']} "
                                  f"({m['seconds']} s)", flush=True)
                        except Exception:
                            print("  FAILED", flush=True)
                            traceback.print_exc()
    df, piv = summarize(out_root, a.level, a.space)
    if piv is not None:
        print(piv.to_string(), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
