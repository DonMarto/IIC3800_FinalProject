"""Final batch: orchestration (data -> LR / NN groups), resumable, parallel-safe.

Usage (from the project root, venv ``envs/gnn``)::

    python -m ncc_utils.final_run --queue data        # caches (GPU, ~once)
    python -m ncc_utils.final_run --chain lr labram gat braingb restrict hgat restrict_hgat
    python -m ncc_utils.final_run --bench             # synthetic timing (estimates)

Queues (user's priority order): lr, labram, gat, braingb, restrict (LR + GAT), hgat,
restrict_hgat. ``--chain`` runs them one after the other; several workers may run the same
chain (each group is claimed once per queue).

Work is split into GROUPS that share one loaded data set:

* ``conn``: (time case a-f) x (4 tasks) x (within, across) = 48 groups; each runs every LR
  variant and, for PLV / DTF / PLV+DTF and seeds 0-2, BrainGB, GAT and HeteroGAT (``avg`` /
  ``full`` for a / b, ``static`` otherwise).
* ``labram``: (c, d, e) x 4 tasks x 2 = 24 groups (frozen + finetuned seeds 0-2); results
  go to the same group folders as ``conn`` (``<case>-<task>-<cv>``).
* ``restrict``: 5 restrictions x (b, d) x 2 = 20 groups, ITFW vs SPFW, PLV+DTF: LR, GAT,
  HeteroGAT (non-averaged / static).

A worker claims a group by creating ``locks/<queue>/<group>.lock`` (atomic), so several
workers (e.g. one ``conn`` and one ``labram``) can run at once; finished groups get a
``.done`` file and finished runs a ``metrics.json`` (skipped on restart). A crash releases
the lock and the worker moves on (traceback in the log); ``--reclaim`` clears stale locks.
Outputs: ``output/final/runs/<group>/<run>/{metrics.json, preds.csv.gz}``.
"""

from __future__ import annotations

import argparse
import os
import time as _time
import traceback

import numpy as np

from .final_data import (DYNAMIC_CASES, N_CH, OUT, RESTRICTIONS, ROI_OF, SUBJECTS, TASKS,
                         TIME_CASES, load_conn, load_eeg200, load_eeg250, restriction_nodes,
                         sample_sets)

SEEDS = (0, 1, 2)
MEASURE_SETS = {"plv": [0], "dtf": [1], "both": [0, 1]}
LOCKS = f"{OUT}/locks"
CV = ("across", "within")       # user: all across-subject runs first
#: GPU bytes a worker may use to keep the training / validation rows resident (two workers
#: share the 6 GB card; larger stores are streamed from RAM batch by batch).
GPU_BUDGET = 1.2e9


# --------------------------------------------------------------------------------------
# Group lists and locking
# --------------------------------------------------------------------------------------

def conn_groups():
    order = ["c", "d", "e", "f", "b", "a"]          # cheap cases first
    return [f"{tc}-{task}-{cv}" for cv in CV for task in TASKS for tc in order]


def labram_groups():
    return [f"{tc}-{task}-{cv}" for cv in CV for task in TASKS for tc in ("d", "c", "e")]


def restrict_groups():
    return [f"R-{r}-{tc}-{cv}" for cv in CV for r in RESTRICTIONS for tc in ("b", "d")]


def _lock(queue, group):
    return f"{LOCKS}/{queue}/{group}"


LOCK_EXT = ".lock2"   # 2026-11-27 reorder: new workers lock with .lock2; a legacy ".lock"
#                       holding "hold" (placeholder used to drain the old workers) is ignored,
#                       one holding a pid (an old worker still running that group) is respected


def claim(queue, group):
    p = _lock(queue, group)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p + ".done"):
        return False
    if os.path.exists(p + ".lock"):
        try:
            if open(p + ".lock").read().strip() != "hold":
                return False
        except OSError:
            return False
    try:
        fd = os.open(p + LOCK_EXT, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def release(queue, group, done):
    p = _lock(queue, group)
    if done:
        open(p + ".done", "w").close()
    for ext in (LOCK_EXT,):
        if os.path.exists(p + ext):
            os.remove(p + ext)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def _eeg(rows, span, nodes=None):
    x = load_eeg250(rows, span)
    if nodes is not None:
        x = x[:, nodes]
    sd = float(x[(rows.set == "train").values].std())
    return (x / sd).astype(np.float16)


def _avg_over_time(X):
    acc = np.zeros((X.shape[0], 1) + X.shape[2:], np.float32)
    for t in range(X.shape[1]):
        acc[:, 0] += X[:, t]
    return (acc / X.shape[1]).astype(np.float16)


def _relation_attention(model, get_batch, idx, device, bs=64):
    """Mean HeteroGAT relation-level weight per (source ROI, target ROI) over ``idx``."""
    import torch
    present = model.present
    R = len(present)
    types = model.types.cpu().numpy()
    acc = np.zeros((5, 5))
    cnt = np.zeros((5, 5))
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), bs):
            model(get_batch(idx[i:i + bs]))
            beta = model.last_beta.float().sum(0).cpu().numpy()          # [R, n]
            for r in range(R):
                for tt in set(types):
                    sel = types == tt
                    acc[present[r], tt] += beta[r, sel].sum()
                    cnt[present[r], tt] += sel.sum() * min(bs, len(idx) - i)
    with np.errstate(invalid="ignore"):
        return np.round(acc / cnt, 4).tolist()


#: Adaptive epoch cap of the graph models (user, after greenlight 1): start at 50; a run whose
#: best (early-stopping) epoch is >= 45 raises the cap to 60 for all FUTURE runs, one >= 55
#: raises it to 75 (maximum). Finished runs are never recomputed. Shared by all workers
#: through ``state/max_epochs.json``; each run stores the cap it used (``cfg.max_epochs``).
#: LaBraM finetuning keeps its own cap (30) and does not move this one.
CAP_FILE = f"{OUT}/state/max_epochs.json"
CAP_STEPS = ((45, 60), (55, 75))      # (best epoch >=, new cap)


def current_cap():
    import json
    try:
        return int(json.load(open(CAP_FILE))["max_epochs"])
    except (OSError, ValueError, KeyError):
        return 50


def update_cap(best_epoch, group, run):
    import json
    cap = current_cap()
    new = cap
    for thr, val in CAP_STEPS:
        if best_epoch >= thr and val > new:
            new = val
    if new > cap:
        os.makedirs(os.path.dirname(CAP_FILE), exist_ok=True)
        hist = []
        if os.path.exists(CAP_FILE):
            hist = json.load(open(CAP_FILE)).get("history", [])
        hist.append(dict(time=_time.strftime("%Y-%m-%d %H:%M:%S"), old=cap, new=new,
                         trigger=f"{group}/{run}", best_epoch=int(best_epoch)))
        tmp = CAP_FILE + f".{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(dict(max_epochs=new, history=hist), f, indent=1)
        from .final_data import replace_retry
        replace_retry(tmp, CAP_FILE)
        print(f"  epoch cap raised {cap} -> {new} (best epoch {best_epoch} in {group}/{run})",
              flush=True)


def run_nn(group, run, build, get_batch, rows, info, seed, device, cfg=None,
           hetero=False, param_groups=None):
    import torch
    from .final_eval import is_done, preds_table, save_run
    from .final_nn import DEFAULTS, train_eval
    if is_done(group, run):
        return
    adaptive = cfg is None                       # graph models (LaBraM passes its own cfg)
    cfg = dict(DEFAULTS, **(cfg or {}))
    if adaptive:
        cfg["max_epochs"] = current_cap()
    t0 = _time.perf_counter()
    model = build()
    pg = param_groups(model) if param_groups else None
    p, hist, tinfo, model = train_eval(model, get_batch, rows, cfg, seed, device, pg)
    extra = dict(tinfo, cfg=cfg)
    if hetero:
        ev = np.where((rows.set == "test").values)[0]
        extra["relation_attention"] = _relation_attention(model, get_batch, ev, device)
    ev_rows = rows.set.isin(["test", "other"]).values
    save_run(group, run, dict(info, seed=seed, seconds=round(_time.perf_counter() - t0, 1),
                              n_train=int((rows.set == "train").sum()),
                              n_val=int((rows.set == "val").sum())),
             preds_table(rows, p)[ev_rows], hist, extra)
    print(f"  {group} {run}: {extra['train_seconds']} s, best epoch {tinfo['best_epoch']}"
          f" (cap {cfg['max_epochs']})", flush=True)
    if adaptive:
        update_cap(tinfo["best_epoch"], group, run)
    del model
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------------------
# Group runners
# --------------------------------------------------------------------------------------

def _group_done(group, runs):
    from .final_eval import is_done
    return all(is_done(group, r) for r in runs)


def run_conn_group(group, device="cuda", model="lr"):
    """One model family (``lr``, ``gat``, ``braingb``, ``hgat``) on one conn group."""
    from .final_braingb import BrainGBModel
    from .final_gat import GATModel
    from .final_hgat import HGATModel
    from .final_lr import kernels, run_cell
    from .final_nn import Store, edge_batch, standardize_
    tc, task, cv = group.split("-")
    dyn = tc in DYNAMIC_CASES
    variants = (["full", "avg"] if dyn else ["static"]) if model != "braingb" else \
               (["avg"] if dyn else ["static"])
    seeds = [0] if model == "lr" else list(SEEDS)
    expected = [f"{model}-{v}-{m}" + ("" if model == "lr" else f"-s{s}")
                for v in variants for m in MEASURE_SETS for s in seeds]
    if _group_done(group, expected):
        return
    t0 = _time.perf_counter()
    rows = sample_sets(task, cv)
    tr = np.where((rows.set == "train").values)[0]
    trva = np.where(rows.set.isin(["train", "val"]).values)[0]
    base = dict(time_case=tc, task=task, cv=cv, restriction="none", group=group)
    need_full = dyn and "full" in variants
    if need_full:
        X = load_conn(rows, tc)
        Xavg = _avg_over_time(X)
        standardize_(X, tr)
    else:
        X = None
        Xavg = load_conn(rows, tc, avg=dyn)          # static cases: the tensor itself
    standardize_(Xavg, tr)
    print(f"{group} [{model}]: {len(rows)} samples, loaded in "
          f"{_time.perf_counter() - t0:.0f} s", flush=True)
    mask = ~np.eye(N_CH, dtype=bool)
    stat_name = "avg" if dyn else "static"

    if model == "lr":
        arrays = {"full": X, stat_name: Xavg}
        for v in variants:
            run_cell(kernels(arrays[v], mask, device=device), rows, group,
                     dict(base, variant=v))
        print(f"{group}: LR done ({_time.perf_counter() - t0:.0f} s)", flush=True)
        return

    eeg = _eeg(rows, TIME_CASES[tc]["span"]) if model != "braingb" else \
        np.zeros((len(rows), N_CH, 1), np.float16)
    s_static = Store({"x": Xavg, "eeg": eeg}, trva, device, GPU_BUDGET)
    plan = [(model, stat_name, s_static, 1)]
    if need_full:
        s_full = Store({"x": X, "eeg": eeg}, trva, device, GPU_BUDGET)
        plan = [(model, "full", s_full, X.shape[1])] + plan
    for model, variant, S, T in plan:
        for mname, msel in MEASURE_SETS.items():
            D = T * len(msel) * Xavg.shape[-1]

            def gb(idx, S=S, msel=msel):
                b = S.get(idx)
                return dict(edge=edge_batch(b["x"], msel), eeg=b["eeg"].float())

            build = {"braingb": lambda D=D: BrainGBModel(N_CH, D, mask, _cfg()),
                     "gat": lambda D=D: GATModel(N_CH, D, mask, _cfg()),
                     "hgat": lambda D=D: HGATModel(N_CH, D, mask, ROI_OF, _cfg())}[model]
            for seed in SEEDS:
                run_nn(group, f"{model}-{variant}-{mname}-s{seed}", build, gb, rows,
                       dict(base, model=model, variant=variant, measure=mname), seed, device,
                       hetero=model == "hgat")
    print(f"{group}: done in {(_time.perf_counter() - t0) / 60:.1f} min", flush=True)


def _cfg():
    from .final_nn import DEFAULTS
    return dict(DEFAULTS)


def run_labram_group(group, device="cuda"):
    from .final_eval import is_done, preds_table, save_run
    from .final_labram import FT_CFG, LaBraMClassifier, embeddings
    from .final_lr import fit_predict
    from .final_nn import Store, standardize_
    tc, task, cv = group.split("-")
    rows = sample_sets(task, cv)
    tr = np.where((rows.set == "train").values)[0]
    trva = np.where(rows.set.isin(["train", "val"]).values)[0]
    base = dict(time_case=tc, task=task, cv=cv, restriction="none", group=group,
                measure="raw", variant="raw")
    run = "labram_frozen-raw-raw-s0"
    if not is_done(group, run):
        t0 = _time.perf_counter()
        from .final_data import index
        E = embeddings(tc, device)
        idx = index()
        mu = np.stack([E[(idx.subject == s).values].mean(0) for s in SUBJECTS])
        Z = (E[rows.gid.values] - mu[[SUBJECTS.index(s) for s in rows.subject]])
        Z = Z[:, None].astype(np.float16)
        standardize_(Z, tr)
        Z = Z[:, 0].astype(np.float64)
        p, info = fit_predict(Z @ Z.T / Z.shape[1], rows)
        ev = rows.set.isin(["test", "other"]).values
        save_run(group, run, dict(base, model="labram_frozen", seed=0,
                                  seconds=round(_time.perf_counter() - t0, 1),
                                  n_train=len(tr), n_val=int((rows.set == "val").sum())),
                 preds_table(rows, p)[ev], extra=dict(C=info["C"], val_loss=info["val_loss"],
                                                      c_curve=info["c_curve"]))
    S = Store({"eeg": load_eeg200(rows)}, trva, device)
    for seed in SEEDS:
        run_nn(group, f"labram_ft-raw-raw-s{seed}",
               lambda: LaBraMClassifier(tc, FT_CFG["drop_path"]), S.get, rows,
               dict(base, model="labram_ft"), seed, device, cfg=FT_CFG,
               param_groups=lambda m: m.param_groups(FT_CFG))


def run_restrict_group(group, device="cuda", models=("lr", "gat")):
    from .final_gat import GATModel
    from .final_hgat import HGATModel
    from .final_lr import kernels, run_cell
    from .final_nn import Store, edge_batch, standardize_
    _, rname, tc, cv = group.split("-", 1)[0], *group.split("-", 1)[1].rsplit("-", 2)
    task = "itfw_spfw"
    variant = "full" if tc in DYNAMIC_CASES else "static"
    expected = [f"lr-{variant}-both" if m == "lr" else f"{m}-{variant}-both-s{s}"
                for m in models for s in (SEEDS if m != "lr" else [0])]
    if _group_done(group, expected):
        return
    rows = sample_sets(task, cv)
    tr = np.where((rows.set == "train").values)[0]
    trva = np.where(rows.set.isin(["train", "val"]).values)[0]
    nodes, mask, band = restriction_nodes(rname)
    X = load_conn(rows, tc, restrict=dict(nodes=nodes, bands=[band]))
    standardize_(X, tr)
    base = dict(time_case=tc, task=task, cv=cv, restriction=rname, group=group,
                variant=variant)
    if "lr" in models:
        run_cell(kernels(X, mask, device=device), rows, group, base,
                 measures_sets={"both": ["plv", "dtf"]})
    eeg = _eeg(rows, TIME_CASES[tc]["span"], nodes)
    S = Store({"x": X, "eeg": eeg}, trva, device, GPU_BUDGET)
    D = X.shape[1] * 2 * X.shape[-1]

    def gb(idx):
        b = S.get(idx)
        return dict(edge=edge_batch(b["x"], [0, 1]), eeg=b["eeg"].float())

    types = ROI_OF[nodes]
    for model in [m for m in models if m != "lr"]:
        build = (lambda: GATModel(len(nodes), D, mask, _cfg())) if model == "gat" else \
                (lambda: HGATModel(len(nodes), D, mask, types, _cfg()))
        for seed in SEEDS:
            run_nn(group, f"{model}-{variant}-both-s{seed}", build, gb, rows,
                   dict(base, model=model, measure="both"), seed, device,
                   hetero=model == "hgat")


# --------------------------------------------------------------------------------------
# Synthetic benchmark (for the time estimate; no data needed)
# --------------------------------------------------------------------------------------

def bench(device="cuda", n_batches=10):
    import torch
    from .final_braingb import BrainGBModel
    from .final_gat import GATModel
    from .final_hgat import HGATModel
    from .final_nn import DEFAULTS
    cfg = dict(DEFAULTS)
    mask = ~np.eye(N_CH, dtype=bool)
    out = {}
    cases = {"static_both": (1, 10, 1125), "full_a_both": (58, 10, 1125),
             "full_b_both": (45, 10, 875), "static_f": (1, 10, 50)}
    for name, (T, MF, L) in cases.items():
        for model in ("braingb", "gat", "hgat"):
            if model == "braingb" and T > 1:
                continue
            D = T * MF
            m = {"braingb": lambda: BrainGBModel(N_CH, D, mask, cfg),
                 "gat": lambda: GATModel(N_CH, D, mask, cfg),
                 "hgat": lambda: HGATModel(N_CH, D, mask, ROI_OF, cfg)}[model]().to(device)
            opt = torch.optim.AdamW(m.parameters(), 1e-3)
            b = dict(edge=torch.randn(32, N_CH, N_CH, D, device=device),
                     eeg=torch.randn(32, N_CH, L, device=device))
            for i in range(n_batches + 2):
                if i == 2:
                    torch.cuda.synchronize()
                    t0 = _time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = m(b).float().pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            out[f"{model}-{name}"] = (_time.perf_counter() - t0) / n_batches
            print(f"{model}-{name}: {1000 * out[f'{model}-{name}']:.1f} ms / batch of 32, "
                  f"peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
            del m, opt, b
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    from .final_labram import LaBraMClassifier
    for case in ("c", "d", "e"):
        m = LaBraMClassifier(case).to(device)
        opt = torch.optim.AdamW(m.parameters(), 1e-4)
        b = dict(eeg=torch.randn(32, 50, 900, device=device))
        for i in range(n_batches + 2):
            if i == 2:
                torch.cuda.synchronize()
                t0 = _time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(b).float().pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        dt = (_time.perf_counter() - t0) / n_batches
        print(f"labram_ft-{case}: {1000 * dt:.1f} ms / batch of 32, peak "
              f"{torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
        del m, opt
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return out


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", choices=["data", "lr", "labram", "gat", "braingb", "restrict",
                                        "hgat", "restrict_hgat"])
    ap.add_argument("--chain", nargs="*", help="queues to run one after the other")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--reclaim", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-budget", type=float, default=GPU_BUDGET)
    a = ap.parse_args()
    globals()["GPU_BUDGET"] = a.gpu_budget
    if os.name == "nt":      # keep the machine from idle-sleeping while this process runs
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    if a.bench:
        bench(a.device)
        return
    if a.queue == "data":
        from .final_data import build_all
        build_all(a.device)
        return
    for q in (a.chain or [a.queue]):
        run_queue(q, a.device, a.only, a.reclaim)


#: queue -> (group list, runner, file that must exist before starting)
def _queues():
    from .final_data import DATA, SPLITS
    conn_ready = f"{DATA}/subject_means.npz"
    return {
        "lr": (conn_groups, lambda g, d: run_conn_group(g, d, "lr"), conn_ready),
        "labram": (labram_groups, run_labram_group, f"{SPLITS}/within.csv"),
        "gat": (conn_groups, lambda g, d: run_conn_group(g, d, "gat"), conn_ready),
        "braingb": (conn_groups, lambda g, d: run_conn_group(g, d, "braingb"), conn_ready),
        "restrict": (restrict_groups, lambda g, d: run_restrict_group(g, d, ("lr", "gat")),
                     conn_ready),
        "hgat": (conn_groups, lambda g, d: run_conn_group(g, d, "hgat"), conn_ready),
        "restrict_hgat": (restrict_groups, lambda g, d: run_restrict_group(g, d, ("hgat",)),
                          conn_ready),
    }


def run_queue(queue, device, only=None, reclaim=False):
    """``queue`` may carry filters ``name[:regime[:task]]``, e.g. ``gat:across:itfw_spfw``
    (locks use the base name). Restricted queues exist only for itfw_spfw."""
    queue, regime, task = (queue.split(":") + ["", ""])[:3]
    groups_fn, runner, ready = _queues()[queue]
    while not os.path.exists(ready):                 # e.g. LaBraM worker started early
        print(f"queue {queue}: waiting for {ready}", flush=True)
        _time.sleep(60)
    groups = groups_fn()
    if regime:
        groups = [g for g in groups if g.endswith(f"-{regime}")]
    if task:
        groups = [g for g in groups if (f"-{task}-" in g) or
                  (g.startswith("R-") and task == "itfw_spfw")]
    if only:
        groups = [g for g in groups if g in only]
    if reclaim:
        for g in groups:
            p = _lock(queue, g) + LOCK_EXT
            if os.path.exists(p):
                os.remove(p)
    t0 = _time.perf_counter()
    print(f"queue {queue}: start ({len(groups)} groups)", flush=True)
    for g in groups:
        if not claim(queue, g):
            continue
        ok = False
        try:
            runner(g, device)
            ok = True
        except Exception:
            print(f"FAILED {queue} {g}\n{traceback.format_exc()}", flush=True)
        finally:
            release(queue, g, ok)
    print(f"queue {queue} finished in {(_time.perf_counter() - t0) / 3600:.2f} h", flush=True)

if __name__ == "__main__":
    main()
