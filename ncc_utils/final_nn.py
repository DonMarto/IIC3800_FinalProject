"""Final batch: shared neural-network machinery (trainer, encoders, batching).

Construction and decisions (common to BrainGB, GAT, HeteroGAT and LaBraM-finetuned)
-----------------------------------------------------------------------------------
* Output: one logit -> sigmoid = ``p`` = P(second condition) (the same logistic output layer as the LR models,
  point 7). Loss: class-balanced binary cross-entropy.
* Training: AdamW, mini-batches of 32, gradient clipping 1.0, bf16 autocast on the GPU,
  at most ``max_epochs`` epochs; after every epoch the class-balanced validation
  cross-entropy is computed and the weights of the best epoch are restored (early stopping
  with ``patience``). Training set only (validation never merged), the same selection rule
  as the LR's choice of C.
* Seeds: 0, 1, 2 (initialisation and batch order); the data split never changes.
* Hyper-parameters are fixed a priori (no tuning on validation beyond the stopping epoch),
  identical for every input / time case, listed in ``DEFAULTS`` and stored in each run.
* Inputs. Edge tensor: subject-centred, z-scored per feature (training statistics) -> the
  same numbers the LR sees. EEG node signals (GAT / HeteroGAT): raw single-epoch EEG of the
  node's channel at 250 Hz over the time span of the case, divided by the training-set
  standard deviation (one scalar; amplitude differences between channels are kept).
"""

from __future__ import annotations

import copy
import time as _time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .final_eval import balanced_weights

DEFAULTS = dict(hidden=64, heads=4, layers=2, dropout=0.3, lr=1e-3, weight_decay=1e-2,
                batch=32, max_epochs=50, patience=15, clip=1.0)   # cap adaptive: final_run.CAP_STEPS


# --------------------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------------------

def standardize_(X, fit_rows, chunk_axis=1):
    """In-place per-feature z-scoring of a float16 array ``X [N, T, ...]`` with the mean /
    sd of ``fit_rows`` (constant features -> 0). Done chunk by chunk along ``chunk_axis``."""
    fit_rows = np.asarray(fit_rows)
    for t in range(X.shape[chunk_axis]):
        sl = (slice(None),) * chunk_axis + (t,)
        v = X[sl].astype(np.float32)
        mu = v[fit_rows].mean(0)
        sd = v[fit_rows].std(0)
        ok = sd > 1e-6
        v = np.where(ok, (v - mu) / np.where(ok, sd, 1), 0)
        X[sl] = v.astype(np.float16)
    return X


class Store:
    """Per-sample tensors of a group (numpy) with an optional GPU copy of the training and
    validation rows (if they fit in ``gpu_budget`` bytes)."""

    def __init__(self, arrays, gpu_rows, device="cuda", gpu_budget=2.5e9):
        self.cpu = {k: torch.from_numpy(v) for k, v in arrays.items()}
        self.device = device
        nbytes = sum(v[0].nbytes * len(gpu_rows) for v in arrays.values())
        self.gpu, self.pos = None, None
        if nbytes < gpu_budget:
            rows = torch.as_tensor(np.asarray(gpu_rows))
            self.gpu = {k: v[rows].to(device) for k, v in self.cpu.items()}
            self.pos = -np.ones(len(next(iter(arrays.values()))), np.int64)
            self.pos[np.asarray(gpu_rows)] = np.arange(len(gpu_rows))

    def get(self, idx):
        idx = np.asarray(idx)
        if self.gpu is not None and (self.pos[idx] >= 0).all():
            p = torch.as_tensor(self.pos[idx], device=self.device)
            return {k: v[p] for k, v in self.gpu.items()}
        t = torch.as_tensor(idx)
        return {k: v[t].to(self.device, non_blocking=True) for k, v in self.cpu.items()}


def edge_batch(x, msel):
    """``[B, T, n, n, M, F]`` -> ``[B, n, n, T * len(msel) * F]`` float32."""
    x = x[..., msel, :]
    B, T, n, _, M, Fb = x.shape
    return x.permute(0, 2, 3, 1, 4, 5).reshape(B, n, n, T * M * Fb).float()


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------

class EEGEncoder(nn.Module):
    """Shared 1-D CNN over each node's EEG signal (any length) -> ``hidden`` features."""

    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 16, 25, padding=12), nn.GELU(), nn.AvgPool1d(4, ceil_mode=True),
            nn.Conv1d(16, 32, 9, padding=4), nn.GELU(), nn.AvgPool1d(4, ceil_mode=True),
            nn.Conv1d(32, hidden, 5, padding=2), nn.GELU(), nn.AdaptiveAvgPool1d(1))

    def forward(self, eeg):                     # [B, n, L]
        B, n, L = eeg.shape
        return self.net(eeg.reshape(B * n, 1, L)).reshape(B, n, -1)


def mlp(d_in, d_hidden, d_out, dropout=0.0):
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(d_hidden, d_out))


# --------------------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------------------

def _predict(model, get_batch, idx, bs, device):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=device.startswith("cuda")):
        for i in range(0, len(idx), bs):
            out.append(model(get_batch(idx[i:i + bs])).float().reshape(-1))
    return torch.cat(out).cpu().numpy() if out else np.zeros(0)


def train_eval(model, get_batch, rows, cfg, seed, device="cuda", param_groups=None):
    """Train with early stopping on validation; returns (p for every row, history, info).

    ``get_batch(idx) -> inputs`` (anything ``model`` accepts) for row indices ``idx``."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    y = rows.y.values.astype(np.float32)
    tr = np.where(rows.set.values == "train")[0]
    va = np.where(rows.set.values == "val")[0]
    w_tr = torch.as_tensor(balanced_weights(y[tr]), dtype=torch.float32)
    w_va = balanced_weights(y[va])
    w_of = dict(zip(tr, w_tr.numpy()))
    model = model.to(device)
    opt = torch.optim.AdamW(param_groups or model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    best, bad, hist, best_ep = np.inf, 0, [], 0
    best_state = copy.deepcopy(model.state_dict())
    bs = cfg["batch"]
    t0 = _time.perf_counter()
    for ep in range(cfg["max_epochs"]):
        model.train()
        perm = rng.permutation(tr)
        tot, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            yb = torch.as_tensor(y[b], device=device)
            wb = torch.as_tensor([w_of[k] for k in b], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                logit = model(get_batch(b)).reshape(-1)
            loss = (F.binary_cross_entropy_with_logits(logit.float(), yb, reduction="none")
                    * wb).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            tot += float(loss)
            nb += 1
        pv = 1 / (1 + np.exp(-_predict(model, get_batch, va, 2 * bs, device)))
        pvc = np.clip(pv, 1e-7, 1 - 1e-7)
        vl = float(np.average(-(y[va] * np.log(pvc) + (1 - y[va]) * np.log(1 - pvc)),
                              weights=w_va))
        vb = float(np.average(((pv >= .5) == (y[va] == 1)).astype(float), weights=w_va))
        hist.append(dict(epoch=ep + 1, train_loss=tot / max(nb, 1), val_loss=vl, val_bacc=vb))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = copy.deepcopy(model.state_dict())
            best_ep = ep + 1
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    ev = np.where(rows.set.isin(["test", "other"]).values)[0]
    p = np.full(len(rows), np.nan)
    p[ev] = 1 / (1 + np.exp(-_predict(model, get_batch, ev, 2 * bs, device)))
    info = dict(best_epoch=best_ep, epochs_run=len(hist), val_loss=best,
                train_seconds=round(_time.perf_counter() - t0, 1),
                n_params=int(sum(q.numel() for q in model.parameters())))
    return p, hist, info, model
