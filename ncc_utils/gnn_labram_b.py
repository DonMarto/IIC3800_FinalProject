"""Models 4 & 5 — LaBraM-B-Frozen / LaBraM-B-Finetuned (raw EEG -> LaBraM -> GATv2).

Construction and decisions
--------------------------
* EEG (``gnn_data.build_eeg_cache``): the same epochs as the connectivity (after the
  dataset's own cleaning and the 100 uV rejection), NOT ERP-removed (LaBraM was pretrained
  on raw EEG), the 71 electrodes with a name in LaBraM's vocabulary, resampled to 200 Hz,
  divided by 100 (LaBraM's unit convention, uV / 100). 5 s epoch = 5 patches of 1 s
  (-1.5..3.5 s). LaBraM was pretrained on 0.1-75 Hz data; ours is low-passed at 40 Hz.
* LaBraM-Base with the pretrained weights (see ``gnn_labram_a.load_labram``). Blocks 0-9
  are never trained in either variant, so their output is computed once for every epoch
  and cached (``cache/labram_tokens_l10.npy``, float16). The models run only blocks 10-11
  (+ final norms) on the cached tokens: identical to running the full frozen network, but
  ~6x cheaper, which makes finetuning feasible on the 6 GB laptop GPU.
* Node features: per electrode, mean of its output patch tokens over the patches centred
  at >= 0 s (patches 2-5: 0, 1, 2, 3 s centres; the first, pre-onset patch is context only),
  then LaBraM's ``fc_norm``. Subject level: per-epoch node features averaged over all
  epochs of the recording (separated epochs, then average of embeddings -- averaging the EEG
  itself would keep only the evoked response, which the connectivity analysis removes).
* Graph on top: the 71 electrodes, top-k topology (k = 10) restricted to them, edge
  features = z-scored connectivity (SDTF / SPLV / both, as the other models). One
  ``GATv2Conv(200, 16, heads=2, edge_dim=F, add_self_loops=True)`` + ELU, mean pooling,
  dropout 0.4, ``Linear(32, 2)`` (instructions). Channel space only: the instructions' ROI
  pooling (5 ROIs) is the ROI-space variant, not implemented yet (user priority: channels).
* Frozen: LaBraM fixed, GATv2 + head (+ fc_norm, new) trained. Finetuned: 20 frozen warm-
  up epochs, then blocks 10-11 unfrozen; AdamW, LaBraM lr 1e-5, rest 1e-3; early stopping
  on the validation subjects.
* Subject centring (``center``, default on, as the connectivity of all models): the
  patch-pooled LaBraM features (before ``fc_norm``) have each subject's mean subtracted,
  label-free, over all that subject's epochs of both conditions. The mean is computed once
  with the pretrained blocks; in the finetuned variant blocks 10-11 then change slowly
  (lr 1e-5), so the offset is an approximation there. Without it (first run, 2026-11-26),
  subject differences dominated and the frozen GATv2 barely fit the training set.
* Pre-stimulus control (``--set patches='"pre"' --tag pre``): LaBraM is run on the first
  second of each epoch ONLY (-1.5..-0.5 s, entirely before stimulus onset; separate token
  cache ``labram_tokens_l10_pre.npy``). Taking the first output patch of the full-epoch
  forward would not do: attention mixes all patches, so it would contain post-onset
  information. Added after the frozen variant scored 0.87 in the triplet CV: if the
  pre-stimulus second classifies as well, the signal is a recording / session difference,
  not the stimulus response (same logic as the schemes' pre2post controls).
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gnn_data import CACHE, labram_channels

VARIANTS = ("frozen", "finetuned")
CUT = 10                    # blocks [0, CUT) frozen and cached
POST_PATCHES = slice(1, 5)  # patch centres 0, 1, 2, 3 s
PRE_PATCHES = slice(0, 1)   # input patch -1.5..-0.5 s: pre-stimulus control (own cache)
_b = dict(lr=1e-3, weight_decay=1e-3, dropout=0.4, hidden=32, heads=2)
CONFIG = {
    "subject": {"frozen": dict(_b, epochs=100, batch_size=4),
                "finetuned": dict(_b, epochs=200, warmup_epochs=20, lr_backbone=1e-5,
                                  patience=20, batch_size=4)},
    "epoch": {"frozen": dict(_b, epochs=40, batch_size=32),
              "finetuned": dict(_b, epochs=60, warmup_epochs=10, lr_backbone=1e-5,
                                patience=20, batch_size=32)},
}


def supports(measure, level, space):
    if space != "channel":
        return False
    return not (level == "epoch" and measure != "splv")


# --------------------------------------------------------------------------------------
# Token cache
# --------------------------------------------------------------------------------------

def tokens_upto(bb, x, input_chans, upto=CUT):
    """LaBraM ``forward_features`` up to block ``upto``. x: [B, n_ch, n_patch, 200]."""
    B, n, a, _ = x.shape
    h = bb.patch_embed(x)
    h = torch.cat([bb.cls_token.expand(B, -1, -1), h], 1)
    pos = bb.pos_embed[:, input_chans]
    pe = pos[:, 1:].unsqueeze(2).expand(B, -1, a, -1).flatten(1, 2)
    h = h + torch.cat([pos[:, :1].expand(B, -1, -1), pe], 1)
    te = bb.time_embed[:, :a].unsqueeze(1).expand(B, n, -1, -1).flatten(1, 2)
    h = torch.cat([h[:, :1], h[:, 1:] + te], 1)
    for blk in bb.blocks[:upto]:
        h = blk(h, rel_pos_bias=None)
    return h


def build_token_cache(path=None, batch=16, pre=False):
    """Blocks [0, CUT) output for every epoch. ``pre``: input = the first (pre-stimulus)
    1 s patch only, so no post-onset information enters through attention."""
    path = path or f"{CACHE}/labram_tokens_l{CUT}{'_pre' if pre else ''}.npy"
    if os.path.exists(path):
        return path
    from .gnn_labram_a import load_labram
    z = np.load(f"{CACHE}/eeg_labram.npz")
    eeg = z["eeg"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bb = load_labram().to(dev).eval()
    ic = torch.tensor(z["input_chans"], device=dev)
    n, c, t = eeg.shape
    a = 1 if pre else t // 200
    out = np.lib.format.open_memmap(path + ".tmp.npy", mode="w+", dtype=np.float16,
                                    shape=(n, 1 + c * a, bb.embed_dim))
    with torch.no_grad():
        for k in range(0, n, batch):
            x = torch.from_numpy(eeg[k:k + batch]).to(dev).view(-1, c, t // 200, 200)[:, :, :a]
            out[k:k + batch] = tokens_upto(bb, x, ic).float().cpu().numpy().astype(np.float16)
    out.flush()
    del out
    os.replace(path + ".tmp.npy", path)
    return path


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------

class LaBraMB(nn.Module):
    def __init__(self, tokens, n_ch, edge_dim, edges_local, cfg, ep_subject=None):
        super().__init__()
        from torch_geometric.nn import GATv2Conv
        from .gnn_labram_a import load_labram
        bb = load_labram()
        self.blocks = nn.ModuleList(bb.blocks[CUT:])
        self.bnorm, self.fc_norm = bb.norm, bb.fc_norm
        del bb
        self.register_buffer("tokens", tokens, persistent=False)       # [N_ep, T, D] fp16
        self.register_buffer("edges", torch.as_tensor(edges_local), persistent=False)
        self.center = cfg.get("center", True) and ep_subject is not None
        if ep_subject is not None:
            self.register_buffer("ep_subject", torch.as_tensor(ep_subject), persistent=False)
        self.emb_mean = None
        self.n_ch = n_ch
        # pre: the tokens are the pre-stimulus-only forward (one patch per channel)
        self.patches = slice(None) if cfg.get("patches", "post") == "pre" else POST_PATCHES
        D = self.fc_norm.normalized_shape[0]
        self.gat = GATv2Conv(D, cfg["hidden"] // cfg["heads"], heads=cfg["heads"],
                             edge_dim=edge_dim, add_self_loops=True, fill_value="mean")
        self.drop = nn.Dropout(cfg["dropout"])
        self.head = nn.Linear(cfg["hidden"], 2)
        self.stage = "frozen"

    def is_backbone(self, name):
        return name.startswith("blocks.") or name.startswith("bnorm.")

    def set_stage(self, stage):
        self.stage = stage
        for n, p in self.named_parameters():
            p.requires_grad = (not self.is_backbone(n)) or stage in ("finetune", "scratch")

    def frozen_eval(self):
        if self.stage == "frozen":
            self.blocks.eval()

    def checkpoint_keys(self):
        keys = set(self.state_dict())
        if self.stage != "finetune":
            keys = {k for k in keys if not self.is_backbone(k)}
        return keys

    def _pooled(self, ep_idx):
        h = self.tokens[ep_idx].float()
        with torch.autocast("cuda", dtype=torch.float16, enabled=h.is_cuda):
            for blk in self.blocks:
                h = blk(h, rel_pos_bias=None)
        h = self.bnorm(h.float())[:, 1:]
        return h.view(h.shape[0], self.n_ch, -1, h.shape[-1])[:, :, self.patches].mean(2)

    @torch.no_grad()
    def _subject_means(self):
        dev = self.tokens.device
        n_s = int(self.ep_subject.max()) + 1
        D = self.fc_norm.normalized_shape[0]
        acc = torch.zeros(n_s, self.n_ch, D, device=dev)
        for k in range(0, len(self.tokens), 64):
            idx = torch.arange(k, min(k + 64, len(self.tokens)), device=dev)
            acc.index_add_(0, self.ep_subject[idx], self._pooled(idx))
        cnt = torch.bincount(self.ep_subject, minlength=n_s).clamp(min=1).view(-1, 1, 1)
        self.emb_mean = acc / cnt

    def node_features(self, ep_idx):
        h = self._pooled(ep_idx)
        if self.center:
            if self.emb_mean is None or self.emb_mean.device != h.device:
                self._subject_means()
            h = h - self.emb_mean[self.ep_subject[ep_idx]]
        return self.fc_norm(h)                                          # [n_ep, n_ch, D]

    def forward(self, b):
        h = self.node_features(b.ep_idx)
        B = int(b.y.shape[0])
        x = torch.zeros(B, self.n_ch, h.shape[-1], device=h.device, dtype=h.dtype)
        x.index_add_(0, b.seg, h)
        x = x / torch.bincount(b.seg, minlength=B).clamp(min=1).view(-1, 1, 1)
        E = self.edges.shape[1]
        off = (torch.arange(B, device=h.device) * self.n_ch).repeat_interleave(E)
        ei = self.edges.repeat(1, B) + off
        g = F.elu(self.gat(x.reshape(-1, x.shape[-1]), ei, b.edge_attr.reshape(B * E, -1)))
        g = g.view(B, self.n_ch, -1).mean(1)
        return self.head(self.drop(g))


def _setup(fold):
    if getattr(fold, "_lb", None) is not None:
        return fold._lb
    z = np.load(f"{CACHE}/eeg_labram.npz")
    chans, _ = labram_channels()
    assert list(z["channels"]) == chans
    sub = [fold.task.nodes.index(c) for c in chans]
    edges_local, edges_global = fold.sub_topology(sub)
    ea = torch.from_numpy(fold.edge_attr(np.arange(fold.task.n), edges=edges_global))
    t = fold.task
    if getattr(t, "permuted", False):   # groups below pair samples with EEG through y
        raise NotImplementedError("LaBraM-B does not support the label-permutation null")
    if t.level == "subject":
        groups = [np.where((z["subject"] == s) & (z["cond"] == c))[0]
                  for s, c in zip(t.subject, t.y)]
    else:
        assert np.array_equal(z["subject"], t.subject) and np.array_equal(z["cond"], t.y)
        groups = [np.array([i]) for i in range(t.n)]
    tokens = torch.from_numpy(np.load(build_token_cache()))
    fold._lb = dict(edges_local=edges_local, ea=ea, groups=groups, tokens=tokens,
                    n_ch=len(chans), ep_subject=torch.from_numpy(z["subject"].astype(np.int64)))
    return fold._lb


def loader(fold, idx, variant, batch_size, shuffle, seed=0):
    from .gnn_train import TensorBatch, TensorLoader
    s = _setup(fold)
    y = torch.from_numpy(np.asarray(fold.task.y))

    def make(bi):
        eps = [s["groups"][i] for i in bi]
        return TensorBatch(ep_idx=torch.from_numpy(np.concatenate(eps)),
                           seg=torch.from_numpy(np.repeat(np.arange(len(bi)),
                                                          [len(e) for e in eps])),
                           edge_attr=s["ea"][bi], y=y[bi], idx=torch.from_numpy(np.asarray(bi)))
    return TensorLoader(idx, make, batch_size, shuffle, seed)


def build(fold, variant, cfg):
    s = _setup(fold)
    tokens = s["tokens"]
    if cfg.get("patches", "post") == "pre":
        tokens = torch.from_numpy(np.load(build_token_cache(pre=True)))
    return LaBraMB(tokens, s["n_ch"], s["ea"].shape[-1], s["edges_local"], cfg,
                   s["ep_subject"])
