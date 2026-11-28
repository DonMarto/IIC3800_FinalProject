"""Models 6 & 7 — BrainGB-Frozen / BrainGB-Finetuned (itfw vs spfw, held-out subjects).

Construction and decisions
--------------------------
* Code: the official BrainGB GCN (``BrainGB/src/models/gcn.py``, Apache-2.0, cloned to
  ``D:/Universidad/2026_2/neuroia/external/BrainGB``), imported directly from its file
  (the package ``__init__`` also imports ``gat.py``, which needs ``torch_sparse`` and an old
  PyG ``GATConv`` API, so it is skipped). Repository defaults: GCN, ``gcn_mp_type =
  "weighted_sum"``, ``pooling = "concat"`` (8 features per node, concatenated), 2 GNN
  layers, ``hidden_dim = 360``; their classifier MLP ``fcn`` (-> 256 -> 32 -> 2) is the head.
* NO PRETRAINED WEIGHTS EXIST: BrainGB is a benchmark framework that ships architectures
  and training scripts, not checkpoints (no weight files or download links in the repo).
  Following the instructions' fallback, the backbone is RANDOMLY INITIALISED and the
  variants are labelled "random init": Frozen = random GCN features + trained head (a
  random-feature / linear-probe baseline); Finetuned = whole network trained (backbone lr
  5e-5, head lr 1e-3, AdamW, early stopping on the validation subjects). A meaningful
  "pretrained" source would be in-domain pretraining on the other conditions (itbw, spbw,
  jafw, jabw) of the training subjects; not done yet (see notes).
* Input (BrainGB's "connection profile" node features): node i = its z-scored connectivity
  row (SPLV) or row + column (SDTF: outgoing and incoming) over all nodes and bands;
  SDTF+SPLV = both concatenated. Edge weight (BrainGB uses one scalar per edge): the raw,
  non-negative connectivity of the edge averaged over bands (and over the two measures for
  SDTF+SPLV); the GCN normalises it with self loops. Topology: the shared top-k graph.
* Static graph: subject level = the post-onset mean (as the instructions / user request);
  epoch level = post-onset mean of each epoch. A dynamic BrainGB (shared GCN per window +
  temporal pooling) is a possible extension, not implemented.
"""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from .gnn_data import EXTERNAL

VARIANTS = ("frozen", "finetuned")
_base = dict(batch_size=16, lr=1e-3, weight_decay=1e-4, hidden_dim=360, n_GNN_layers=2,
             pooling="concat", gcn_mp_type="weighted_sum", edge_emb_dim=256, bucket_sz=0.05)
CONFIG = {
    "subject": {"frozen": dict(_base, epochs=100),
                "finetuned": dict(_base, epochs=200, warmup_epochs=0, lr_backbone=5e-5,
                                  patience=20)},
    "epoch": {"frozen": dict(_base, epochs=40, batch_size=32),
              "finetuned": dict(_base, epochs=80, warmup_epochs=0, lr_backbone=5e-5,
                                patience=20, batch_size=32)},
}


def supports(measure, level, space):
    return not (level == "epoch" and space == "channel" and measure != "splv")


def _gcn_module():
    import sys
    if "braingb_gcn" in sys.modules:
        return sys.modules["braingb_gcn"]
    spec = importlib.util.spec_from_file_location(
        "braingb_gcn", f"{EXTERNAL}/BrainGB/src/models/gcn.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["braingb_gcn"] = mod          # PyG's inspector looks the module up by name
    spec.loader.exec_module(mod)
    return mod


class BrainGBNet(nn.Module):
    def __init__(self, n_nodes, in_dim, cfg):
        super().__init__()
        args = SimpleNamespace(**{k: cfg[k] for k in ("pooling", "hidden_dim", "n_GNN_layers",
                                                     "edge_emb_dim", "gcn_mp_type", "bucket_sz")})
        self.gnn = _gcn_module().GCN(in_dim, args, n_nodes, num_classes=2)
        self.stage = "scratch"

    def is_backbone(self, name):
        return ".convs." in f".{name}"

    def set_stage(self, stage):
        self.stage = stage
        for n, p in self.named_parameters():
            p.requires_grad = not (stage == "frozen" and self.is_backbone(n))

    def frozen_eval(self):
        if self.stage == "frozen":
            self.gnn.convs.eval()

    def forward(self, b):
        return self.gnn(b.x, b.edge_index, b.edge_attr, b.batch)


def _graphs(fold):
    if getattr(fold, "_bgb_graphs", None) is None:
        from torch_geometric.data import Data
        allidx = np.arange(fold.task.n)
        x = torch.from_numpy(fold.node_profiles(allidx))
        w = torch.from_numpy(fold.edge_attr(allidx, z=False).mean(-1).astype(np.float32))
        ei = torch.from_numpy(fold.edges)
        fold._bgb_graphs = [Data(x=x[i], edge_index=ei, edge_attr=w[i],
                                 y=torch.tensor([int(fold.task.y[i])]), idx=torch.tensor([i]))
                            for i in allidx]
    return fold._bgb_graphs


def loader(fold, idx, variant, batch_size, shuffle, seed=0):
    from torch_geometric.loader import DataLoader
    g = _graphs(fold)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader([g[i] for i in idx], batch_size=batch_size, shuffle=shuffle,
                      generator=gen if shuffle else None, drop_last=False)


def build(fold, variant, cfg):
    g = _graphs(fold)[0]
    return BrainGBNet(len(fold.task.nodes), g.x.shape[1], cfg)
