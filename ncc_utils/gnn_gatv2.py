"""Model 1 — GATv2-Scratch (itfw vs spfw, held-out subjects).

Construction and decisions
--------------------------
* Graph per sample (``gnn_data.Fold``): nodes = the 129 electrodes (channel space) or the 5
  ROIS10 regions (ROI space); edges = fixed top-k topology from the training subjects'
  mean connectivity (k = 10 per node for channels, 3 for ROIs, as the instructions);
  edge features = z-scored band values of the sample on those edges (SDTF: 4 bands, SPLV:
  4 bands at subject level / 5 at epoch level; SDTF+SPLV: both, concatenated = early
  fusion over the union of the two topologies).
* Node input = learnable identity embedding ``nn.Embedding(n_nodes, 32)`` (instructions)
  concatenated with the node's mean normalised connectivity per band (out- and in-
  strength for SDTF). DEVIATION: the instructions use the embedding only. With a fixed
  topology and identical node inputs for every sample, the sample enters GATv2 only through
  the attention logits (PyG ``GATv2Conv`` uses ``edge_attr`` in the attention, not in the
  messages), so the strength features give the messages sample-specific content too.
* Two ``GATv2Conv(in, 16, heads=2, edge_dim=F)`` layers (ELU between), mean pooling over
  nodes, dropout 0.4, ``Linear(32, 2)`` (instructions).
* DEVIATION: ``add_self_loops=True`` (self-loop edge features = mean of the incoming ones,
  PyG ``fill_value="mean"``). With the instructions' ``False`` and a top-k directed
  topology, a node without incoming edges would lose its own features at every layer
  (common with 129 channels).
* Training: Adam lr 1e-3, weight decay 1e-3, cross-entropy, full batch at subject level.
  Trained on train + val (11 subjects) for a fixed number of epochs: the instructions'
  early stopping needs a validation set, which the scratch protocol merges into training.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = ("scratch",)
CONFIG = {
    "subject": {"scratch": dict(epochs=150, batch_size=32, lr=1e-3, weight_decay=1e-3,
                                hidden=32, heads=2, dropout=0.4)},
    "epoch": {"scratch": dict(epochs=60, batch_size=32, lr=1e-3, weight_decay=1e-3,
                              hidden=32, heads=2, dropout=0.4)},
}


def supports(measure, level, space):
    return not (level == "epoch" and space == "channel" and measure != "splv")


class GATv2Net(nn.Module):
    def __init__(self, n_nodes, node_in, edge_dim, hidden=32, heads=2, dropout=0.4):
        super().__init__()
        from torch_geometric.nn import GATv2Conv
        self.emb = nn.Embedding(n_nodes, hidden)
        self.conv1 = GATv2Conv(hidden + node_in, hidden // heads, heads=heads,
                               edge_dim=edge_dim, add_self_loops=True, fill_value="mean")
        self.conv2 = GATv2Conv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim,
                               add_self_loops=True, fill_value="mean")
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 2)

    def set_stage(self, stage):
        for p in self.parameters():
            p.requires_grad = True

    def is_backbone(self, name):
        return False

    def forward(self, b):
        from torch_geometric.nn import global_mean_pool
        h = torch.cat([self.emb(b.node_id), b.x], -1)
        h = F.elu(self.conv1(h, b.edge_index, b.edge_attr))
        h = self.conv2(h, b.edge_index, b.edge_attr)
        return self.head(self.drop(global_mean_pool(h, b.batch)))


def _graphs(fold):
    """One PyG ``Data`` per sample (cached on the fold)."""
    if getattr(fold, "_gat_graphs", None) is None:
        from torch_geometric.data import Data
        allidx = np.arange(fold.task.n)
        ea = torch.from_numpy(fold.edge_attr(allidx))
        xs = torch.from_numpy(fold.node_strength(allidx))
        ei = torch.from_numpy(fold.edges)
        nid = torch.arange(len(fold.task.nodes))
        fold._gat_graphs = [Data(x=xs[i], edge_index=ei, edge_attr=ea[i], node_id=nid,
                                 y=torch.tensor([int(fold.task.y[i])]),
                                 idx=torch.tensor([i])) for i in allidx]
    return fold._gat_graphs


def loader(fold, idx, variant, batch_size, shuffle, seed=0):
    from torch_geometric.loader import DataLoader
    g = _graphs(fold)
    gen = torch.Generator().manual_seed(seed)
    return DataLoader([g[i] for i in idx], batch_size=batch_size, shuffle=shuffle,
                      generator=gen if shuffle else None)


def build(fold, variant, cfg):
    g = _graphs(fold)[0]
    return GATv2Net(len(fold.task.nodes), g.x.shape[1], g.edge_attr.shape[1],
                    cfg["hidden"], cfg["heads"], cfg["dropout"])
