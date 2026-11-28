"""Final batch: BrainGB-style GNN, fully trained on the data (model 3 of point 9).

Construction and decisions
--------------------------
* BrainGB (Cui et al. 2022, IEEE TMI) is a framework of design choices for brain-network
  GNNs, not a pretrained model; "fully trained" = all weights learned here from random
  initialisation. Its recommended choices are followed (written from scratch, dense):
  - node features = connection profile (BrainGB's best node-feature choice): for node i the
    row (i -> all) and the column (all -> i) of the connectivity tensor, all measures and
    bands, concatenated (2 x n x M x F values) -> linear -> 64;
  - message passing = "node-edge concat" messages ``m_ij = MLP([h_i, h_j, e_ij])``, mean
    over the sources of each target, residual + LayerNorm; 2 layers, hidden 64;
  - readout = concat pooling (all node embeddings flattened) -> MLP -> one logit.
* Input: a static connectivity tensor [n, n, M x F]. Dynamic cases (a, b) are averaged over
  time first (point 8: the time-as-edge-feature variant is defined only for GAT /
  HeteroGAT; BrainGB has one variant per case). No EEG node signal (BrainGB works on the
  network only).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .final_nn import mlp


class BrainGBModel(nn.Module):
    def __init__(self, n_nodes, d_edge_in, mask, cfg):
        super().__init__()
        d = cfg["hidden"]
        self.inp = nn.Sequential(nn.Linear(2 * n_nodes * d_edge_in, d), nn.GELU(),
                                 nn.Dropout(cfg["dropout"]))
        self.edge = mlp(d_edge_in, d, d, cfg["dropout"])
        self.msg = nn.ModuleList(mlp(3 * d, d, d, cfg["dropout"]) for _ in range(cfg["layers"]))
        self.norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(cfg["layers"]))
        self.head = nn.Sequential(nn.Dropout(cfg["dropout"]), mlp(n_nodes * d, d, 1,
                                                                   cfg["dropout"]))
        self.register_buffer("mask", torch.as_tensor(mask, dtype=torch.bool))

    def forward(self, b):
        x = b["edge"]                                             # [B, n, n, D] (src, tgt)
        B, n, _, D = x.shape
        prof = torch.cat([x.reshape(B, n, n * D), x.transpose(1, 2).reshape(B, n, n * D)], -1)
        h = self.inp(prof)
        e = self.edge(x)
        w = self.mask.to(h.dtype)[None, :, :, None]
        deg = self.mask.sum(0).clamp_min(1).to(h.dtype)[None, :, None]
        for msg, norm in zip(self.msg, self.norm):
            m = msg(torch.cat([h[:, :, None].expand(B, n, n, -1),
                               h[:, None].expand(B, n, n, -1), e], -1))  # m_{i->j}
            h = norm(h + (m * w).sum(1) / deg)
        return self.head(h.reshape(B, -1))
