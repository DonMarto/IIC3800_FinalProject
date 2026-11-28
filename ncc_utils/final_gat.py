"""Final batch: GATv2 trained from scratch (models 4 and 5 of point 9).

Construction and decisions
--------------------------
* One graph per epoch: nodes = the 50 ROI channels (or the channels of a restriction),
  directed edges = every ordered pair of distinct nodes (no self-loops; dense graph, so no
  data-driven top-k topology is needed and every model sees the same edge set). The
  graph of a restriction keeps only its allowed edges (``final_data.restriction_nodes``).
* Node features: the node's raw single-epoch EEG over the time span of the case (250 Hz,
  ``final_nn.EEGEncoder``, a shared 1-D CNN) + a learned node-identity embedding.
* Edge features (point 9): for edge i -> j the connectivity values ``X[t, i, j, m, f]``
  (z-scored): model 4 (``avg``) gets the time-averaged vector ``[M x F]``; model 5
  (``full``) gets the whole ``[T x M x F]`` matrix (flattened). Both pass through the same
  edge MLP to 64 features. Static cases (c-f) have T = 1, so 4 and 5 coincide (``static``).
  PLV is symmetric: edge i -> j and j -> i carry the same PLV values.
* Layer: dense GATv2 (Brody et al. 2022), 4 heads, edge features in the attention score
  ``a' LeakyReLU(W_s h_i + W_t h_j + W_e e_ij)`` (softmax over the sources of each target)
  AND in the message ``W_v h_i + W_ev e_ij`` (otherwise connectivity would only re-weight
  EEG messages); residual + LayerNorm + feed-forward. 2 layers, hidden 64, dropout 0.3.
* Readout: mean and max over nodes -> MLP -> one logit (sigmoid = p = P(second condition)).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .final_nn import EEGEncoder, mlp


class DenseGATv2Layer(nn.Module):
    def __init__(self, d, d_e, heads=4, dropout=0.3):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ws, self.wt = nn.Linear(d, d), nn.Linear(d, d, bias=False)
        self.we = nn.Linear(d_e, d, bias=False)
        self.att = nn.Parameter(torch.randn(heads, self.dh) / math.sqrt(self.dh))
        self.wv, self.wev = nn.Linear(d, d), nn.Linear(d_e, d, bias=False)
        self.out = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = mlp(d, 2 * d, d, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, mask):
        """h [B, n, d]; e [B, n, n, d_e] (source, target); mask [n, n] allowed edges."""
        B, n, d = h.shape
        s = F.leaky_relu(self.ws(h)[:, :, None] + self.wt(h)[:, None] + self.we(e), 0.2)
        logit = (s.view(B, n, n, self.h, self.dh) * self.att).sum(-1)       # [B, s, t, H]
        logit = logit.masked_fill(~mask[None, :, :, None], float("-inf"))
        alpha = torch.nan_to_num(torch.softmax(logit.float(), dim=1), nan=0.0)
        v = (self.wv(h)[:, :, None] + self.wev(e)).view(B, n, n, self.h, self.dh)
        m = (self.drop(alpha).to(v.dtype)[..., None] * v).sum(1).reshape(B, n, d)
        h = self.n1(h + self.drop(self.out(m)))
        return self.n2(h + self.drop(self.ff(h))), alpha


class GATModel(nn.Module):
    def __init__(self, n_nodes, d_edge_in, mask, cfg):
        super().__init__()
        d = cfg["hidden"]
        self.eeg = EEGEncoder(d)
        self.node_emb = nn.Parameter(torch.zeros(n_nodes, d))
        self.edge = mlp(d_edge_in, d, d, cfg["dropout"])
        self.layers = nn.ModuleList(DenseGATv2Layer(d, d, cfg["heads"], cfg["dropout"])
                                    for _ in range(cfg["layers"]))
        self.head = mlp(2 * d, d, 1, cfg["dropout"])
        self.register_buffer("mask", torch.as_tensor(mask, dtype=torch.bool))

    def forward(self, b):
        h = self.eeg(b["eeg"]) + self.node_emb
        e = self.edge(b["edge"])
        for layer in self.layers:
            h, _ = layer(h, e, self.mask)
        return self.head(torch.cat([h.mean(1), h.amax(1)], -1))
