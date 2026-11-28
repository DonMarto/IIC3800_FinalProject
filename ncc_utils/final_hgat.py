"""Final batch: heterogeneous GAT (models 6 and 7 of point 9).

Construction and decisions
--------------------------
* Same graph, node features (EEG CNN + node embedding) and edge features as
  ``final_gat`` (``avg`` = time-averaged edge vector, ``full`` = the whole [T x M x F]
  matrix), so the only difference with models 4 / 5 is the heterogeneity.
* Node types = the 5 ROIs (LF, RF, LT, RT, CP). Edge types = (source ROI, target ROI):
  25 relations, 5 intra-ROI and 20 inter-ROI (directed, so LF->LT and LT->LF differ).
* Answer to "2 or 25 relations?": the heterogeneous-graph literature defines a relation
  per (source type, edge type, target type) triplet (R-GCN, Schlichtkrull et al. 2018;
  HGT, Hu et al. 2020), i.e. 25 here. Intra vs inter does not need its own level: it is a
  property of the 25 (the 5 diagonal ones). The "two levels" intuition corresponds to
  HAN (Wang et al. 2019): node-level attention inside each relation, then a
  relation-level (semantic) attention that weighs the relations against each other. That
  is the design used:
    1. type-specific projections (as HGT): keys / values with the matrix of the source's
       ROI, queries with the target's ROI;
    2. node-level attention per relation: score ``a_r' LeakyReLU(K_i + Q_j + W_e e_ij +
       b_r)`` with a relation-specific attention vector ``a_r`` and bias ``b_r`` (25 each),
       softmax over the sources of ONE relation (the 10 channels of the source ROI) ->
       one message per (target node, source ROI), message ``V_i + W_ev e_ij``;
    3. relation-level attention (HAN): for each target node, a softmax over its incoming
       relations (5 source ROIs) of ``q' tanh(W m_r)`` -> weighted sum.
  The relation-level weights (averaged over test epochs and over the nodes of each target
  ROI) give a 5 x 5 "relation importance" matrix per run (``relation_attention``), which
  directly shows whether e.g. LF -> LT matters more than CP -> RT.
* Parameters are shared across relations except the ones above (25 small vectors), to
  keep the model trainable with ~500 training graphs.
* Readout: mean over the nodes of each ROI -> concatenation of the 5 ROI vectors (zeros
  for ROIs absent from a restricted graph) -> MLP -> one logit.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .final_nn import EEGEncoder, mlp

N_TYPES = 5
BLOCK = 10      # channels per ROI (ROI-major node order)


class DenseHeteroGATLayer(nn.Module):
    def __init__(self, d, d_e, heads=4, dropout=0.3):
        super().__init__()
        self.h, self.dh = heads, d // heads
        init = lambda: nn.Parameter(torch.randn(N_TYPES, d, d) / math.sqrt(d))
        self.wk, self.wq, self.wv = init(), init(), init()
        self.we = nn.Linear(d_e, d, bias=False)
        self.wev = nn.Linear(d_e, d, bias=False)
        self.att = nn.Parameter(torch.randn(N_TYPES, N_TYPES, heads, self.dh)
                                / math.sqrt(self.dh))
        self.rel_bias = nn.Parameter(torch.zeros(N_TYPES, N_TYPES, d))
        self.sem_w = nn.Linear(d, d)
        self.sem_q = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.out = nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ff = mlp(d, 2 * d, d, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, e, mask, types):
        """h [B, n, d]; e [B, n, n, d_e]; mask [n, n]; types [n] (ROI index, blocks of 10)."""
        B, n, d = h.shape
        R = n // BLOCK
        K = torch.einsum("bnd,nde->bne", h, self.wk[types])
        Q = torch.einsum("bnd,nde->bne", h, self.wq[types])
        V = torch.einsum("bnd,nde->bne", h, self.wv[types])
        rb = self.rel_bias[types][:, types]                                  # [n, n, d]
        s = F.leaky_relu(K[:, :, None] + Q[:, None] + self.we(e) + rb, 0.2)
        a = self.att[types][:, types]                                        # [n, n, H, dh]
        logit = (s.view(B, n, n, self.h, self.dh) * a).sum(-1)              # [B, s, t, H]
        logit = logit.masked_fill(~mask[None, :, :, None], float("-inf"))
        logit = logit.float().view(B, R, BLOCK, n, self.h)
        alpha = torch.nan_to_num(torch.softmax(logit, dim=2), nan=0.0)     # per relation
        v = (V[:, :, None] + self.wev(e)).view(B, R, BLOCK, n, self.h, self.dh)
        m_rel = (self.drop(alpha).to(v.dtype)[..., None] * v).sum(2)       # [B, R, n, H, dh]
        m_rel = m_rel.reshape(B, R, n, d)
        present = mask.view(R, BLOCK, n).any(1)                              # [R, n]
        score = (torch.tanh(self.sem_w(m_rel)) * self.sem_q).sum(-1).float()  # [B, R, n]
        score = score.masked_fill(~present[None], float("-inf"))
        beta = torch.nan_to_num(torch.softmax(score, dim=1), nan=0.0)
        m = (beta.to(m_rel.dtype)[..., None] * m_rel).sum(1)               # [B, n, d]
        h = self.n1(h + self.drop(self.out(m)))
        return self.n2(h + self.drop(self.ff(h))), beta


class HGATModel(nn.Module):
    def __init__(self, n_nodes, d_edge_in, mask, types, cfg):
        super().__init__()
        d = cfg["hidden"]
        self.eeg = EEGEncoder(d)
        self.node_emb = nn.Parameter(torch.zeros(n_nodes, d))
        self.edge = mlp(d_edge_in, d, d, cfg["dropout"])
        self.layers = nn.ModuleList(DenseHeteroGATLayer(d, d, cfg["heads"], cfg["dropout"])
                                    for _ in range(cfg["layers"]))
        self.head = mlp(N_TYPES * d, d, 1, cfg["dropout"])
        self.register_buffer("mask", torch.as_tensor(mask, dtype=torch.bool))
        self.register_buffer("types", torch.as_tensor(np.asarray(types), dtype=torch.long))
        self.present = sorted(set(int(t) for t in types))
        self.last_beta = None

    def forward(self, b):
        h = self.eeg(b["eeg"]) + self.node_emb
        e = self.edge(b["edge"])
        for layer in self.layers:
            h, beta = layer(h, e, self.mask, self.types)
        self.last_beta = beta.detach()
        B, n, d = h.shape
        pooled = h.view(B, n // BLOCK, BLOCK, d).mean(2)                     # [B, R, d]
        full = h.new_zeros(B, N_TYPES, d)
        full[:, self.present] = pooled
        return self.head(full.reshape(B, -1))

    def relation_matrix(self, beta_sum, count):
        """5 x 5 (source ROI, target ROI) mean relation weight from accumulated beta."""
        return (beta_sum / max(count, 1)).tolist()
