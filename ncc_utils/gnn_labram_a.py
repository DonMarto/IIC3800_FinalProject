"""Models 2 & 3 — LaBraM-A-Frozen / LaBraM-A-Finetuned (connectivity input).

Construction and decisions
--------------------------
* Backbone: LaBraM-Base (``labram_base_patch200_200``: 12 blocks, dim 200, 10 heads,
  layer scale 0.1) from the official repo (MIT licence, cloned to
  ``D:/Universidad/2026_2/neuroia/external/LaBraM``), pretrained weights
  ``checkpoints/labram-base.pth`` (the ``student.`` encoder of the pretraining checkpoint,
  loaded as in ``run_class_finetuning.py``). Classification head and ``fc_norm`` are new.
* Option A = replace LaBraM's EEG patch embedding (``TemporalConv``) by a linear projection
  of connectivity. DEVIATION from the instructions' sketch (one token = all edges
  flattened): one token PER ELECTRODE, as LaBraM's own tokens are electrode patches. Token
  of electrode i = ``Linear`` of its connection profile (z-scored row over all 129
  electrodes and bands; SDTF row + column; SDTF+SPLV concatenated), plus LaBraM's
  pretrained spatial embedding of that electrode and its first temporal embedding, after
  the cls token -- i.e. the exact input format the transformer was pretrained on, with
  one "patch" per electrode. A single token would make self-attention trivial (attention
  over one element), so the pretrained blocks would act as a plain MLP.
* Electrodes: only the 71 whose 10-10 / 10-05 name is in LaBraM's channel vocabulary
  (exact match) get a token (LaBraM has no spatial embedding for the other 58); their
  profiles still span all 129 electrodes. ROI space: one token per ROI, spatial embedding
  = mean of the embeddings of the ROI's vocabulary electrodes.
* Frozen: backbone (incl. embeddings) frozen; trained = input projection, ``fc_norm``,
  dropout + linear head. Finetuned: 20 frozen warm-up epochs, then the last two blocks
  (10, 11) unfrozen too; AdamW, backbone lr 1e-5, rest 1e-3, early stopping on the two
  validation subjects (patience 20).
* Readout: LaBraM's own (mean of the output tokens -> ``fc_norm``), then dropout 0.3 and
  ``Linear(200, 2)``.
"""

from __future__ import annotations

import sys

import numpy as np
import torch
import torch.nn as nn

from .gnn_data import EXTERNAL, labram_channels

VARIANTS = ("frozen", "finetuned")
LABRAM_DIR = f"{EXTERNAL}/LaBraM"
UNFREEZE = (10, 11)
_b = dict(lr=1e-3, weight_decay=1e-3, dropout=0.3)
CONFIG = {
    "subject": {"frozen": dict(_b, epochs=100, batch_size=32),
                "finetuned": dict(_b, epochs=200, warmup_epochs=20, lr_backbone=1e-5,
                                  patience=20, batch_size=32)},
    "epoch": {"frozen": dict(_b, epochs=40, batch_size=32),
              "finetuned": dict(_b, epochs=60, warmup_epochs=10, lr_backbone=1e-5,
                                patience=20, batch_size=32)},
}


def supports(measure, level, space):
    return not (level == "epoch" and space == "channel" and measure != "splv")


def load_labram(verbose=True):
    """LaBraM-Base with the pretrained encoder weights (no classification head)."""
    if LABRAM_DIR not in sys.path:
        sys.path.insert(0, LABRAM_DIR)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import modeling_finetune
    model = modeling_finetune.labram_base_patch200_200(
        pretrained=False, num_classes=0, init_values=0.1, drop_path_rate=0.0,
        use_mean_pooling=True)
    ck = torch.load(f"{LABRAM_DIR}/checkpoints/labram-base.pth", map_location="cpu",
                    weights_only=False)
    for key in ("model", "module"):
        if key in ck:
            ck = ck[key]
            break
    sd = {k[8:]: v for k, v in ck.items() if k.startswith("student.")} or ck
    sd = {k: v for k, v in sd.items() if "relative_position_index" not in k
          and not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if verbose:
        print(f"LaBraM loaded: {len(sd)} tensors; missing {missing}; "
              f"unexpected {unexpected[:6]}{'...' if len(unexpected) > 6 else ''}")
    model.load_report = dict(missing=list(missing), unexpected=list(unexpected))
    return model


def labram_pos(backbone, nodes):
    """Spatial embeddings ``[1 + n_tokens, D]`` (cls first) and the node indices used.

    Channel space: the vocabulary electrodes. ROI space: per ROI the mean embedding of its
    vocabulary electrodes (``epochwise.ROIS10``)."""
    chans, input_chans = labram_channels()
    pe = backbone.pos_embed[0]                                    # [129, D] (0 = cls)
    if len(nodes) > 20:
        node_idx = [nodes.index(c) for c in chans]
        return pe[input_chans], node_idx
    from .epochwise import ROIS10
    lookup = dict(zip(chans, input_chans[1:]))
    rows = [pe[0]] + [pe[[lookup[c] for c in ROIS10[r] if c in lookup]].mean(0) for r in nodes]
    return torch.stack(rows), list(range(len(nodes)))


class LaBraMA(nn.Module):
    def __init__(self, in_dim, nodes, dropout=0.3):
        super().__init__()
        self.backbone = load_labram()
        D = self.backbone.embed_dim
        pos, node_idx = labram_pos(self.backbone, nodes)
        self.register_buffer("node_idx", torch.tensor(node_idx), persistent=False)
        self.pos_from_backbone = len(nodes) > 20
        if self.pos_from_backbone:
            _, ic = labram_channels()
            self.register_buffer("input_chans", torch.tensor(ic), persistent=False)
        else:
            self.register_buffer("roi_pos", pos.detach().clone())  # fixed (mean of pretrained)
        self.input_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, D))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(D, 2)
        self.stage = "frozen"

    def is_backbone(self, name):
        return name.startswith("backbone.") and not name.startswith("backbone.fc_norm")

    def set_stage(self, stage):
        self.stage = stage
        for n, p in self.named_parameters():
            if not self.is_backbone(n):
                p.requires_grad = True
            elif stage == "finetune":
                p.requires_grad = any(n.startswith(f"backbone.blocks.{i}.") for i in UNFREEZE)
            else:
                p.requires_grad = stage == "scratch"

    def frozen_eval(self):
        self.backbone.eval()

    def checkpoint_keys(self):
        trained = {n for n, p in self.named_parameters() if p.requires_grad}
        trained |= {f"backbone.blocks.{i}." for i in UNFREEZE} if self.stage == "finetune" else set()
        return {k for k in self.state_dict() if not self.is_backbone(k)
                or any(k.startswith(t) for t in trained)}

    def forward(self, b):
        bb = self.backbone
        x = self.input_proj(b.x[:, self.node_idx])                 # [B, n_tok, D]
        B = x.shape[0]
        pos = bb.pos_embed[0, self.input_chans] if self.pos_from_backbone else self.roi_pos
        x = torch.cat([bb.cls_token.expand(B, -1, -1), x], 1) + pos.unsqueeze(0)
        x = torch.cat([x[:, :1], x[:, 1:] + bb.time_embed[:, :1]], 1)
        for blk in bb.blocks:
            x = blk(x, rel_pos_bias=None)
        x = bb.norm(x)
        return self.head(self.drop(bb.fc_norm(x[:, 1:].mean(1))))


def loader(fold, idx, variant, batch_size, shuffle, seed=0):
    from .gnn_train import TensorBatch, TensorLoader
    if getattr(fold, "_la_x", None) is None:
        fold._la_x = torch.from_numpy(fold.node_profiles(np.arange(fold.task.n)))
    X, y = fold._la_x, torch.from_numpy(np.asarray(fold.task.y))

    def make(bi):
        bi = torch.from_numpy(np.asarray(bi))
        return TensorBatch(x=X[bi], y=y[bi], idx=bi)
    return TensorLoader(idx, make, batch_size, shuffle, seed)


def build(fold, variant, cfg):
    in_dim = fold.node_profiles(fold.itr[:1]).shape[-1]
    return LaBraMA(in_dim, list(fold.task.nodes), cfg["dropout"])
