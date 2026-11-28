"""Final batch: LaBraM on raw EEG, frozen and finetuned (models 1 and 2 of point 9).

Construction and decisions
--------------------------
* Backbone: official LaBraM-Base checkpoint (Jiang et al. 2024, ICLR; ``external/LaBraM/
  checkpoints/labram-base.pth``, student encoder weights), 12 transformer blocks, 200-d.
* Channels: all 50 ROI channels. 34 have an established name in LaBraM's vocabulary; the
  other 16 (LF 2, RF 2, LT 3, RT 3, CP 6) get the nearest unused vocabulary name by position
  (user's instruction at checkpoint 1; ``final_data.labram_channel_map``, distances saved
  in ``data/labram_channel_map.csv``).
* Band: the EEG is band-passed 1-40 Hz (the band range of the data considerations).
* Signal: 200 Hz, units of 100 uV (LaBraM's convention), patches of 1 s (200 samples).
  Raw EEG has no connectivity measure, so LaBraM rows are the same for PLV / DTF / both.
  LaBraM takes the full EEG of three spans (user, checkpoint 1: the time-case construction
  is for the connectivity models only): all = case c, [-1, 3.5) s (5 patches, the last
  right-aligned at 2.5-3.5 s); post = case d, [0, 3.5) s (4 patches, last 2.5-3.5 s);
  pre = case e, [-1, 0) s (1 patch).
* Frozen: embedding = mean of the final patch tokens (LaBraM's ``fc_norm`` pooling), computed
  once for all 2702 epochs and cached; classifier = the same L2 logistic regression as the
  direct models (``final_lr.fit_predict``) on the subject-centred (mean over all 6
  conditions of the subject, label-free), z-scored embeddings. Deterministic -> one run.
* Finetuned: backbone + linear head (one logit), all weights trained; LaBraM's finetuning
  recipe scaled down: AdamW, base lr 5e-4 with layer-wise decay 0.65 (head 5e-4, block 12
  x 0.65, ..., patch embedding x 0.65^13), weight decay 0.05, drop-path 0.1, batch 32, at
  most 30 epochs, early stopping on validation (patience 8), seeds 0-2. No centring
  (end-to-end on raw EEG).
"""

from __future__ import annotations

import os
import sys
import time as _time
import warnings

import numpy as np
import torch
import torch.nn as nn

from .final_data import DATA, LABRAM_PATCHES, labram_channels, replace_retry

LABRAM_DIR = "D:/Universidad/2026_2/neuroia/external/LaBraM"
FT_CFG = dict(lr=5e-4, layer_decay=0.65, weight_decay=0.05, drop_path=0.1, batch=32,
              max_epochs=30, patience=8, clip=1.0)


def load_backbone(drop_path=0.0):
    if LABRAM_DIR not in sys.path:
        sys.path.insert(0, LABRAM_DIR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import modeling_finetune
    model = modeling_finetune.labram_base_patch200_200(
        pretrained=False, num_classes=0, init_values=0.1, drop_path_rate=drop_path,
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
    model.load_report = dict(missing=list(missing), unexpected=list(unexpected))
    return model


def patches(eeg, case):
    """``[B, 50, 900]`` (torch) -> ``[B, 50, P, 200]`` for a time case."""
    st = torch.as_tensor(LABRAM_PATCHES[case], device=eeg.device)
    idx = st[:, None] + torch.arange(200, device=eeg.device)[None]
    return eeg[:, :, idx]


class LaBraMClassifier(nn.Module):
    def __init__(self, case, drop_path=0.1):
        super().__init__()
        self.backbone = load_backbone(drop_path)
        self.case = case
        self.register_buffer("input_chans", torch.as_tensor(labram_channels()[1]))
        self.head = nn.Linear(200, 1)

    def forward(self, b):
        z = self.backbone.forward_features(patches(b["eeg"], self.case),
                                           input_chans=self.input_chans)
        return self.head(z)

    def param_groups(self, cfg):
        n_layers = len(self.backbone.blocks)
        groups = []
        for name, p in self.named_parameters():
            if name.startswith("head."):
                scale = 1.0
            elif name.startswith("backbone.blocks."):
                i = int(name.split(".")[2])
                scale = cfg["layer_decay"] ** (n_layers - i)
            elif name.startswith("backbone.norm") or name.startswith("backbone.fc_norm"):
                scale = 1.0
            else:                                           # patch / pos / time embeddings
                scale = cfg["layer_decay"] ** (n_layers + 1)
            wd = 0.0 if (p.ndim == 1 or "embed" in name or "token" in name) else cfg["weight_decay"]
            groups.append(dict(params=[p], lr=cfg["lr"] * scale, weight_decay=wd))
        return groups


def embeddings(case, device="cuda", batch=64):
    """Frozen LaBraM embeddings of all epochs (index order) -> float32 [N, 200], cached."""
    path = f"{DATA}/labram_emb_{case}.npy"
    if os.path.exists(path):
        return np.load(path)
    from .final_data import index, load_eeg200
    rows = index()
    X = load_eeg200(rows)
    model = load_backbone().to(device).eval()
    chans = torch.as_tensor(labram_channels()[1], device=device)
    out = []
    t0 = _time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.as_tensor(X[i:i + batch], device=device)
            out.append(model.forward_features(patches(x, case), input_chans=chans).float().cpu())
    E = torch.cat(out).numpy()
    tmp = path[:-4] + f".tmp{os.getpid()}.npy"
    np.save(tmp, E)
    replace_retry(tmp, path)
    print(f"labram embeddings {case}: {E.shape} in {_time.perf_counter() - t0:.0f} s",
          flush=True)
    return E
