# GNN Classification — Instructions for Claude Code

## Overview

This file defines the implementation pipeline for 7 graph neural network models that classify EEG connectivity patterns. The task is **within-subject decoding**: Italian forward (itfw) vs. Spanish forward (spfw), using precomputed SDTF and SPLV tensors as input, and also raw EEG for LaBraM-B variants.

The 7 models are:
1. **GATv2-Scratch** — GATv2 trained from scratch on this data
2. **LaBraM-A-Frozen** — LaBraM with connectivity input (Option A: replace input projection); backbone frozen
3. **LaBraM-A-Finetuned** — LaBraM with connectivity input (Option A); backbone finetuned
4. **LaBraM-B-Frozen** — LaBraM with raw EEG input (Option B: native input path); backbone frozen
5. **LaBraM-B-Finetuned** — LaBraM with raw EEG input (Option B); backbone finetuned
6. **BrainGB-Frozen** — BrainGB pretrained backbone, frozen; only classification head trained
7. **BrainGB-Finetuned** — BrainGB pretrained backbone, finetuned on this data

Each model is trained and evaluated on three connectivity inputs:
- SDTF only
- SPLV only
- SDTF + SPLV

**Exception:** LaBraM-B (models 4 & 5) uses raw EEG as the backbone input regardless of connectivity variant. The connectivity input (SDTF / SPLV / SDTF+SPLV) is used only as the graph structure on top of LaBraM-B's channel embeddings. See Model 4 & 5 section for details.

This gives **21 evaluation runs** in total (7 models × 3 inputs).

---

## Data

### Source tensors (already computed, do not recompute)
- `sdtf`: shape `[T, C, C, F]` — directed, asymmetric
- `splv`: shape `[T, C, C, F]` — undirected, symmetric
- T = number of sliding windows per condition per subject
- C = number of EEG channels
- F = number of frequency bins (1–30 Hz, 4 bands: delta, theta, alpha, beta)

### Raw EEG (for LaBraM-B only)
- Format: ask user for path, file format (MNE Epochs, numpy, etc.), and sampling rate
- Shape expected: `[n_epochs, C, time_samples]` per subject per condition
- Preprocessing assumed already done (bandpass, artifact rejection applied)

**Ask the user for:** channel names/montage, `freqs` array, number of windows T per condition, raw EEG path and format, before starting.

### Task
Binary classification: **itfw vs. spfw** (Italian forward vs. Spanish forward), within-subject decoding. All subjects are Italian native speakers.

### Subjects
- 14 subjects total after exclusions (original subjects 2, 8, 12, 16, 19 excluded; re-index 0–13)
- **Fixed split — establish before any training, save to disk immediately:**
  - Test set: 3 subjects (never touched until final evaluation)
  - Validation set: 2 subjects from the remaining 11 (used for early stopping in finetuned variants)
  - Training set: 9 subjects (finetuned variants) or 11 subjects (scratch and frozen variants, val merged back in)

```python
import numpy as np, json
all_subjects = list(range(14))
np.random.seed(42)
test_subjects  = list(np.random.choice(all_subjects, size=3, replace=False))
remaining      = [s for s in all_subjects if s not in test_subjects]
val_subjects   = list(np.random.choice(remaining, size=2, replace=False))
train_subjects = [s for s in remaining if s not in val_subjects]
# Save immediately
with open('subject_split.json', 'w') as f:
    json.dump({'test': test_subjects, 'val': val_subjects, 'train': train_subjects}, f)
print('Split saved:', test_subjects, val_subjects, train_subjects)
```

**The 3 test subjects must be identical across all 21 runs.** Load from `subject_split.json` at the start of every run; never recompute.

### Two data granularities (run all models on both)

**Subject-level (28 samples for itfw/spfw):**
- One graph per subject per condition
- Edge features: mean over T of the connectivity tensor
- 14 subjects × 2 conditions = 28 samples

**Epoch-level (~840 samples for itfw/spfw):**
- One graph per sliding window per subject per condition
- Edge features: connectivity values at that specific window t
- ~30 windows × 14 subjects × 2 conditions ≈ 840 samples
- **Train/test split must remain at subject level** — never mix windows from the same subject across train and test

---

## Feature extraction (shared across models 1, 2, 3, 6, 7)

LaBraM-B (models 4 & 5) bypasses this for node features but still uses the graph topology derived here.

### Step 1 — Band averaging
```python
bands = {'delta': (1,4), 'theta': (4,8), 'alpha': (8,13), 'beta': (13,30)}
# For each band b: sdtf_band[b] = sdtf[:, :, :, freq_idx[b]].mean(axis=-1)  # [T, C, C]
```

### Step 2 — ROI averaging
Group channels into 5 ROIs (adjust to actual montage — ask user for channel list):

| ROI | Name | Electrodes (10-20) |
|-----|------|--------------------|
| 0 | Left Frontal (LF) | F3, F7, FC5 |
| 1 | Right Frontal (RF) | F4, F8, FC6 |
| 2 | Left Temporal (LT) | T7, TP9, CP5 |
| 3 | Right Temporal (RT) | T8, TP10, CP6 |
| 4 | Central/Parietal (CP) | Cz, Pz, CPz |

Collapse `[T, C, C, B]` → `[T, R, R, B]` where R=5, B=4.

### Step 3 — Graph topology (top-k sparsification)
Compute once from training subject means only — apply same edge_index to val and test.

**SDTF (directed):** top-k=3 outgoing edges per source node by mean SDTF strength across T and B.
**SPLV (undirected):** top-k=3 per node, then symmetrize (union of both directions).
**SDTF+SPLV:** compute both edge_index sets separately; use two parallel streams.

### Step 4 — Edge features per sample
- Subject-level: `edge_attr = conn_mean[src, dst, :]` → shape `[E, B]`
- Epoch-level: `edge_attr = conn[t, src, dst, :]` → shape `[E, B]` for window t

### Step 5 — Normalization
Z-score each edge feature dimension across all training samples. Fit on training set only, apply same scaler to val and test.

---

## Model 1 — GATv2-Scratch

Trained from scratch. No pretrained weights. Uses connectivity features throughout.

```
Node features: nn.Embedding(num_rois=5, hidden_dim=32)
GATv2Conv(in=32, out=16, heads=2, edge_dim=4, add_self_loops=False) → ELU
GATv2Conv(in=32, out=16, heads=2, edge_dim=4, add_self_loops=False)   [optional]
Mean pool over R nodes → [32]
Dropout(0.4)
Linear(32, 2)
```

For SDTF+SPLV: two parallel GATv2 streams (one directed, one undirected), node embeddings concatenated before dropout → `Linear(64, 2)`.

**Training:** CrossEntropyLoss, Adam lr=1e-3, weight_decay=1e-3, 100–200 epochs, early stopping patience=20 on validation loss.

---

## Models 2 & 3 — LaBraM-A (Frozen and Finetuned, connectivity input)

### What Option A means
LaBraM's native patch embedding layer is **replaced** with a linear projection from connectivity edge features. The transformer blocks are reused. This avoids needing raw EEG but means the backbone sees a different input distribution than it was pretrained on — the frozen variant is therefore a weaker test of transfer than LaBraM-B.

### Setup
```bash
# Clone official repo
git clone https://github.com/935963004/LaBraM
cd LaBraM && pip install -r requirements.txt
# Download pretrained checkpoint (link in repo README — typically labrAM_base.pth)
```

### Architecture
```python
class LaBraMOptionA(nn.Module):
    def __init__(self, backbone, num_edges, num_bands, hidden_dim):
        super().__init__()
        # Replace patch embedding with linear projection from edge features
        # input_dim: flatten all edge features → scalar per token
        self.input_proj = nn.Linear(num_edges * num_bands, hidden_dim)
        self.backbone = backbone   # LaBraM transformer blocks, patch embed removed
        self.head = nn.Linear(hidden_dim, 2)

    def forward(self, edge_attr):
        # edge_attr: [batch, E, B] → flatten → [batch, E*B]
        x = edge_attr.view(edge_attr.size(0), -1)
        x = self.input_proj(x).unsqueeze(1)  # [batch, 1, hidden_dim] — single token
        x = self.backbone(x)                  # [batch, 1, hidden_dim]
        return self.head(x.squeeze(1))
```

### Model 2 — LaBraM-A-Frozen
Freeze backbone, train only `input_proj` and `head`:
```python
for param in model.backbone.parameters():
    param.requires_grad = False
```
Train 50–100 epochs. Early stopping on validation loss.

### Model 3 — LaBraM-A-Finetuned
Begin frozen (20 warmup epochs), then unfreeze last 2 transformer blocks:
```python
for name, param in model.backbone.named_parameters():
    if any(f'layer.{i}' in name for i in [10, 11]):  # adjust to actual depth
        param.requires_grad = True
```
Use AdamW with two parameter groups: backbone lr=1e-5, head lr=1e-3. Early stopping patience=20.

---

## Models 4 & 5 — LaBraM-B (Frozen and Finetuned, raw EEG input)

### What Option B means
Raw EEG is passed through LaBraM's **native input path** (patch embedding → transformer). This is the proper use of LaBraM — the backbone sees the signal it was pretrained on. LaBraM outputs a per-channel embedding. These per-channel embeddings become the **node features** of the graph, replacing the learnable `nn.Embedding`. The GATv2 then operates on top of these embeddings, using SDTF/SPLV as the graph structure.

This is a two-stage model: LaBraM encodes EEG channels → GATv2 classifies over the resulting graph.

### Raw EEG preparation
```python
# raw_eeg: [n_epochs, C, time_samples] per subject per condition
# LaBraM expects: [batch, C, time_samples] — confirm patch size with the repo
# Normalize per channel across training subjects before feeding
```

### Architecture
```python
class LaBraMOptionB(nn.Module):
    def __init__(self, labrAM_backbone, gat_hidden, num_rois, edge_dim, num_classes=2):
        super().__init__()
        self.labrAM = labrAM_backbone          # outputs [batch, C, labrAM_hidden]
        self.roi_pool = ROIPooling(num_rois)   # average LaBraM embeddings within each ROI → [batch, R, labrAM_hidden]
        self.gat = GATv2Conv(
            in_channels=labrAM_backbone.hidden_dim,
            out_channels=gat_hidden // 2,
            heads=2, edge_dim=edge_dim, add_self_loops=False
        )
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(gat_hidden, num_classes))

    def forward(self, raw_eeg, edge_index, edge_attr):
        node_feats = self.labrAM(raw_eeg)       # [batch, C, D]
        node_feats = self.roi_pool(node_feats)  # [batch, R, D] — average channels in each ROI
        # Apply GATv2 per sample
        out = self.gat(node_feats.view(-1, node_feats.size(-1)), edge_index, edge_attr)
        out = out.view(node_feats.size(0), -1).mean(dim=1)  # [batch, gat_hidden]
        return self.head(out)
```

`ROIPooling` is a small module that averages LaBraM channel embeddings within each of the 5 ROIs, using the channel-to-ROI mapping from Step 2 above.

### Model 4 — LaBraM-B-Frozen
Freeze LaBraM backbone entirely; train only GATv2 and head:
```python
for param in model.labrAM.parameters():
    param.requires_grad = False
```
The GATv2 learns to classify over frozen LaBraM embeddings. Train 50–100 epochs.

### Model 5 — LaBraM-B-Finetuned
20 warmup epochs frozen, then unfreeze last 2 LaBraM transformer blocks alongside GATv2 and head. Use AdamW: LaBraM backbone lr=1e-5, GATv2+head lr=1e-3.

### Connectivity input for LaBraM-B
The graph topology (edge_index) and edge features (SDTF / SPLV / SDTF+SPLV values) come from the same feature extraction pipeline as the other models. What changes is only the **node features** — these come from LaBraM embeddings instead of `nn.Embedding`. Run all three connectivity variants as usual.

---

## Models 6 & 7 — BrainGB (Frozen and Finetuned)

### Setup
```bash
git clone https://github.com/HennyJie/BrainGB
pip install -r BrainGB/requirements.txt
# Download pretrained checkpoint from repo (HCP or ABCD dataset checkpoint)
```

### Input adaptation
BrainGB takes a static connectivity graph (one per sample). Node features are ROI-level connectivity profiles:
```python
# Node i features: its full outgoing connectivity profile across all ROIs and bands
# SDTF: node_feat[i] = sdtf_mean[i, :, :]  → flatten → shape [R*B] = [20]
# SPLV: node_feat[i] = splv_mean[i, :, :]  → upper triangle → shape [R*B] = [20]
# SDTF+SPLV: concatenate both → shape [40]
```

### Model 6 — BrainGB-Frozen
Freeze all GNN layers; train only classification head (linear probe):
```python
for param in model.gnn.parameters():
    param.requires_grad = False
```

### Model 7 — BrainGB-Finetuned
Unfreeze all layers end-to-end. AdamW: GNN backbone lr=5e-5, head lr=1e-3. Early stopping patience=20.

---

## Training protocol (all models)

### Subject split
Load from `subject_split.json` at the start of every run. Never recompute.
- Scratch and frozen variants: train on 11 subjects (train + val merged)
- Finetuned variants: train on 9 subjects, validate on 2

### Evaluation (each of the 21 runs)
Report on the fixed 3-subject test set:
- Accuracy
- Balanced accuracy
- AUC-ROC
- Per-subject accuracy (3 values)

### Results table

|  | SDTF | SPLV | SDTF+SPLV |
|--|------|------|-----------|
| GATv2-Scratch | | | |
| LaBraM-A-Frozen | | | |
| LaBraM-A-Finetuned | | | |
| LaBraM-B-Frozen | | | |
| LaBraM-B-Finetuned | | | |
| BrainGB-Frozen | | | |
| BrainGB-Finetuned | | | |

---

## Computational cost estimates

**Subject-level (28 samples):** all models finish in seconds to low single-digit minutes on CPU.

**Epoch-level (~840 samples):**

| Model | CPU estimate | GPU estimate |
|-------|-------------|--------------|
| GATv2-Scratch | 2–5 min | <1 min |
| LaBraM-A Frozen | 5–10 min | 1–2 min |
| LaBraM-A Finetuned | 15–30 min | 3–5 min |
| LaBraM-B Frozen | 20–40 min* | 3–8 min* |
| LaBraM-B Finetuned | 40–90 min* | 8–20 min* |
| BrainGB Frozen | 5–10 min | 1–2 min |
| BrainGB Finetuned | 15–30 min | 3–5 min |

*LaBraM-B is slower because raw EEG is larger than connectivity tensors and must be passed through the full transformer per batch.

**All 21 runs, epoch-level, CPU:** expect 6–12 hours total.
**All 21 runs, epoch-level, GPU:** expect 1–3 hours total.

---

## Implementation notes

- Use PyTorch + PyTorch Geometric for all GNN components
- Use `torch_geometric.data.Data` and `DataLoader` for batching
- Save all model checkpoints alongside `subject_split.json`
- LaBraM-B: confirm LaBraM's expected input shape (patch size, sequence length) from the repo before implementing `ROIPooling` — the channel dimension must match C in your EEG data
- LaBraM layer indices for unfreezing (10, 11) assume the base model; check actual depth with `print(model)` and adjust
- If pretrained weights are unavailable for either model, initialize randomly and label clearly as "random init" in results — it still serves as a valid baseline
- BrainGB license: Apache 2.0 — no restrictions. LaBraM: check repo LICENSE before any public submission
- Run the subject-level version first for all 21 models as a quick sanity check before committing to epoch-level runs
