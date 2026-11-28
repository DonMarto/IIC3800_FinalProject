# EEG Connectivity Analysis — Pipeline Instructions for Claude Code

## Context

You are helping implement an EEG connectivity analysis pipeline in Python.

**Data already computed (do not recompute):**
- `sdtf`: numpy array of shape `[T, C, C, F]` — Sliding Directed Transfer Function. `sdtf[t, i, j, f]` = directed influence from channel `i` to channel `j` at frequency bin `f` in window `t`. Directed (asymmetric).
- `splv`: numpy array of shape `[T, C, C, F]` — Sliding Phase-Locking Value. `splv[t, i, j, f]` = phase coupling between channels `i` and `j` at frequency bin `f` in window `t`. Undirected (symmetric).

**Study design:**
- 14 subjects, all Italian native speakers
- 6 conditions per subject: `itfw`, `itbw`, `spfw`, `spbw`, `jafw`, `jabw`
  - Languages: Italian (it), Spanish (sp), Japanese (ja)
  - Directions: forward (fw) = intact speech, backward (bw) = reversed audio (disrupted semantics)
- Primary contrast: **forward vs. backward** — backward speech degrades linguistic structure while holding acoustic energy approximately constant. This is NOT a native vs. foreign contrast.
- Each condition consists of multiple overlapping sliding windows (keep all; use subject-level LOSO splits)

**Frequency bins** go from 1–30 Hz (no gamma). Map bins to these bands:
- Delta: 1–4 Hz
- Theta: 4–8 Hz
- Alpha: 8–13 Hz
- Beta: 13–30 Hz

---

## Step 1 — Feature Extraction

### 1.1 Map frequency bins to bands
Ask the user for the `freqs` array (frequency values per bin) if not provided. Create a dict:
```python
bands = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30)}
```
For each band, find the indices in the `F` dimension that fall within the range.

### 1.2 Average over frequency bins (no recomputation needed)
For each band `b`, compute:
```python
sdtf_band[b] = sdtf[:, :, :, freq_idx[b]].mean(axis=-1)  # shape [T, C, C]
splv_band[b] = splv[:, :, :, freq_idx[b]].mean(axis=-1)   # shape [T, C, C]
```
Result: dicts of `[T, C, C]` arrays, one per band.

### 1.3 Define ROIs and average over electrode groups
Group electrode indices into 5 ROIs based on the 10-20 system. Ask the user for the channel list / montage if not provided. Default grouping (adjust to actual montage):

| ROI | Name | Typical electrodes |
|-----|------|-------------------|
| 0 | Left Frontal (LF) | F3, F7, FC5 |
| 1 | Right Frontal (RF) | F4, F8, FC6 |
| 2 | Left Temporal (LT) | T7, TP9, CP5 |
| 3 | Right Temporal (RT) | T8, TP10, CP6 |
| 4 | Central/Parietal (CP) | Cz, Pz, CPz |

For each band, collapse `[T, C, C]` → `[T, R, R]` by averaging within each ROI pair:
```python
# sdtf_roi[b][t, r1, r2] = mean over channels in roi[r1] and roi[r2]
```

### 1.4 Flatten into feature vectors
For each window `t`, flatten the `[R, R]` SDTF matrix and upper triangle of SPLV across all bands:
- SDTF: all R×R = 25 directed pairs × 4 bands = **100 features**
- SPLV: upper triangle = 10 undirected pairs × 4 bands = **40 features**
- DTF+PLV: concatenation = **140 features**

Output: feature matrix `X` of shape `[total_windows, n_features]`, label array `y` of shape `[total_windows]`, subject ID array `subj` of same length. Also store `lang` (it/sp/ja) and `direction` (fw/bw) as separate arrays.

---

## Step 2 — Data Preparation

### 2.1 Sampling unit
Keep all overlapping windows. Each window is a sample. Subject-level LOSO ensures test-set independence.

### 2.2 Labels
Each window gets one of 6 string labels: `'itfw'`, `'itbw'`, `'spfw'`, `'spbw'`, `'jafw'`, `'jabw'`.
Store `lang` and `direction` as separate arrays for sub-analyses.

### 2.3 Normalization
For each feature, z-score across **all windows of all training subjects** (the entire training pool, not per subject). Compute mean and std only on the training set of each LOSO fold; apply the same scaler to the test subject. Do not normalize per-subject before pooling.

```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

---

## Step 3 — Classification Pipeline

### 3.1 Three models
Train and evaluate three separate logistic regression classifiers:
- Model A: SDTF features only (100-dim)
- Model B: SPLV features only (40-dim)
- Model C: SDTF + SPLV concatenated (140-dim)

### 3.2 Four classification problems
For each model:
- **(a) 6-class**: predict one of `itfw/itbw/spfw/spbw/jafw/jabw`
- **(b) Binary pooled**: predict `fw` vs. `bw` across all languages
- **(c) Binary per-language**: predict `fw` vs. `bw` within `it`, `sp`, `ja` separately — using the **same trained binary model** from (b), evaluated per language subset
- **(d) Side result — Italian vs. non-Italian**: binary, forward speech only (`itfw` vs. `spfw + jafw`); see section 3.5 below

### 3.3 Cross-validation — LOSO with nested tuning
```python
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, GridSearchCV

logo = LeaveOneGroupOut()
for train_idx, test_idx in logo.split(X, y, groups=subj):
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    inner_cv = GridSearchCV(
        LogisticRegression(penalty='l2', max_iter=1000, multi_class='multinomial'),
        param_grid={'C': [0.001, 0.01, 0.1, 1, 10]},
        cv=5, scoring='accuracy'
    )
    inner_cv.fit(X_tr, y_tr)
    best_model = inner_cv.best_estimator_

    y_pred = best_model.predict(X_te)
    # Store y_te, y_pred, subj_id, fold scores for later aggregation
```

For problem (b) binary fw vs. bw: set `y = direction` (fw/bw) and repeat the same LOSO loop. Evaluate the held-out subject's windows per language using the `lang` metadata.

### 3.4 Metrics (problems a, b, c)
Conditions are balanced by design, so raw accuracy is sufficient (no imbalance correction needed).
- **Accuracy** — primary metric
- **Macro-averaged F1** — especially for 6-class (a)
- **Confusion matrix** — for 6-class (a): 6×6; reveals which conditions are mutually confused

### 3.5 Side result — Italian vs. non-Italian (problem d, AUC-ROC)
Restrict to forward speech only (`itfw`, `spfw`, `jafw`). Binary label: Italian vs. non-Italian.
Class imbalance: non-Italian has ~2× as many windows. Handle with one of:
- (a) Downsample non-Italian to match Italian trial counts, or
- (b) `class_weight='balanced'` in LogisticRegression

Report **AUC-ROC** as primary metric (imbalance-robust). Also report raw accuracy for reference.
Use `model.predict_proba()` to get scores for AUC computation.

```python
from sklearn.metrics import roc_auc_score
auc = roc_auc_score(y_te_binary, model.predict_proba(X_te)[:, 1])
```

### 3.6 Significance — permutation test (problems a, b, c)
For each model and each classification problem:
```python
n_permutations = 1000
perm_accuracies = []

for _ in range(n_permutations):
    perm_fold_scores = []
    for train_idx, test_idx in logo.split(X, y, groups=subj):
        y_tr_perm = y_tr.copy()
        for s in np.unique(subj[train_idx]):
            mask = subj[train_idx] == s
            y_tr_perm[mask] = np.random.permutation(y_tr_perm[mask])
        # Refit model on permuted labels, score on test subject (labels unchanged)
        ...
        perm_fold_scores.append(fold_accuracy)
    perm_accuracies.append(np.mean(perm_fold_scores))

p_value = np.mean(np.array(perm_accuracies) >= observed_accuracy)
```

Permute the 6-way label for problem (a); the binary fw/bw label for problems (b) and (c).

### 3.7 Model comparison — SDTF+SPLV vs. SDTF vs. SPLV
After LOSO evaluation, compare the three models using paired tests on the 14 per-fold accuracy scores.

```python
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

# Three pairwise comparisons
pairs = [
    ('DTF+PLV', 'SDTF', scores_dtfplv, scores_sdtf),
    ('DTF+PLV', 'SPLV', scores_dtfplv, scores_splv),
    ('SDTF',    'SPLV', scores_sdtf,    scores_splv),
]
p_vals = []
for name_a, name_b, a, b in pairs:
    stat, p = wilcoxon(a, b)
    p_vals.append(p)

reject, p_corrected, _, _ = multipletests(p_vals, method='fdr_bh')
```

Report W statistic, raw p, BH-corrected p, and rank-biserial correlation r (effect size) for each pair.

Expected ordering: DTF+PLV > SDTF > SPLV. Interpret deviations in the Discussion.

---

## Step 4 — Band-Level Statistical Analysis (parallel track)

### 4.1 Pre-specified features (literature-grounded)
Test only these 5 features, defined before looking at results:

| # | Measure | ROI pair | Band | Reference |
|---|---------|----------|------|-----------|
| 1 | SPLV | LF ↔ LT | Theta | Meyer et al. 2015 (Cortex); Bastiaansen & Hagoort 2006 |
| 2 | SDTF | LF → LT | Theta | Friederici & Singer 2015 (TiCS) |
| 3 | SDTF | LT → LF | Theta | Giraud & Poeppel 2012 (Nat Neurosci) |
| 4 | SPLV | LT ↔ RT | Alpha | Weisz et al. 2011 (Front Psychol) |
| 5 | SDTF | LF → LT | Beta | Bonhage et al. 2015 (NeuroImage) |

### 4.2 Aggregate over time per subject per condition
For each subject and condition, compute the mean of each feature over all windows of that condition:
```python
# feature_val shape: [14 subjects, 6 conditions, 5 features]
feature_val[s, c, f] = X_condition[s][c][:, feature_idx[f]].mean(axis=0)
```

### 4.3 Statistical tests — fw vs. bw per feature
```python
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

# Pooled: average fw conditions vs. average bw conditions per subject
fw_idx = [cond_map['itfw'], cond_map['spfw'], cond_map['jafw']]
bw_idx = [cond_map['itbw'], cond_map['spbw'], cond_map['jabw']]

p_vals = []
for f in range(5):
    fw_vals = feature_val[:, fw_idx, f].mean(axis=1)  # shape [14]
    bw_vals = feature_val[:, bw_idx, f].mean(axis=1)  # shape [14]
    stat, p = wilcoxon(fw_vals, bw_vals)
    p_vals.append(p)

reject, p_corrected, _, _ = multipletests(p_vals, method='fdr_bh')
```

Report W statistic, raw p, BH-corrected p, and rank-biserial correlation r (effect size).
Repeat for each language separately (it, sp, ja).

---

## Step 5 — Cross-Track Interpretation (no code needed)

Interpret Steps 3 and 4 jointly after running both:

- **Convergence**: feature significant in Step 4 AND weighted heavily in Step 3 classifier coefficients → strong double-validated evidence
- **Distributed effect**: classifier above chance but no single Step 4 feature significant → signal is multi-feature; report as distributed network encoding
- **Weak per-trial, strong on average**: Step 4 feature significant but classifier at chance → effect exists across subjects on average but is too variable per window to decode
- **Model comparison outcome**: see Step 3.7 interpretation guide

---

## Implementation notes

- Use `numpy`, `scipy`, `sklearn`, `statsmodels`
- Ask the user for: channel names/montage, `freqs` array, number of windows per condition per subject, and data loading format before starting Step 1
- Keep all intermediate arrays (ROI-averaged tensors, per-fold predictions, permutation distributions) for reproducibility
- Save results to a structured output dict per model per problem: keys `accuracy`, `f1`, `confusion_matrix`, `auc` (where applicable), `p_permutation`, `comparison_stats`
