# GNN models — working notes

Task: itfw vs spfw. Instructions: `notes/instructions_gnn_v2.md`. Code: `ncc_utils/gnn_*.py`.
Outputs: `D:/Universidad/2026_2/neuroia/output/gnn/` (split, caches, runs, result tables).
Environment: `D:/Universidad/2026_2/neuroia/envs/gnn` (venv on top of the MNE Python 3.13,
`--system-site-packages`; adds torch 2.14.1+cu130, torch_geometric, timm, einops). External
code: `D:/Universidad/2026_2/neuroia/external/{LaBraM,BrainGB}` (git clones).

## Files

| File | Content |
|---|---|
| `ncc_utils/gnn_data.py` | split, caches (connectivity, EEG), `TaskData`, `Fold` (centring, z-scoring, top-k topology, edge / node features) |
| `ncc_utils/gnn_train.py` | generic trainer (stages, early stopping), metrics, saving, result tables, CLI |
| `ncc_utils/gnn_gatv2.py` | Model 1, GATv2-Scratch |
| `ncc_utils/gnn_braingb.py` | Models 6-7, BrainGB frozen / finetuned |
| `ncc_utils/gnn_labram_a.py` | Models 2-3, LaBraM-A (connectivity tokens); also `load_labram()` |
| `ncc_utils/gnn_labram_b.py` | Models 4-5, LaBraM-B (EEG -> LaBraM -> GATv2) |
| `ncc_utils/gnn_null.py` | label-permutation null of the subject-level triplet CV (runs to `runs_null/`) |
| `gnn_models.ipynb` | results viewer / launcher |

Each model file starts with a "Construction and decisions" docstring.

## Inconsistencies to clarify (prompt vs instruction file; the prompt was followed)

1. **Within- vs across-subject.** The file calls the task "within-subject decoding" (and the
   prompt says "same as scheme 30"), but the protocol is a fixed held-out-subject split
   (3 test subjects), i.e. ACROSS-subject decoding. Scheme 30 decodes within each subject
   (time blocks). The implemented protocol is the file's (and the prompt's epoch-level
   description: all epochs of the 3 test subjects are test). The across-subject analogue in
   the schemes (it vs sp forward, LOSO) was at chance, so chance-level results here are the
   expected outcome, not necessarily a bug.
2. **Excluded subjects.** The file says originals 2, 8, 12, 16, 19 were excluded; the data
   (`data_io.SUBJECTS`) exclude 2, 9, 12, 17, 20 (and 7 does not exist). The 14 actual
   subjects are used; the split recipe of the file (seed 42 on indices 0-13) is applied to
   them -> test s14, s16, s01 (indices 9, 11, 0); val s03, s15 (indices 1, 10); see
   `subject_split.json`.
3. **"Epoch level".** File: one graph per sliding window (~30 per recording). Prompt: the
   single epochs (the new `epochwise` data). The prompt was followed: one graph per epoch =
   post-onset mean of that epoch's windows (~31 epochs per recording, ~870 samples).
4. **Channel vs ROI.** File: ROI level (5 ROIs). Prompt: channel level first (129 nodes),
   ROI level at the end. Channel level is the default; ROI level (ROIS10, 10 electrodes per
   ROI) is supported by `--space roi` for GATv2, BrainGB, LaBraM-A.
5. **Epoch-level SDTF at channel level does not exist** (single-epoch 129-channel MVAR not
   estimable), so epoch-level channel runs are SPLV only (and LaBraM-B with SPLV graph).
   SDTF / SDTF+SPLV at epoch level only in ROI space (ROI-signal SDTF, a different quantity).
6. **Bands.** File: 4 bands, 1-30 Hz. Subject level uses the pooled data (1-29 Hz): 4 bands
   (`features.BANDS`). Epoch level uses the epochwise data: the 5 bands you specified (up to
   40 Hz, incl. gamma).
7. **Static graph.** BrainGB input = post-onset mean (prompt). For consistency ALL models use
   post-onset (t >= 0) means; the file says "mean over T" (all windows).
8. **Top-k.** File: k = 3 (designed for 5 ROIs). Channel level uses k = 10 per node (k = 3 of
   128 neighbours would be extremely sparse); ROI level k = 3.
9. **SDTF+SPLV fusion.** File: two parallel GATv2 streams. Chosen (prompt: simple, standard):
   early fusion = feature concatenation (edge features [SDTF bands, SPLV bands] on the union
   of both topologies; node profiles concatenated). Same as "SDTF+SPLV" in the schemes
   (feature concatenation), so comparable with them.
10. **Scratch / frozen training with early stopping.** File: early stopping on validation for
    GATv2-Scratch, but scratch/frozen merge val into training. Fixed epoch budgets are used
    for scratch/frozen; early stopping only for finetuned (9 train / 2 val subjects).

## Decisions

- **Normalisation.** Subject-centring (subtract each subject's mean over its samples, both
  conditions, label-free; as `subject_z` in the schemes, the project's best transform), then
  z-score per (source, target, band) with training statistics (file step 5). Switch off with
  `--set center=false`.
- **GATv2 node input** = identity embedding + node strength (see `gnn_gatv2.py`);
  `add_self_loops=True`.
- **BrainGB has no pretrained weights** (framework only) -> random-init backbone, labelled as
  such. Frozen = random features + trained head.
- **LaBraM**: official LaBraM-Base checkpoint. 71 of 129 electrodes have an exact name in
  LaBraM's vocabulary (the others are 10-05 "h" positions LaBraM does not name; no guessing).
  LaBraM-A uses one token per electrode (not one token per graph).
- **LaBraM-B**: first 10 blocks frozen in both variants -> cached once (fast finetuning).
- **Subject level**: 28 samples; fixed split -> 22 train (scratch/frozen) or 18 + 4 val
  (finetuned); test = 6 samples (accuracy steps of 1/6). Seeds 0, 1, 2. Supplementary:
  `--split triplets` (10 held-out triplets of scheme 37).

## Status log

- 2026-11-26 01:00-02:30: code written; environment (CUDA torch 2.14.1+cu130 on the RTX 4050);
  caches built (889 single epochs: 453 itfw, 436 spfw; EEG / SPLV / ROI caches aligned; s19's
  pooled files name Cz "E1001", normalised). Synthetic smoke test: all 11 model x level x
  space combinations run.
- Subject level, seed 0 (first pass): all models train (training loss -> ~0 within 25-150
  epochs: 22 samples, heavy overfitting, as expected). With subject centring the two test
  samples of a subject are mirror images, so predictions per subject are mostly both right
  (1.0) or both wrong (0.0); 6 test samples -> balanced accuracy in steps of 1/6. Single
  runs are therefore not interpretable; seeds and the triplet CV are needed.
- Fixes after the first pass: BrainGB-finetuned crashed (0-epoch warm-up stage, logger on an
  empty history) -> fixed. LaBraM-B barely fit the training set (train acc ~0.86 after 100
  epochs, test probabilities near 0.3 for every sample): its EEG embeddings were the only
  un-centred input -> subject centring added (see `gnn_labram_b.py`), LaBraM-B rerun.
- Subject level, fixed split, seeds 0-2 (21 cells, 63 runs, no failures): balanced accuracy
  0.56-0.94 per cell, mean 0.66, mean AUC 0.70 (`runs/table_subject_channel.csv`). Best cells:
  LaBraM-A SPLV (frozen 0.83, finetuned 0.94). But the score is mostly WHICH test subject:
  per-subject accuracy averaged over all runs = s14 0.90, s01 0.61, s16 0.46. With centring,
  a subject is either right or wrong as a pair, so 0.67 = "2 of 3 subjects". Not evidence of
  generalisation yet -> the triplet CV (10 test triplets) is queued to average this out.
  LaBraM-B-frozen gives the same answer for every seed and measure (s01 wrong, s14 / s16
  right): its prediction is driven by the (frozen, centred) EEG embeddings, not by the graph.
- Finetuned variants: the validation set is 4 samples (2 subjects), so early stopping is
  close to arbitrary at subject level (e.g. LaBraM-A finetuned SPLV stopped at epoch 40 with
  validation accuracy 0.5).
- Overnight chain finished 04:02 (steps 02-05, no failures). Tables: `runs/table_<level>_<space>.csv`.
  - **Subject level, triplet CV** (10 held-out triplets, seed 0; mean balanced accuracy):

    | model | SDTF | SPLV | SDTF+SPLV |
    |---|---|---|---|
    | GATv2-Scratch | 0.58 | 0.63 | 0.57 |
    | LaBraM-A-Frozen | 0.58 | 0.80 | 0.72 |
    | LaBraM-A-Finetuned | 0.53 | 0.63 | 0.67 |
    | LaBraM-B-Frozen | 0.87 | 0.87 | 0.87 |
    | LaBraM-B-Finetuned | 0.70 | 0.77 | 0.77 |
    | BrainGB-Frozen (random) | 0.55 | 0.57 | 0.58 |
    | BrainGB-Finetuned (random) | 0.48 | 0.53 | 0.62 |

    Overall mean 0.66 (AUC 0.73), same as the fixed split. LaBraM-B-Frozen: 12 / 14 subjects
    correct (s01, s10 wrong; sign test p ~ 0.013), identical for every measure -> the
    signal is in the frozen LaBraM EEG embeddings, the graph adds nothing. The connectivity-
    only models with real pretraining (LaBraM-A) reach 0.80 on SPLV. Scratch / random-init
    models are near chance. Pooled per-subject accuracy (all models): s04 0.85, s08 0.83,
    s14 0.83, s13 0.81 ... s16 0.45, s18 0.36.
  - **Epoch level, channel (SPLV)**: all models at chance (balanced accuracy 0.47-0.53,
    subject vote 0.56). The pretrained / BrainGB models fit the training epochs (train acc
    0.8-1.0); GATv2-Scratch does not (0.54). -> single-epoch SPLV does not carry a
    subject-general itfw / spfw difference these models can pick up (as the across-subject
    schemes).
  - **ROI level, subject (ROIS10)**: fixed split 0.33-0.89 (GATv2 0.78-0.89, LaBraM-A-Frozen
    0.83-0.89); 6 test samples, same caveats as the channel fixed split (no triplet CV yet).
  - **ROI level, epoch**: chance (0.47-0.53) for all models and measures.
- Control queued (2026-11-26): LaBraM-B on the pre-stimulus second only (`--tag pre`, own
  token cache, see `gnn_labram_b.py`). If it also classifies, LaBraM-B's 0.87 is a recording
  difference. NOTE: recording order of itfw / spfw is not stored in the .set files; if the
  condition order was fixed across subjects, any time-in-session drift is confounded with
  the label in this paired (subject-centred) design.
- **Control result (LaBraM-B, pre-stimulus second only, SPLV graph, triplet CV)**:
  frozen 0.83 (AUC 0.90) vs 0.87 (AUC 0.91) post-onset; finetuned 0.60 (AUC 0.79) vs 0.77
  (AUC 0.91). The frozen model separates itfw / spfw almost as well from the second BEFORE
  the stimulus -> LaBraM-B's score is mostly a recording-level difference (ongoing EEG
  state, session drift, or carry-over from the previous trial if the inter-trial interval
  is short), not the stimulus-locked response. Same pattern as the schemes' pre2post
  controls (gap ~0.04-0.07). Pending from the user: was the itfw / spfw recording order
  counterbalanced? Logs: `logs/06_*`, `logs/07_*`; rows `labram_b-*-pre`.
- **ROI level, subject, triplet CV** (10 triplets, seed 0; balanced accuracy / AUC):
  SDTF+SPLV is the most consistent input across models: GATv2 0.78 / 0.80, BrainGB-frozen
  0.73 / 0.88, BrainGB-finetuned 0.78 / 0.86, LaBraM-A-frozen 0.77 / 0.84, LaBraM-A-
  finetuned 0.77 / 0.82. SDTF alone 0.50-0.73, SPLV alone 0.47-0.65. Overall mean 0.65.
- Pre-stimulus controls for the connectivity models queued (`--set window='"pre"' --tag pre`:
  subject-level mean over pooled windows ending by onset, centres <= -0.25 s; cache
  `subject_channel_pre.npz`): ROI GATv2 / BrainGB / LaBraM-A x 3 measures, and channel
  LaBraM-A SPLV. Logs `09_*`, `10_*`.
- **Pre-stimulus control, connectivity models (triplet CV, seed 0)** -- they do NOT survive
  on pre-stimulus connectivity, unlike LaBraM-B:

  | model (input) | post bacc / AUC | pre bacc / AUC | subjects > 0.5, post | pre |
  |---|---|---|---|---|
  | ROI GATv2-Scratch (SDTF+SPLV) | 0.78 / 0.80 | 0.38 / 0.33 | 11/14 (p .02) | 3/14 |
  | ROI BrainGB-Frozen (both) | 0.73 / 0.88 | 0.45 / 0.38 | 9/14 (p .07) | 4/14 |
  | ROI BrainGB-Finetuned (both) | 0.78 / 0.86 | 0.45 / 0.42 | 10/14 (p .002) | 2/14 |
  | ROI LaBraM-A-Frozen (both) | 0.77 / 0.84 | 0.35 / 0.29 | 11/14 (p .02) | 3/14 |
  | ROI LaBraM-A-Finetuned (both) | 0.77 / 0.82 | 0.40 / 0.37 | 10/14 (p .04) | 3/14 |
  | Channel LaBraM-A-Frozen (SPLV) | 0.80 / 0.80 | 0.37 / 0.27 | 11/14 (p .02) | 4/14 |

  (sign test over subjects, subject accuracy averaged over the triplets containing it, ties
  = 0.5 excluded; uncorrected, one seed, models not independent.) Every other ROI cell also
  drops to 0.20-0.55 pre-stimulus. So the post-onset connectivity signal is not a
  recording-level offset visible before the stimulus -- the first GNN result that passes
  the project's control. Caveats: (1) pre-stimulus means use 101 windows (1.5 s) vs 325
  post-onset -> noisier input; (2) several pre cells are clearly BELOW chance (e.g. BrainGB-
  frozen SDTF 0.20, AUC 0.12): with 2 centred samples per subject this can be the known
  small-sample anti-learning bias of held-out CV, or a real pre-stimulus difference of
  opposite sign -- not resolved; (3) seed 0 only for the triplet CV.
- **Seeds 0-2 for the control cells (triplet CV, 30 runs per row; logs `11_*`-`14_*`, no failures)**:

  | model (input) | post bacc (per seed) / AUC | pre bacc / AUC | subjects > 0.5 post / pre |
  |---|---|---|---|
  | ROI GATv2-Scratch (both) | 0.77 (0.78 0.75 0.78) / 0.83 | 0.34 / 0.27 | 10/14 / 2/14 |
  | ROI BrainGB-Frozen (both) | 0.82 (0.73 0.80 0.92) / 0.89 | 0.39 / 0.32 | 12/14 (p .003) / 3/14 |
  | ROI BrainGB-Finetuned (both) | 0.78 (0.78 0.78 0.78) / 0.88 | 0.46 / 0.38 | 11/14 (p .02) / 4/14 |
  | ROI LaBraM-A-Frozen (both) | 0.75 (0.77 0.73 0.75) / 0.83 | 0.37 / 0.33 | 10/14 (p .04) / 3/14 |
  | ROI LaBraM-A-Finetuned (both) | 0.71 (0.77 0.65 0.72) / 0.82 | 0.51 / 0.47 | 10/14 / 7/14 |
  | Channel LaBraM-A-Frozen (SPLV) | 0.75 (0.80 0.72 0.73) / 0.78 | 0.35 / 0.24 | 11/14 / 4/14 |

  Stable across seeds. The below-chance pre values are also stable (AUC 0.24-0.38), so they
  are systematic, not seed noise. Open question: pipeline bias (leave-subjects-out with 2
  centred samples per subject can anti-learn under the null) vs a real reversed pre-stimulus
  difference. Suggested next check: label-permutation null of the triplet CV (shuffle the
  itfw / spfw label within subjects) -- if the null is centred below 0.5, the post-onset
  scores must be judged against that null, not 0.5.
- Permutation null queued (`ncc_utils/gnn_null.py`, 20 within-subject label permutations x
  10 triplets, seed 0, for ROI GATv2 / BrainGB-frozen / BrainGB-finetuned / LaBraM-A-frozen
  (both) and channel LaBraM-A-frozen (SPLV); post and pre windows). Output
  `runs_null/null_table_{post,pre}.csv`. Added options (defaults unchanged): `TaskData(
  window=, permute=)`, cfg keys `window`, `permute`, `patches` (LaBraM-B), CLI `--tag`.
- **Permutation null, 20 permutations (triplet CV, seed 0; `runs_null/null_table_{post,pre}.csv`)**:

  | cell | null bacc mean (sd) | observed post bacc / AUC | p (bacc / AUC) | observed pre | p pre |
  |---|---|---|---|---|---|
  | ROI GATv2 (both) | 0.50 (0.14) | 0.78 / 0.80 | .048 / .048 | 0.38 | .91 |
  | ROI BrainGB-Frozen (both) | 0.53 (0.15) | 0.73 / 0.88 | .19 / .14 | 0.45 | .91 |
  | ROI BrainGB-Finetuned (both) | 0.52 (0.10) | 0.78 / 0.86 | .048 / .048 | 0.45 | .71 |
  | ROI LaBraM-A-Frozen (both) | 0.51 (0.18) | 0.77 / 0.84 | .095 / .095 | 0.35 | .81 |
  | Channel LaBraM-A-Frozen (SPLV) | 0.48 (0.18) | 0.80 / 0.80 | .095 / .19 | 0.37 | .81 |

  (p = (1 + #null >= observed) / 21; .048 is the floor with 20 permutations.) Two lessons:
  (1) the null is centred at ~0.5 but WIDE (sd 0.10-0.18): with subject centring each test
  subject's pair is predicted as a unit, so the effective sample is 14 subjects, not 28
  samples; 0.75-0.80 is only ~1.5-2 sd above it. (2) the below-chance pre-stimulus values lie
  inside the null spread -> no evidence of a pipeline bias or of a reversed pre-stimulus
  effect; they are noise. Conclusion so far: suggestive (p ~ .05-.19 per cell, uncorrected for
  5 cells), not established. 100-permutation run for the two best cells queued (log `17_*`).
- **100-permutation null, two best cells (seed 0; `runs_null/null_table_post_100.csv`)**:
  ROI BrainGB-Finetuned (SDTF+SPLV): null 0.50 (sd 0.09), 95th / 99th pct 0.68 / 0.75,
  observed 0.78 -> p = .01 (bacc and AUC; 0 / 100 permutations reached it; .0099 is the
  floor). ROI GATv2-Scratch (both): null 0.51 (sd 0.15), observed 0.78 -> p = .02 (bacc),
  .06 (AUC). Caveat: these two cells were picked AFTER seeing the results (best of 5 tested
  cells, of many cells overall), so the p-values are optimistic; Bonferroni over the 5
  null-tested cells (alpha .01) leaves BrainGB-Finetuned at the border. Status: ROI-level
  SDTF+SPLV, subject level, is the most promising lead (passes the pre-stimulus control,
  consistent across 5 models and 3 seeds, permutation p .01-.10 per model), but needs a
  pre-registered confirmation (e.g. a fixed model chosen now, tested on more permutations
  / the other itfw-vs-X contrasts) before being claimed.
