# Final batch — working notes

Request: 2026-11-26 (the "last batch of runs"). Code: `ncc_utils/final_*.py`. Outputs (new folder,
nothing earlier overwritten): `D:/Universidad/2026_2/neuroia/output/final/`. Reports:
`report_claude_{plan,minimal,maximal}/sections/*.tex` (Spanish; results pending).

Workflow agreed with the user (two checkpoints):
1. write code + LaTeX (plan / minimal / maximal, results left as `\pend{...}`) + these notes, give
   time / memory estimate -> **wait for greenlight**;
2. run everything -> **wait for second greenlight**;
3. fill the results into the LaTeX files.

## Files

| File | Content |
|---|---|
| `ncc_utils/final_data.py` | definitions (ROIs, bands, time cases, tasks, restrictions), GPU PLV / ridge-DTF per epoch, EEG caches, index, subject means, splits, loaders |
| `ncc_utils/final_eval.py` | the common evaluation regime: metrics, chance, six-category table, run saving, `collect()` |
| `ncc_utils/final_lr.py` | L2 logistic regression solved exactly through the linear kernel (GPU Gram) |
| `ncc_utils/final_nn.py` | shared NN trainer (early stopping on val CE), EEG encoder, `Store`, standardisation |
| `ncc_utils/final_labram.py` | models 1-2: LaBraM frozen (embeddings + LR) / finetuned |
| `ncc_utils/final_braingb.py` | model 3: BrainGB-style GNN from scratch |
| `ncc_utils/final_gat.py` | models 4-5: dense GATv2, edge = time-averaged [F] or full [T x F] |
| `ncc_utils/final_hgat.py` | models 6-7: heterogeneous GAT (5 node types, 25 relations, HAN-style semantic attention) |
| `ncc_utils/final_run.py` | orchestration: queues `data`, `conn`, `labram`, `restrict`; lock files; `--bench` |

Each file starts with a "Construction and decisions" docstring (the authoritative list).

## Data (points 1-4, 6)

- 50 channels = `epochwise.ROIS10` (5 ROIs x 10, ROI-major); bands = `epochwise.BANDS5`
  (1-4, 4-8, 8-12, 12-20, 20-40 Hz) — exactly the requested ones.
- 2702 epochs (100 uV p-p rejection, as always), all 6 conditions x 14 subjects.
- Each epoch processed alone; NO ERP subtraction (the earlier epochwise data subtracted the
  condition ERP = label-dependent at test time).
- "All data" = [-1.0, 3.5) s (user: pre-stimulus = -1..0); -1.5..-1.0 only as wavelet padding.
- Sliding windows (REVISED at checkpoint 1 by the user; originally 200 ms / 75 ms):
  500 ms / 50 ms, starts 0.05k s, k = -20..60 -> 81 windows from -1.0..-0.5 to 3.0..3.5 s
  (centres -0.751 ... 3.249 s; same grid as the old `epochwise` data, which still cannot be
  reused: ERP removed + ROI-signal SDTF). Windows straddling 0 (k = -9..-1) only in a.
- Cases: a dyn all (81) / b dyn post (61, start >= 0, taken from a) / c static [-1,3.5) /
  d static [0,3.5) / e static [-1,0) / f static [0.3,0.5) (200 ms, computed separately).
- PLV: Morlet on the whole epoch (max(3, f/2) cycles), PLV over the window samples, band mean.
  500 ms helps theta (2-4 cycles); delta (0.5-2 cycles) stays biased upwards; case f (200 ms)
  is the most biased.
- DTF: MVAR(5) per epoch & window on the 50 channels (demeaned + standardised in the window).
  500 ms = 245 equations for 250 coefficients per target (200 ms: 95) -> not OLS-estimable.
  Planned: one global lambda by GCV. Outcome of the pilot (`data/ridge_pilot.csv`): GCV
  decreases monotonically down to 1e-6 (effective dof ~55 of 245, residuals ~0): 40 Hz
  low-passed data at 500 Hz are almost perfectly predictable from 5 lags, so GCV is
  uninformative (first run picked the grid minimum 0.1; stopped and discarded). **Final
  choice: the main analysis' relative ridge 1e-6 x trace(Z'Z)/K per window (`mvar.fit_mvar`),
  computed in float64** -> matches `fit_mvar` + `directed_measure` to 2e-8.
  sqrt-normalised DTF as `spectral.directed_measure`. GPU implementation checked against
  `mvar.fit_mvar` + `spectral.directed_measure`: max abs diff 3e-4 (float32).
- Raw-EEG inputs (LaBraM, GAT / HeteroGAT nodes): band-passed 1-40 Hz (user: "ROI and band of
  course"; applied to both raw-EEG inputs for consistency).
- Splits: across = the GNN split (test s01 s14 s16, val s03 s15, 9 train); within = per
  recording, blocks of 4 consecutive epochs randomly (seed 0) assigned 60/20/20, all 6 conds.

## Models and regime (points 5, 7-10)

- 4 tasks: itfw_spfw, itfw_jafw, spfw_jafw, itfw_itbw; output p = P(SECOND condition)
  (user convention: itfw vs spfw -> ~0 on itfw, ~1 on spfw, ~0.5 hoped for the rest).
- Same inputs for every connectivity model: subject-centred (mean over all 6 conditions of the
  subject, label-free) then per-feature z-score with training stats.
- Same selection for every model: class-balanced validation cross-entropy (C for LR, stopping
  epoch for NNs); train set only (validation untouched = user's point-10 intuition).
- Same metrics: bacc (primary), acc, macro F1, F1 per class, AUC, log-loss, Brier, per subject;
  chance 0.5 + binomial 95 % threshold + subject sign test (user: across-subject significance
  taken at p = .125, i.e. 3/3 test subjects); six-category table = MEAN OUTPUT p per condition
  (user's choice; fraction p >= 0.5 kept as secondary) over test subjects / test blocks.
- LR variants: static (c-f), avg and full (a, b); exact via kernel trick; deterministic (1 run).
- LaBraM: full EEG of three spans (all = c, post = d, pre = e; the a-f construction is for the
  connectivity models only), all 50 ROI channels, 1-40 Hz. 34 channels have an established
  LaBraM name; the other 16 were named BY POSITION (user-authorised): sfp positions, affine fit
  to standard_1005 on the 70 official pairs, Hungarian assignment to unused vocabulary names
  (old aliases T3-T6 excluded); if > 30 mm, the nearest name even if shared (E50 -> TP7,
  E101 -> TP8). Max distance 29.2 mm. Table `data/labram_channel_map.csv`.
  Frozen = embeddings + the same LR; finetuned = layer-decay AdamW, <= 30 epochs, seeds 0-2.
- BrainGB (scratch): connection-profile nodes, node-edge concat messages, concat readout;
  time-averaged input for a / b.
- GATv2 / HeteroGAT: EEG node signals (250 Hz CNN) + node embedding; edges = connectivity;
  avg ([M x F]) vs full ([T x M x F]); full graph, no self-loops; edges in attention AND message.
- HeteroGAT answer to "2 or 25 relations": 25 (source ROI, target ROI) relations (R-GCN / HGT
  convention); the "two levels" idea = HAN: node-level attention per relation + relation-level
  (semantic) attention; the semantic weights give a 5 x 5 relation-importance matrix per run.
- NN hyper-parameters fixed a priori: hidden 64, 2 layers, 4 heads, dropout 0.3, AdamW 1e-3 /
  wd 1e-2, batch 32, <= 100 epochs, patience 15, bf16, seeds 0-2.

## Restricted runs (point 11)

itfw_spfw, PLV+DTF, cases b (full) and d (static), LR / GAT / HeteroGAT, both CV:
r1 LF~LT theta (undirected -> union), r2 LF->LT theta, r3 LT->LF theta, r4 LT~RT alpha
(undirected), r5 LF->LT beta (beta mapped to the 12-20 Hz band).

## Flagged points / decisions to confirm (told to the user at checkpoint 1)

1. Single-epoch channel-level DTF on 200 ms windows is not estimable by OLS (95 equations, 250
   coefficients per target) -> ridge MVAR with a GCV-chosen global lambda. Regularised quantity.
2. PLV in 200 ms windows is ~1 in delta / high in theta (0.93 / 0.76 mean, s01 itfw) -> mostly
   zero-lag (volume-conducted) alignment at low frequencies.
3. LaBraM: 34 / 50 channels; cases c, d, e only (no a, b, f); c / d use one overlapping patch.
4. 75 ms step not an integer number of samples (rounded); "all data" sliding windows start at
   -0.975 s (grid anchored at 0 so that f belongs to a).
5. "Beta" in restriction 5 = 12-20 Hz band (alternative: 20-40 Hz, or both).
6. Within-subject = one pooled model trained on the training blocks of all 14 subjects and
   tested on their held-out blocks (not 14 per-subject models: NNs need the data; one regime).
7. Across-subject: only 3 test subjects (sign test p >= .125); per-subject results reported.
8. Six-category "accuracy" for unseen conditions is undefined -> fraction classified as A.
9. Subject centring uses the unlabelled epochs of the test subjects (transductive, label-free),
   as in every earlier analysis.
10. Case e (pre-stimulus) doubles as the recording-identity control for every model.
11. Older inconsistencies noticed while writing the maximal report: slide p2_v9 labels scheme 30
    "LOSO" (it is within-subject time-block CV) and lists excluded subjects as 2, 8, 16, 19 (the
    real codes are 02, 09, 17, 20 + 12).

## Estimates (checkpoint 1)

Benchmarks (synthetic shapes, RTX 4050, batch 32, bf16; ms per training step / peak GPU):
BrainGB 8 / 0.3 GB; GAT static 29 / 0.4; HeteroGAT static 35 / 0.5; GAT full-a 30 / 0.7;
HeteroGAT full-a 38 / 0.7; GAT f-case 15; LaBraM-ft c 104 / 1.5, d 76 / 1.1, e 56 / 0.3.
Real data: one recording (29 epochs) PLV 1.7 s + DTF 2.1 s + loading 1.7 s.

| Stage | Runs | Estimate |
|---|---|---|
| data (EEG caches, ridge pilot, PLV / DTF of 84 recordings, subject means) | — | ~20-30 min |
| LR (inside the conn groups) | 192 | ~0.5-1 h of the conn time |
| BrainGB / GAT / HeteroGAT | 1584 | ~11 h single worker; ~6.5-8.5 h with 2 GPU workers |
| LaBraM (embeddings + finetuning) | 96 | ~1-1.5 h (in parallel with the above) |
| restricted | 140 | ~0.5 h |
| **total wall time** | **2012** | **~8-10 h expected; up to ~16-20 h if most NNs hit the 100-epoch cap** |

Memory: disk ~10 GB on D: (dyn tensors 2 x 3.9 GB f16, static 0.8 GB, EEG 0.9 GB, runs < 0.2 GB);
RAM peak ~5 GB per conn worker (case a, PLV+DTF: ~1300 x [58, 50, 50, 2, 5] f16 = 3.8 GB) ->
~10-12 GB with 2 workers + LaBraM (of 24 GB); GPU <= ~5.5 GB of 6 GB (per-worker resident budget
`--gpu-budget`, default 1.6 GB; larger stores streamed from RAM). The laptop must stay awake
(earlier jobs were suspended by lid close / sleep).

## Checkpoint-1 answers (user, 2026-11-26)

1-2 windows -> 500 ms / 50 ms (f computed separately); 3 LaBraM -> all 50 channels (guess
names by position), three spans, ROI + band; 5 bands confirmed (beta 12-20, gamma 20-40);
6 pooled within-subject model OK; 7 p = .125 accepted as significance across subjects;
8 six-category table = mean output; 9 no ERP; 11 25 relations; 12 noted.
Priority order: data, LR, LaBraM, GAT, BrainGB, restricted (LR + GAT), HeteroGAT,
restricted HeteroGAT (parallel allowed, small reorderings OK).

## How to run

```
python -m ncc_utils.final_run --queue data > logs/00_data.log
python -m ncc_utils.final_run --chain lr labram gat braingb restrict hgat restrict_hgat   # worker 1 (after data)
python -m ncc_utils.final_run --chain labram lr gat braingb restrict hgat restrict_hgat   # worker 2 (starts at once; waits for splits)
```
Each queue waits for the data it needs; groups are claimed once per queue (lock files), so the
two workers share every queue in the priority order. Resumable: finished runs (metrics.json)
and groups (.done) are skipped; `--reclaim` clears stale locks. Workers request
"system required" from Windows (no idle sleep; closing the lid still suspends).

## Status log

- 2026-11-26: code written; synthetic benchmark and smoke test (trainer, restricted HeteroGAT,
  kernel LR, saving) pass; one real recording computed in the scratchpad only (not saved) to time
  the estimators and validate the DTF. LaTeX plan / minimal / maximal written and compiled
  (9 / 15 / 20 pages, no errors). Waiting for greenlight (checkpoint 1).
- 2026-11-26: greenlight 1 with the changes above. Code revised (500 ms / 50 ms grid, static f,
  LaBraM 50 channels + 1-40 Hz, p = P(second), mean-output six-category table, per-model queues).
  Launched: worker 1 = data then chain; worker 2 = chain starting with LaBraM. Logs
  `output/final/logs/{00_data,01_worker1,02_worker2}.log`.
- 21:3x: first data build stopped (GCV pilot picked the grid minimum, see Data) and discarded.
- 22:10-22:58: SILENT STALL (no error): data build + LaBraM finetuning + desktop apps filled the
  6 GB GPU; Windows (WDDM) pages GPU memory to RAM instead of failing, so both crawled. ~50 min
  lost. Fixes: data build alone, `torch.cuda.empty_cache()` per recording, per-worker GPU
  budget 1.6 -> 1.2 GB, stall watchdog (no new run in 15 min). Alone: ~8 s per recording.
- One transient Windows lock on a fresh .tmp.npy (antivirus / indexer) -> every rename now
  retries (`final_data.replace_retry`). Data done 23:07 (84 recordings, 13 GB).
- User (23:0x): (1) all across-subject runs first, then within-subject (chains
  `queue:across ... queue:within`); (2) graph-model epoch cap 100 -> 50, adaptive: best epoch
  >= 45 -> cap 60, >= 55 -> cap 75 (max) for future runs only (`state/max_epochs.json`, each
  run stores its cap). LaBraM finetuning keeps its 30.
- Revised estimate after the stall: ~11-14 h for all models (two workers share the GPU less
  well than assumed: ~1.2-1.4x, not 1.6x); the 50-epoch cap should take ~1-2 h off.
- 23:1x: workers relaunched (across chain, then within chain).
- User asked about patience: of the first 123 NN histories only 3 had a 11-14 epoch stretch
  before a new best (all across GAT; val loss 0.689-0.693 vs 0.693 = chance); patience kept 15
  for uniformity (user agreed).
- 00:1x: epoch cap raised 50 -> 60 (best epoch 50 in f-spfw_jafw-across/gat-static-dtf-s0).
- 00:3x: user reordered again: task-major. for task in (itfw_spfw, itfw_jafw, itfw_itbw,
  spfw_jafw): for cv in (across, within): for model in (lr, labram, gat, braingb, restrict,
  hgat, restrict_hgat). Running groups were finished completely (no job left midway): every
  unstarted group got a "hold" lock, the old workers finished their current group and exited,
  holds removed, new workers launched with chains `queue:cv:task`; new workers lock with
  `.lock2` (`final_run.LOCK_EXT`). Done before the reorder: all LR / LaBraM / GAT across.
- itfw_spfw across complete ~01:15 (BrainGB 4 min, restricted 3 min, HeteroGAT 15 min).
- Within-subject LR itfw_spfw at chance (bacc 0.44-0.58, mean output 0.50 everywhere: the
  validation-selected C is the smallest). POSITIVE CONTROL (scratch, not saved): same kernel-LR
  pipeline, case d, subject 01 vs 03, within split: test accuracy 1.00 (PLV and DTF) WITHOUT
  subject centring, 0.16-0.36 with it (expected: centring removes subject identity). Labels
  aligned (itfw 0 / spfw 1). -> pipeline and features are sound; the null is real: single-epoch
  connectivity carries strong subject information but no linear itfw / spfw signal after the
  subject mean is removed (unlike the pooled, recording-level estimates of schemes 30-47).
- 03:15 epoch cap raised 60 -> 75 (best epoch 55 in a-itfw_itbw-across/gat-avg-dtf-s2).
- **05:30 ALL DONE: 2012 / 2012 runs, 0 failures** (LR 212, LaBraM 96, BrainGB 432, GAT 636,
  HeteroGAT 636; incl. 140 restricted). Output 17 GB. Tables: `output/final/tables/` (61 CSVs,
  `python -m ncc_utils.final_tables`).
- Headline (preliminary, before writing the report): everything at chance. Mean bacc per model
  x task x regime 0.47-0.59; 23 / 768 cells above the binomial 95 % threshold (fewer than the ~38
  expected by chance alone); median best epoch 2 (4 runs >= 45). Pre-stimulus case e mean 0.504
  vs post-stimulus d 0.495. Best single cells 0.58-0.62, often LaBraM-frozen and twice on the
  PRE-stimulus span (itfw_spfw e: 0.62 across, 0.60 within) -> recording-level, not stimulus.
  Waiting for greenlight 2 before filling the LaTeX results.
- Greenlight 2 (user: "write them in minimal"): results written into
  `report_claude_minimal` only (abstract, descriptives, results, discussion, conclusion; 4 new
  figures in its assets: res_heatmap, res_per_subject, res_relation, desc_bands). Compiles,
  19 pages, no warnings. Plan / maximal results still pending (not requested yet).
