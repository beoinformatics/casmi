# EXPERIMENTS-g2 — second generation: SheetNet (from 8 Dec 2026)

Append-only log of the answer-sheet line of work, split from `EXPERIMENTS.md` (3,900 lines) on
8 Dec. Design in short (user, 8 Dec): the spectrum enters as the peak-difference matrix (peaks as
tokens, attention biased by mass differences); the output is the candidate molecule written in the
same mass units (its bond-cut pieces and one-cut containments, the "answer sheet"); a judge scores
each cell, candidates are compared by a likelihood ratio. Metrics: within-formula MRR@25 (0-1,
higher is better) on np_holdout / nplib_holdout and the paired gate vs Dcut (same 540 cached
queries and candidates); training monitor = held-out MRR vs 8 hard negatives (random ≈ 0.31).

## 2026-12-08 — "Answer sheet" output: a molecule written in mass units (casmi/sheets.py)

Design (user, 8 Dec): the spectrum enters as a set of integer-mass peak tokens with pairwise
differences (the B×B matrix, read sparsely by attention); the output is the molecule in the same
language: pieces from bond cuts (casmi.fragment, depth 2; identity = heavy-atom composition,
H-agnostic; ≥ 2 heavy atoms, ≥ 50 Da; ≤ 300 pieces) and one-cut containment cells (parent, child)
(≤ 800 per molecule). A cell judge MLP(h, e_piece[, e_piece]) scores any cell; a candidate's score
is the log-likelihood of its own cells against the cells of its window rivals.

Isomer resolution of the sheet (scripts/sheet_isomer_check.py; 1,482 isomer groups of 2–12 from
the 638k pool, 5,867 structures; share of structures with an identical twin in their group, lower
is better): sheet 0.131, Morgan-2 2048 bits 0.101, both 0.025. Pairs of 2: sheet 0.091 vs fp
0.026 (positional isomers have identical piece compositions); groups of 6–12: 0.154 vs 0.159.
The sheet's blind spot is the instrument's (positional isomers), the fingerprint's is different,
so the two are complementary (2.5 % twins under both). Sheets: median 174 pieces, 2,242 pairs
before the cap. Build of pool + train sheets started (scripts/build_sheets.py, 8 workers, ~2 h).
- 10:40 CET: builder sped up (numpy compositions, bit-mask subset checks, enumeration cap 2,000):
  250 → 108 ms per structure; build relaunched (822,207 structures = pool ∪ train, 8 workers, ~3 h,
  resumable parts of 20k in artifacts/sheets/parts). Written: casmi/models/sheetnet.py (peak-token
  transformer with signed mass-difference attention bias, precursor token as summary, piece
  embeddings from element counts + shared mass table, cell judge, SheetStore, group_cells,
  candidate_scores), scripts/train_sheetnet.py (set-mode sampler subclass with sheet-bearing hard
  negatives, listwise cross-entropy over true + hard negatives), scripts/eval_sheetnet.py (the
  within-formula gate on np_holdout / nplib_holdout against db_np, random-order reference).
  Smoke test chained on the first 20k sheets (build/smoke_sheetnet.log).
- 10:55 CET: smoke chain passed on the first 19,877 sheets (6,175 training structures with a
  sheet): 20 CPU steps, loss 7.17 → 6.55, holdout MRR vs 4 hard negatives 0.63 → 0.65; gate script
  runs (groups of 1 with the partial table, meaningless). First attempt was memory-killed beside
  the 8-worker build; fix: artifacts/library/{mz,intensity}.npy extracted from peaks.npz and
  memory-mapped by SpectralLibrary when present (library.py). Added carrier-neutralised bins:
  peak m/z minus the adduct's ion offset before integer binning (precursor token at the neutral
  mass, a piece at the same bin in every adduct / mode); the mass defect stays on the raw m/z.
- 11:25 CET: sheet build split across RunPod CPU pods (cpu3c-32-64, $0.96/h, ~1 part of 20k per
  minute vs ~5.5 min on the box): pod 1 parts 41→21, pod 2 parts 20→9, pod 3 parts 8→6, the box
  parts 0–5. Full-size CPU step timing (batch 32 × 9 candidates, ~176k cells): 35 s/step, so the
  GPU run it is. Pipeline integration written: casmi/models/sheet_scorer.py (SheetScorer,
  score_many: the top candidates of a molecule scored as one group; on-the-fly sheets for
  generated candidates), LearnedConfig.sheet_weight + LearnedRanker.sheet as a third z-sum rescore
  term on the same top set (learned.py; physics_rescore calls score_many when present),
  pipeline keys sheet_weight / sheet_model / sheets. Checked on a real window with the smoke
  checkpoint (6 isomers + an on-the-fly structure, 3 spectra): 1.1 s per call on CPU.

### 2026-12-08 (afternoon) — v0 / v1 gates: chance level within a formula

Training (RunPod, 6,000 steps each; held-out MRR vs 8 hard negatives from the ±10 ppm window,
higher is better, random ≈ 0.31): v0 (set draws of 1-4 spectra, mean summary, batch 48) best
0.614; v1 (one spectrum per example, scores summed over spectra at inference, ≥ 3-peak preference,
batch 96) best 0.683.

Gates, within-formula MRR@25 (higher is better):

| | np_holdout | nplib_holdout |
|---|---|---|
| random order | 0.191 | 0.280 |
| SheetNet v0 | 0.198 | 0.333 |
| SheetNet v1 | 0.216 | 0.345 |
| Dcut-d2_np8 (26 Nov gate) | 0.587 | 0.696 |

Paired gate v0 vs Dcut (same queries, Dcut's top-64 same-formula candidates; median group 34):
holdouts Dcut 0.522, SheetNet 0.219 (−0.303 [−0.343..−0.262]); Dcut + SheetNet z-term −0.133.

Diagnosis: the hard negatives were random window structures, mostly of another formula, so the
model learned the formula (precursor mass and large pieces give it away), not the structure. The
training monitor (0.6-0.7) measured that easy contrast. Fix for v2: 6 of 8 negatives from the same
formula (user), structures without an isomer skipped.

### v2 (started 8 Dec)

Changes vs v1: pieces carry H counts (true neutral mass; v2 table 1.60M compositions, median 292
pieces per molecule, cap 300); mass-defect-aware bins round(m (1 − 0.0006)) (user; masses within
0.15 Da of a bin edge 19.6 % → 0.8 % on the 638k pool); intensity quantile per peak token (user);
defect channel in the pairwise bias; cell → peak cross-attention (the judge previously saw only a
256-number summary); union-size normalisation + learned temperature; 6 of 8 same-formula
negatives; 15,000 steps. Peak cap stays 64 (user: 150 later).

Incident (15:19 CET): the v2 table's flat-array conversion was cut by the pod launcher's time cap
(row group 15 of 42, no `.done`), and I deleted `sheets_v2/sheets.parquet` as redundant during the
volume cleanup (it was the only complete copy). v2 training failed at start (missing ik14.npy).
Table rebuilt (cap 2.5 h); the v2 launcher now waits for the build's "done in N min" line.
Rule: nothing on the volume is deleted unless a completion marker confirms its replacement.
Cost ≈ 1.25 h wall clock, ≈ $1.5.

Volume cleanup (8 Dec, user OK): today's build intermediates and `fragevents_full` deleted
(15.8 GB; `artifacts/` 37 → 21 GB). RunPod cap raised to $3/h per pod (user).

v3 plan (user): molecule-aware pieces. Pieces store their atom sets; the 300-piece cap keeps the
most probable pieces by Dcut's bond-barrier table (not by size); piece embeddings from Dcut's GNN
(warm start) pooled over the piece's atoms plus cut-site attention; candidates scored by the
calibrated likelihood of their own cells. Breaks positional-isomer twins (13 % of pool structures
share their H-agnostic sheet with an isomer).

### 2026-12-08 (evening) — v2 / v3 training curves, infrastructure fixes, v4 table

Held-out MRR vs 1 + 8 hard negatives, 6 of 8 from the same formula (higher is better; random
≈ 0.31, formula-only ≈ 0.37). Molecules seen per step: v2 48, v3 32.

| v2 step | MRR | v3 step | MRR |
|---|---|---|---|
| 500 | 0.537 | 500 | 0.445 |
| 1000 | 0.574 | 1000 | 0.514 |
| 1500 | 0.612 | 1500 | 0.591 |
| 2000 | 0.641 (loss 1.429) | 2000 | 0.627 (loss 1.441) |
| | | 2500 | 0.645 |

Both clearly above formula-only level (v0/v1 never were): same-formula negatives teach isomer
discrimination. At equal molecules seen, v3 ≈ v2 (v3 0.591 at 48k vs v2 0.574 at 48k).

Infrastructure (8 Dec afternoon):
- False STOPPED: the runner's pid file sat on the network volume; a read error during a volume
  hiccup (15:07 UTC) reported STOPPED and the runner terminated v2 training and the v3 finalize.
  Fixed in scripts/runpod_train.py: pid file on the pod's local disk, a stop must be seen on two
  polls. Volume resized 60 → 100 GB (user).
- v3 cell indices were int16 (overflow above 32k piece slots per batch); fixed, job restarted on
  the same pod. v2 resume failed on torch.load's weights_only default; own checkpoints load with
  weights_only=False now.
- Memory logged per step (cgroup): v2 9.8 GB, v3 11.5 GB.

v4 (built, not trained): v3 with bond-GNN piece probabilities (bondgnn_v1, family-honest training;
casmi.sheets.BondGNNProb) instead of the barrier table. On phenyl glucoside the GNN ranks both sides
of the glycosidic cleavage (C6H11O5, C6H5O1) near the top; the table ranked an OH loss first.
Caveat: on 20 Nov the same GNN's better bond probabilities did not improve physics ranking.
Table build on a pod started 17:07 CET (build/sheets_v4_pod.log); launcher build/launch_sheetnet_v4.sh.

### 2026-12-08 17:40 — interim paired gate, v3 at step 5000 (monitor 0.753): chance level again

Within-formula MRR@25 (higher is better), same 540 cached queries and candidates as Dcut (Dcut's
top-64 same-formula window rows, median group 34): holdouts Dcut 0.522, SheetNet v3 0.224
(−0.298 [−0.337..−0.259]); np 0.190, nplib 0.241; Dcut + v3 z-term −0.111. v0 0.219, v1 0.228:
three very different models at the same level despite monitors of 0.61 → 0.75. Hypotheses:
(1) rival hardness (monitor rivals = random same-formula DB structures; gate rivals = plausible
candidates Dcut already ranks high); (2) a gate-path bug / no transfer to the validation compounds.
Diagnostic: score the same validation queries against 8 random same-formula rivals (monitor-style).

### 2026-12-08 18:00 — diagnosis: SheetNet memorises families, does not transfer

v2 paired gate (step 6000, monitor 0.715): holdouts 0.210 vs Dcut 0.522 (−0.311 [−0.352..−0.272]);
v0 0.219, v1 0.228, v3 (step 5000) 0.224 — all models at the same level.

Rival-set diagnostic, v3 step 5000, 341 holdout validation queries (scripts/diag_sheetnet_rivals.py;
MRR, higher is better):

| rivals | SheetNet real spectra | precursor only | Dcut | random |
|---|---|---|---|---|
| 8 random same-formula pool structures | 0.386 | 0.362 | – | 0.347 |
| 8 of the cached window (Dcut's top 64) | 0.395 | 0.351 | 0.743 | 0.314 |

Training-path check (scripts/diag_sheetnet_trainpath.py; 300 TRAINING structures through the same
SheetScorer, 8 random same-formula rivals): 0.635 with real instrument / energy, 0.608 with the
gate's defaults (random 0.314). The inference path works; the model does not transfer to compounds
whose relatives (Tanimoto ≥ 0.7) were excluded from training, and on those the spectrum hardly
matters. The training monitor (holdout by Murcko scaffold family) leaks near-relatives across
scaffolds and measured family recognition (user's suspicion, 8 Dec).

Suspected design reason: the judge sees the spectrum's global summary h next to the cell -> peak
cross-attention, so it can map "spectrum like family X" to "pieces of X" without checking peaks.
Proposed v5: judge without h (evidence only through cross-attention near the cell's mass), monitor
holdout = structures without a training relative at Tanimoto ≥ 0.7 (the validation rule), paired
gate at 2,000 steps. v4 table built (bond-GNN probabilities; 817,275 sheets) but not trained.

### 2026-12-08 20:40 — v2 and v3 final (15,000 steps), paired gate

Both runs had finished on their own before the stop request (v3 18:31 CET, v2 18:47 CET; pods
terminated by the runner). Paired gate on the pod: 509 queries, Dcut's top-64 same-formula window
(median group 34); within-formula MRR (0-1, higher is better); brackets = 95 % bootstrap interval.

| model | monitor MRR (leaky, 1+8) | np_holdout | nplib_holdout | holdouts (n 353) | sheet − Dcut | Dcut + sheet z − Dcut |
|---|---|---|---|---|---|---|
| Dcut | – | 0.508 | 0.529 | 0.522 | – | – |
| v0 | – | – | – | 0.219 | −0.303 | −0.133 |
| v1 | – | – | – | 0.228 | – | – |
| v2 (step ~13,500 best) | 0.783 | 0.198 | 0.235 | 0.222 | −0.299 [−0.336..−0.261] | −0.121 [−0.153..−0.088] |
| v3 (step 12,750 best) | 0.839 | 0.238 | 0.263 | 0.254 | −0.267 [−0.307..−0.229] | −0.099 [−0.130..−0.069] |

v3 gained +0.03 between step 5,000 (0.224) and the end; v2 none (0.210 → 0.222). Adding either as
a z-term hurts Dcut. Conclusion unchanged: family memorisation, no transfer. Models kept in
artifacts/models/sheetnet_v{2,3}/.

### 2026-12-08 20:50 — v5 = fine-tune of v3 without the judge's spectrum summary (pod)

Same data as v3; the change is the model: SheetNet2Config.judge_h = False feeds zeros where the
global spectrum summary h entered the judge (same weight shapes, so v3's checkpoint loads; equal to
cutting those inputs). Evidence then only comes through cell -> peak cross-attention. Fine-tune
from v3 step 12,750 (`--init`, fresh optimizer, lr 1e-4, 4,000 steps, otherwise v3's recipe).
Model selection/monitoring: the paired gate vs Dcut (validation queries, relatives excluded from
training) at steps 0, 1000, ..., 4000 on the pod (`--gate-every`; snapshots model_gate<step>.pt);
step 0 = v3 with h removed, no training. Launcher build/launch_sheetnet_v5.sh.
Also: casmi.models.sheetnet3.SheetStore3.add + SheetScorer compute v3 sheets on the fly (~120 ms
per structure), so the notebook needs no v3 table (037b prepared: 033a + v3 z-term, not shipped).

### 2026-12-08 21:05 — v5 step 1000 gate; cap check; on-the-fly check

v5 (v3 fine-tune, judge without the spectrum summary h), paired gate at step 1000: holdouts
SheetNet 0.245 vs Dcut 0.522 (v3 0.254); Dcut + sheet z −0.102. Leaky monitor 0.824 (v3 0.839).
Removing h changes neither number much -> h was not the memorisation route; the molecule side
(GNN / piece embeddings recognising training positives, which are almost never negatives) is now
the leading suspect. (Step-0 gate failed: scorer loaded physics_v1 barriers eagerly, absent on the
volume; fixed lazily + copied.)
Cap check (150 validation answers, barrier-ranked v3 sheets without cap): distinct pieces median
268, p90 499; 45 % exceed the 300 cap -> piece selection (barrier vs bond-GNN, v4) matters for
about half the molecules.
On-the-fly v3 sheets vs pod table, 120 queries: where all candidates had SMILES (42 queries) MRR
0.301 vs 0.300, 86 % identical ranks (rest: tie-breaks from different SMILES atom order); the
remaining coverage gap is the eval script's SMILES lookup in artifacts/db (7 % of window
structures only in db_np). CPU cost ~10 s/query (34 candidates).

## 2026-12-08 21:15 — design review: restart with controls, one part at a time

Why: v0–v5 added parts (difference-matrix encoder, defect bins, H pieces, cross-attention,
molecule-aware pieces, GNN warm start, barrier selection) without controls; the scaffold-family
monitor rose to 0.84 while the spectrum barely mattered on new compounds (blank spectrum 0.36 vs
real 0.39 vs random 0.35). The inference path is verified (training structures 0.63; on-the-fly
sheets = table). The problem is a training shortcut, not a code path. An independent code review
(fresh agent, no hypothesis given) runs in parallel; its findings go below.

### What each part is for, and the control that tests it

| part | purpose | control that must pass before the next part |
|---|---|---|
| sampler / negatives | the target: "which same-formula structure made this spectrum" | blank-spectrum MRR on the honest holdout ≈ random; same for training structures (no identity shortcut) |
| holdout | measure transfer | holdout = structures with no training relative at Tanimoto ≥ 0.7 (the validation rule), not scaffold families |
| composition pieces (v2) | the minimal spectrum ↔ piece model | honest-holdout MRR clearly above blank (real − blank > 0.05) |
| molecule-aware pieces + GNN (v3) | separate positional isomers | gain over composition pieces on the honest holdout, blank control still ≈ random |
| bond-GNN piece selection (v4) | better pieces for the 45 % of molecules above the 300 cap | gain over barrier selection on the honest holdout |
| paired gate vs Dcut | the deployment question | at the end of each rung, never as a training signal |

### Order

1. Sampler fix: negatives include other training structures of the same formula (every training
   structure is a positive in some rounds and a negative in others); honest Tanimoto holdout;
   blank-spectrum control logged at each eval (holdout and training structures).
2. Rung 1: composition pieces only (v2 table, no GNN), from scratch, short run (~3k steps), with
   controls. Stop the line if real − blank ≤ 0.02 on the honest holdout.
3. Rungs 2–3 (v3 pieces, then v4 selection) only after rung 1 passes.

Expectation (calibrated): a restart beating Dcut before the 12 Dec freeze is unlikely (< 20 %);
the aim is a clean answer to "does the spectrum carry transferable signal in this representation".

### 2026-12-08 21:30 — independent code review (fresh agent) + my verification; v5 gates

v5 paired gate, holdouts (within-formula MRR, higher better; Dcut 0.522): step 1000 0.245, 2000
0.265, 3000 0.254 (v3 0.254); leaky monitor 0.824 -> 0.837. Flat: removing h does nothing.

Review findings, with my check:
1. Monitor easier than the gate (CONFIRMED in code, train_sheetnet.py:55-63): 2 of 8 negatives come
   from the whole mass window (different formulas, rejectable from the precursor alone), and pads
   draw from any sheet; the gate is same-formula only, against Dcut's top window.
2. Train/inference input mismatch: gate passes energy unknown + timsTOF; 86 % of training spectra
   have a known energy, 60 % are not timsTOF. Measured effect is small: training structures 0.635
   with real inputs vs 0.608 with gate defaults (diag_sheetnet_trainpath). Not the main cause.
3. Scaffold holdout leaks: 12 % of holdout structures have a training relative at Tanimoto ≥ 0.7
   (agent's sample; validation 0 % by construction); holdout is mostly drug-like enveda-180.
4. BUG (CONFIRMED, train_sheetnet.py:285): p_train overwritten by uniform, so e180_weight and
   family_power never applied in any SheetNet run; drug-like enveda-180 (66 % of training
   structures) trained at full weight.
5. "Different barrier tables on the fly vs table": WRONG — the physics_v1 and peakatom_Dcut_d2_np8
   barrier files are byte-identical (cmp, 8 Dec).
6. Ties count for the positive (strict >), pads can equal the positive: small monitor inflation.
7. Identity shortcut (my route-2 hypothesis): the agent's sample shows 74 % of same-formula
   negatives are themselves training structures, so "recognise the training positive" has little to
   gain -> my hypothesis is weakened; not measured directly (blank control on training structures).
8. Design gap: cross-attention has no null slot and the score never penalises unexplained peaks;
   isomers share most piece compositions, so little of the spectrum separates them.
Fixes proposed for the restart (not yet approved): same-formula-only negatives (no window/pad fill), honest
Tanimoto holdout, controls at every eval (blank spectrum, spectra shuffled across the batch),
restore p_train, train with energy/instrument randomly "unknown" (~30 %), null key in
cross-attention + explicit unexplained-peak term.

### 2026-12-08 21:45 — v5 final; do composition sheets separate isomers?

v5 step 4000 gate: holdouts 0.260 (steps 1000/2000/3000: 0.245/0.265/0.254; v3 0.254). Flat;
the spectrum summary was not the problem. Stopped here (pod terminated by the runner).

Composition sheets (casmi.sheets.sheet, with H, cap 300) of the answer vs Dcut-window rivals, 40
queries, 1,962 pairs: piece-set Jaccard median 0.40 (p25 0.29, p75 0.53); identical sheets 0 %;
pieces differing median 189. Dcut's top-5 rivals: Jaccard 0.51, 125 pieces differ. So the
candidate side is not information-starved against realistic rivals (the 13 % identical-twin rate
in the pool is mostly positional isomers, which rarely reach the top of Dcut's window). Dcut uses
the same depth-2 bond-cut fragments and reaches 0.52, so the representation can carry ≥ 0.5; the
failure is learning / transfer, not missing information.

### 2026-12-08 21:46 — restart rung 1 launched (build/launch_sheetnet_r1.sh)

Composition pieces (v2 table, SheetNet2, no GNN), from scratch, 3,000 steps, batch 48. Training-setup
fixes (scripts/train_sheetnet.py): negatives same formula only (positives need >= 8 isomers with a
sheet: 189k structures), Tanimoto holdout (1,500 structures; training structures >= 0.7 to any of
them dropped), sampling weights restored (enveda-180-only 0.5; the uniform overwrite removed),
energy set unknown for 30 % of training spectra, ties count against the truth, controls at each
eval (holdout real / blank / shuffled spectra; training structures real / blank), paired gate
every 1,000 steps. Pass rule: holdout real − blank > 0.05; stop the line at ≤ 0.02. The model
changes from the review (null slot in cross-attention, unexplained-peak term) wait for rung 1b.
Local smoke (v1 table, 4 CPU steps): all paths run.

### 2026-12-08 22:15 — rung 1 result (to step 2,500); rung 2 launched

Rung 1, honest monitor (MRR vs 1 + 8 same-formula negatives, random 0.314; ~380 examples per eval):
holdout real 0.363 (step 250) -> 0.504 (2,000) -> 0.499 (2,500); blank 0.36–0.38 throughout;
shuffled 0.32–0.34; training structures real 0.505, blank 0.358. Real − blank +0.13: PASS — the
spectrum carries transferable signal, no train/holdout gap.
Paired gate (holdouts, n 353; Dcut 0.522): step 1,000 0.212, step 2,000 0.213; Dcut + sheet z
−0.096 / −0.114. Composition evidence separates random isomers but not Dcut's top rivals (chosen
because they explain the same peaks).
Rung 2 (build/launch_sheetnet_r2.sh, 22:17 CET): v3 arch + v3 table (molecule-aware pieces, GNN
warm-started from Dcut as in v3), rung 1's training setup and controls, batch 32, 4,000 steps.
Rung 1 final (step 3,000): honest holdout real 0.502, blank 0.373, shuffled 0.329; training real
0.504 / blank 0.368. Gate holdouts 0.207 (Dcut 0.522; Dcut + sheet −0.113). Plateau from ~1,750.

### 2026-12-08 23:10 — rung 2 final; path test: no code-path bug

Rung 2 (molecule-aware, from Dcut-warm GNN, rung 1 setup), honest holdout MRR (random 0.314):
step 1,000 0.541 / 2,000 0.645 / 3,000 0.686 / 4,000 0.701; blank 0.43–0.45; shuffled 0.35–0.39;
real − blank +0.255; training structures 0.768 (blank 0.509). Gate holdouts 0.215 / 0.206 / 0.217
(Dcut 0.522; Dcut + sheet −0.12..−0.13). Monitor 0.36 -> 0.70 while the gate moved < 0.01.
Path test (scripts/diag_sheetnet_paths.py, CPU pod, same 256 honest-holdout examples): trainer
path 0.701, production SheetScorer path 0.701 (0 % of ranks differ), production with the gate's
defaults (raw library spectrum, timsTOF, energy unknown) 0.663. No code-path bug; defaults cost 0.04.
Remaining: validation queries vs rival hardness -> diag_sheetnet_rivals (random8 / window8) on r2.

### 2026-12-08 23:25 — where does rung 2 lose it? (diag_sheetnet_paths, CPU pod)

Rung 2, MRR vs 1 + 8 same-formula negatives (random 0.314):
- honest holdout by chemistry: enveda-180-only structures 0.737 (n 184), other libraries 0.609 (n 72);
- validation answers scored exactly like the monitor (library spectrum of the gate's query row,
  trainer-style negatives from the sampler, trainer code path, timsTOF / energy unknown):
  real 0.342, blank 0.306 (n 259; 127 skipped: no sheet or < 8 isomers);
- the gate's queries against 8 random pool isomers (diag_sheetnet_rivals): 0.372 (random 0.347);
  against 8 of Dcut's window: 0.373 (Dcut 0.743).
So the validation compounds fail on every path and rival set; chemistry (drug-like vs other)
explains 0.13 of the gap, not the rest (0.61 -> 0.34). Candidate explanation: validation
structures lose their whole neighbourhood (13,607 relatives excluded for ~410 answers, ~33 each:
dense natural-product families), while honest-holdout structures lose 0.7 relatives each — the
honest holdout tests "new compound", validation tests "new family". Dcut, trained under the same
exclusion, still transfers (0.52 within formula).

### 2026-12-08 23:45 — rung 2b launched (build/launch_sheetnet_r2b.sh)

Rung 2 + (1) np_tune monitor at every eval, used for checkpoint selection (101 np_tune answers
with a sheet and >= 8 isomers; library spectrum of the gate query row, trainer-style negatives,
timsTOF / energy unknown; np_holdout and nplib_holdout untouched), (2) family holdout (500 seeds +
their Tanimoto >= 0.7 relatives held out, a second ring dropped from training; smoke: 100 seeds ->
154 structures, so training families are small), (3) no Dcut warm start, molecule-side feature
dropout 0.2 (pooled atom + cut features), (4) 32 peaks instead of 64. 4,000 steps, batch 32.

### 2026-12-08 23:48 — rung 2b stopped at step ~1,300 (user: save money); ±H comb finding

Rung 2b evals (MRR vs 1 + 8 same-formula negatives, random 0.314; family holdout / training /
np_tune, real vs blank): step 250 0.374/0.371, 0.383/0.375, np 0.320/0.316; 500 0.397/0.392,
0.346/0.335, np 0.251/0.257; 750 0.391/0.370, 0.361/0.345, np 0.341/0.308; 1,000 0.419/0.375,
0.395/0.352, np 0.326/0.290; 1,250 0.463/0.366, 0.449/0.353, np 0.361/0.301. Gate step 1,000:
0.197 (Dcut 0.522). Early molecule prior points the wrong way on natural products (np blank
below random); spectrum signal on np_tune +0.06 at 1,250 (n 101, noise ~0.05). Checkpoints stay
on the volume (artifacts/models/sheetnet_r2b/).
Learned cell -> peak attention bias by rounded mass distance is flat in every model (r1, r2, v3:
0 / 1 / 2 / 3 Da within 0.1–0.5 logits): no model learned to look at its own mass ± H. Matching
runs through learned mass embeddings (a lookup over masses) — plausible reason the spectrum
signal does not transfer to new natural-product families. Next (rung 3): explicit ±H comb
evidence per cell (peak at piece + k·H, k = −1..+3: intensity quantile, ppm error; pairs: the
neutral loss), fed to the judge beside the attention output; keep the 2b setup.

### 2026-12-08 23:51 — rung 3 launched: explicit ±H comb evidence (build/launch_sheetnet_r3.sh)

SheetNet2Config.comb: per cell, for k in (−1, 0, 1, 2, 3), the best fragment peak at anchor + k·H
(neutral masses, tolerance 20 ppm, at least 3 mDa): match strength 0.5 + 0.5 × intensity quantile
(0 = no peak) and closeness 1 − |error| / tol; diagonal cells use the piece mass, pair cells both
the child and the parent; concatenated to the judge input (no attention involved). Unit check on
a real molecule: a k = +1 base peak gives 1.0 at k = +1, a weak k = 0 peak 0.5 at k = 0, pieces
without peaks 0 (first version dropped the weakest peak as quantile 0 = precursor marker; fixed
with −1 for precursor tokens). Rest = rung 2b (np_tune monitor, family holdout, no warm start,
molecule dropout 0.2, 32 peaks), 4,000 steps.
Rung 3 evals (family holdout real/blank, training real/blank, np_tune real/blank; random 0.314):
250 0.629/0.331, 0.676/0.342, np 0.493/0.359; 500 0.755/0.322, 0.810/0.328, np 0.513/0.279;
750 0.812/0.356, 0.815/0.335, np 0.542/0.372; 1,000 0.825/0.323, 0.833/0.345, np 0.491/0.309.
GATE step 1,000 (within-formula MRR, Dcut window): holdouts SheetNet 0.372 vs Dcut 0.522 (every
earlier SheetNet 0.20–0.26); np_holdout 0.333, nplib_holdout 0.392; Dcut + sheet z − Dcut:
holdouts −0.027 [−0.060..+0.005], nplib −0.011 [−0.053..+0.034], np_holdout −0.059. First SheetNet
whose gate moves: the explicit ±H comb is the missing piece.
Rung 3, step 1,250–2,000: family holdout 0.836 / 0.811 / 0.817 / 0.849 (blank 0.30–0.35); np_tune
0.517 / 0.592 / 0.523 / 0.616 (blank 0.33–0.37). GATE step 2,000: holdouts SheetNet 0.400 vs Dcut
0.522; np_holdout 0.365, nplib 0.418, np_tune 0.417; Dcut + sheet z − Dcut: holdouts −0.011
[−0.045..+0.019], nplib −0.004, np_holdout −0.026, np_tune −0.017. Still rising (0.372 -> 0.400).
Rung 3, step 2,250–2,750: family holdout 0.835 / 0.849 / 0.864; np_tune 0.605 / 0.610 / 0.642.
Rung 3 step 3,000: family holdout 0.861 (blank 0.374), np_tune 0.641 (blank 0.370). GATE: holdouts
SheetNet 0.426 vs Dcut 0.522; np_holdout 0.392, nplib 0.444, np_tune 0.418; Dcut + sheet z − Dcut:
holdouts +0.004 [−0.027..+0.036], nplib +0.011 [−0.030..+0.050], np_holdout −0.010, np_tune −0.009.
Gate 0.372 -> 0.400 -> 0.426 (steps 1k/2k/3k); first non-negative combined delta.
Rung 3 final (step 4,000; LR cosine to 0): family holdout 0.857 (blank 0.367), training 0.865,
np_tune 0.652 (blank 0.396; best 0.664 at 3,250 = saved model.pt). GATE step 4,000 (final weights):
holdouts SheetNet 0.438 vs Dcut 0.522; np_holdout 0.393, nplib 0.460, np_tune 0.442; Dcut + sheet z
− Dcut: holdouts +0.011 [−0.020..+0.044], nplib +0.017 [−0.025..+0.059], np_holdout −0.001,
np_tune −0.009. Gate per 1,000 steps: 0.372 / 0.400 / 0.426 / 0.438 — still rising at the end
of a cosine schedule -> a longer run is the obvious next step.

### 2026-12-09 00:40 — "Tally" (name for SheetNet rung 3); LB probes 037c / 037d; continuation r3b

User named the model line: Tally (a tally sheet of the candidate's fragments ticked off against
the peaks). LB probes shipped 00:39 CET (build/ship_037c.sh): 037c = 033a + Tally window rescore
(z weight 1), 037d = Tally alone orders the top-64 window (weight 1000); model folder
artifacts/models/sheetnet_r3s (step 3,250, np_tune-selected); sheets computed on the fly in the
notebook. Continuation r3b (build/launch_sheetnet_r3b.sh, 00:41 CET): init from rung 3's final
weights, fresh cosine schedule lr 2e-4, 6,000 steps, gates every 1,000 (step 0 = rung 3 final).
r3b (Tally continued; fresh cosine, lr 2e-4): gate step 0 = 0.438 (reproduces rung 3 final);
step 1,000 0.420 (Dcut + sheet −0.003); evals 250–1,750 family holdout 0.84–0.87, np_tune 0.57–0.65.
LB probe shipping: the 640 MB models re-upload stalled at ~40 kB/s (slow uplink) -> Tally model in
a separate private dataset bindewald/casmi26-tally (sheets/sheetnet_r3s, 15 MB; linked by the
notebook's sheets/ hook); cfg sheet_model sheets/sheetnet_r3s/model.pt. Multi-line cfg JSON broke
the notebook's CFG line -> compact JSON. Kernels casmi26-inference-037c / -037d v1 pushed 01:07 CET.
r3b step 3,000 gate: holdouts 0.435 (Dcut + sheet +0.011 [−0.018..+0.041]); step 3,500 np_tune 0.715
(best), family holdout 0.891. Queued r4 (build/launch_sheetnet_r4.sh): init from r3b final, 16
same-formula negatives with half the most similar isomers (--near-frac 0.5, Tanimoto), positives
need >= 16 isomers (161k training structures; np_tune monitor 91 answers; random MRR 0.202).
037c/037d commit runs failed twice: (1) sheet_model/sheets not popped before BaselineConfig
(fixed in pipeline.py; local 2-molecule pipeline smoke OK, Tally changes 21–24 of 25 positions at
weight 1000); (2) the notebook's sheets/ hook looks one level deep but datasets mount at
/kaggle/input/datasets/<user>/<slug>/ -> cfg uses the absolute model path. v3 pushed.
r3b step 4,000 GATE: holdouts Tally 0.455 vs Dcut 0.522; nplib 0.478, np_holdout 0.410; Dcut + Tally z
− Dcut: holdouts +0.024 [−0.006..+0.056], nplib +0.041 [+0.002..+0.081] (first interval above 0),
np_holdout −0.011. Evals 3,750 / 4,000: family holdout 0.890 / 0.884, np_tune 0.684 / 0.666.

### 2026-12-09 01:45 — Tally v2 built (t2), queued beside r4

SheetNet2Config: energy_judge (per cell: CE/50 or 0, unknown flag, piece log w/10, CE × log w; pair
cells use the child's log w), step_k (pair cells: best peak pair with m_a − m_b = step loss + k·H,
strength 0.5 + 0.5 min quantile, closeness), annot_head (training only: piece embedding + spectrum
summary -> "piece shows up as a peak", label from the comb at k −1..+3; BCE weight 0.3 on the
true candidate's diagonal cells). Ctx carries per-row CE. --init grows judge layers with zero
columns for new inputs. Unit check: zero columns reproduce the r3s scores exactly; planted step
pair found (0.75 / 1.0), wrong loss 0; annotation loss backpropagates.
t2 (build/launch_sheetnet_t2.sh) and r4 both start from r3b's final weights with 16 same-formula
negatives (half most similar): r4 vs t2 isolates the three features. LB rule (user, 9 Dec): no
probes for minor updates; submit when Dcut + Tally ≥ +0.03 on holdouts with the interval above 0.
r3b steps 4,250–5,000: family holdout 0.884 / 0.893 / 0.894 / 0.885; np_tune 0.693 / 0.702 / 0.711 /
0.708. GATE 5,000: holdouts 0.453 (np_holdout 0.431, nplib 0.464); Dcut + Tally − Dcut +0.026
[−0.005..+0.058] (np_holdout +0.010, nplib +0.033). t2 launcher restarted (argparse needs
--step-k=-1,0,1; a running bash script keeps the old file after sed -i).
r4 cancelled 9 Dec (user: revisit later); launcher killed before it started a pod.
r3b final (step 6,000; 01:40 CET): family holdout 0.888, np_tune 0.707 (best 0.715 at 3,500 =
saved model.pt). GATE 6,000: holdouts Tally 0.457 vs Dcut 0.522 (np_holdout 0.430, nplib 0.471);
Dcut + Tally − Dcut +0.026 [−0.005..+0.058] (np_holdout +0.006, nplib +0.036). Plateau from
step 4,000 (0.455 / 0.453 / 0.457).
Notebook path verified (commit runs v4, 12 molecules, 0 errors; held, not submitted): 037c 33.8 s
per molecule, 037d 43.9 s per molecule (Kaggle CPU; ~400 molecules -> ~3.8–4.9 h, inside 9 h).
The Tally model resolves from bindewald/casmi26-tally (pipeline search fallback for extra datasets).
r3b final gate on the saved best (model.pt, step 3,500, np_tune-selected): holdouts Tally 0.439;
Dcut + Tally − Dcut +0.028 [−0.003..+0.060]; nplib +0.044 [+0.002..+0.085]; np_holdout −0.004.
Tally v2 (t2) started 01:44 CET on an RTX 4090 ($0.89/h); init grew judge_diag/judge_pair layer 0,
new annotation head.
t2 first attempt: CUDA out of memory on the 4090 (17 candidates × batch 32), died after the step-0
gate (which reproduced r3b: 0.457, +0.026). Relaunched 01:50 CET with the user's budget (RunPod
credit $1.20): batch 16, 4,000 steps, gates at 2,000 and 4,000 only (--gate-zero off), evals every
500, pod cap 1.1 h.
t2 (batch 16, 16 negatives half near, energy + step comb + annotation loss), MRR vs 1 + 16
(random 0.202): step 500 family holdout 0.798 (blank 0.231), np_tune 0.467 (blank 0.171); 1,000
0.791 / np 0.432.
t2 GATE 2,000: holdouts 0.453 (= r3b 0.457); Dcut + Tally +0.028 [−0.002..+0.060], nplib +0.042.
Prepared (not launched; needs a RunPod top-up): Tally-L, build/launch_sheetnet_tl.sh — 12.4 M
params (d 384, 6 encoder + 6 GNN layers, judge 384, cross 96; Tally v2 is 4.4 M), all v2 features,
from scratch, 16 negatives half near, batch 32, 8,000 steps, gates at 4,000 / 8,000, 48 GB+ GPUs.
t2 final (step 4,000): family holdout 0.825 (blank 0.277), np_tune 0.451 (blank 0.160; best 0.475
at 1,500 = saved model.pt), vs 1 + 16 (random 0.202). GATE 4,000: holdouts Tally 0.455 (np_holdout
0.426, nplib 0.469); Dcut + Tally − Dcut +0.024 [−0.006..+0.056] (np_holdout +0.023, nplib +0.024).
Same level as r3b (0.457, +0.026); the gain moved from nplib (r3b +0.036..+0.044) towards
np_holdout (r3b ≈ 0) — within noise. In this short batch-16 fine-tune the three features plus
16 near negatives do not lift the gate overall.
037e (033a + Tally r3b best beside Dcut) shipping with auto-submit (user, 02:20 CET).
037e submitted 02:37 CET (ref 59576102); commit run 50.2 s/molecule, 0 errors.
- 09 Dec 07:16 CET: Tally-L launched (build/launch_sheetnet_tl.sh): 12.4 M params, from scratch, all v2 features, 16 negatives half near, batch 32, 8,000 steps, gates at 4,000 and 8,000, cap 2.5 h.
- 09 Dec 08:48 CET: Tally-L launcher lost ssh to the pod at ~step 4,800 (08:27–08:41 CET); trainer kept running on the pod. Launcher killed (SIGKILL, pod kept); build/tl_finish.sh follows the pod log, pulls model.pt + gates, terminates the pod (hard stop 10:20 CET). Gate step 4,000: holdouts Dcut+Tally-L − Dcut +0.002 [−0.028..+0.031] (np_holdout −0.002, nplib +0.004); Tally-L alone 0.438. np_tune monitor 0.430 → 0.474 by step 5,500. Note: runpod_train.py never pulled SheetNet checkpoints mid-run (pull trigger expects lines starting '{"step"' or 'epoch ').
- 09 Dec 09:23 CET: Tally-L finished 8,000 steps. Gate step 8,000 (last weights): holdouts Dcut+Tally-L − Dcut **+0.035 [+0.007..+0.063]** (np_holdout +0.015 [−0.028..+0.060], nplib +0.045 [+0.009..+0.081], np_tune +0.012); Tally-L alone 0.470 (r3b best 0.439, t2 0.455). First SheetNet run to meet the LB rule (≥ +0.03, interval above 0). np_tune monitor best 0.485 at step 6,000 (model.pt); gated weights = model_gate8000.pt. Pulling both, then terminating the pod (build/tl_pull.sh).
- 09 Dec 09:24 CET: Tally-L files pulled to artifacts/models/sheetnet_tl (model_gate8000.pt = gated step 8,000; model.pt = np_tune best step 6,000); pod terminated 09:24 CET. Pod time 07:16–09:24 CET ≈ 2.1 h × $2.69 ≈ $5.70.
- 09 Dec 09:34 CET: 037e (033a + Tally r3b beside Dcut) scored LB 0.371 vs 033a 0.382 (−0.011, within noise).
- 09 Dec 11:07 CET: 037f shipping (033a + Tally-L step 8,000 beside Dcut; casmi26-tally new version; build/ship_037f.sh auto-submits on a clean commit run).
- 09 Dec 11:42 CET: 037f commit run v1 ERROR: Kaggle code dataset stale (SheetNet3Config lacks energy_judge). Refreshing casmi26-code, re-shipping (build/ship_code_037f.sh).
- 09 Dec 11:58 CET: 037f submitted (ref 59597707, kernel v2; commit run 57.2 s/molecule, 0 errors).
- 09 Dec 12:39 CET: local paired gate (on-the-fly sheets, CPU) for r3b gave holdouts +0.043 vs pod +0.028: an artifact. 2,024 window candidates (7 % of non-answers, 0 answers) are not in artifacts/db/candidates.parquet, so the evaluator has no SMILES, the sheet score is NaN, and those decoys drop out (rank last for Tally alone; z 0 in the blend). Pod (sheets_v3 table) scores all candidates; use pod gates only. Local Tally-L scoring OOM-killed (11 GB container).
- 09 Dec 13:04 CET: Tally-L2 gate step 4,000 (EMA weights): holdouts Dcut+Tally − Dcut **+0.041 [+0.011..+0.070]** (np_holdout +0.034 [−0.007..+0.075], nplib +0.045 [+0.008..+0.083], np_tune +0.013); Tally alone 0.470 (np_holdout 0.448 vs Tally-L 0.422). Monitor: holdout MRR 0.822, np_tune 0.505 (both best).
- 09 Dec 13:50 CET: Tally-L2 best (step 5,000, np_tune monitor 0.525) side gate on pod: holdouts +0.041 [+0.012..+0.071]; np_holdout +0.038 [−0.001..+0.078]; nplib +0.043 [+0.006..+0.084]; np_tune +0.019; Tally alone holdouts 0.478 (np_holdout 0.461). np_tune monitor after step 5,000: 0.512, 0.496 (falling while holdout loss improves).
- 09 Dec 13:58 CET: side gates on the TL2 pod reproduce Tally-L (+0.035) and r3b (+0.028) exactly; per-candidate scores saved (side_*_scores.parquet). Tally-L2 stopped at ~step 6,300 (past its np_tune best). Tally-L3 launched (build/launch_sheetnet_tl3.sh): init Tally-L2 best, lr 1e-4, 6,000 steps, EMA-teacher mining, softmax sampling T 1, pool 64 -> keep 16 (8 mined + 8 random), gates every 2,000.
- 09 Dec 14:01 CET: blend sweep (scripts/blend_sweep_sheet.py, pod scores): Dcut z + w × Tally-L2-best z. np_tune picks w 0.6 (+0.032); holdouts at w 0.6 **+0.052 [+0.028..+0.077]** (np_holdout +0.038 [+0.003..+0.072], nplib +0.059) vs w 1 +0.041. Flat over w 0.35–0.75; w ≥ 1.25 worse. Ensembles (TL2+r3b, all 3) add nothing over TL2 alone at the tuned weight (+0.047..+0.054). Same weight on Tally-L: w 0.5 +0.045 vs w 1 +0.035.
- 09 Dec 14:03 CET: 037g shipping (033a + Tally-L2 best, z weight 0.6; build/ship_037g.sh).
- 09 Dec 14:57 CET: 037g submitted (ref 59604889; commit run 37.2 s/molecule, 0 errors).
- 09 Dec 15:46 CET: Tally-L3 step 2,000 gate: w 1 holdouts +0.033 (np_holdout +0.022); w 0.6 +0.045; rank average +0.055 [+0.028..+0.081] (np_tune +0.048, np_holdout +0.050). Tally-L2 best: w 0.6 +0.052, rank average +0.056. Level; rank averaging is the best fusion for both models. Monitor step 2,500: holdout MRR 0.837 (best), np_tune 0.542.
- 09 Dec 15:59 CET: Tally v3 code: comb2 on diagonal cells (extra H multiples + 15 named neutral losses from each piece; NEUTRAL_LOSSES in sheetnet2.py; appended last so partial init keeps old columns), --np-weight alpha (sampling weight x exp(alpha x NP-likeness), artifacts/library/np_score.parquet from RDKit NP_Score; library median -1.31, 6.7 % > 1; alpha 0.6 -> 31 % of sampling mass on NP-like). Launcher build/launch_sheetnet_tl4.sh (needs a RunPod top-up).
- 09 Dec 17:51 CET: Tally-L3 pod qsk33sgj3q4akd vanished (~16:05 CET, last log step 2,750; the launcher's poll hung until its 3.5 h cap at 17:49, then 'connection refused'; RunPod lists no casmi-train pod): most likely stopped by RunPod when the balance ran out. Step-3,000 eval/gate never ran. Kept locally: model.pt (np_tune best, step 2,000), model_gate2000 (+ scores), model_last (step 2,500). Launcher and stop script killed.
- 09 Dec 18:10 CET: runpod_train.py poll ssh timeout 600 -> 90 s (the TL3 launcher hung 1 h 44 min on a dead pod). Tally-L4 launched: init Tally-L3 step 2,000, 4,500 steps, lr 1e-4, EMA-teacher mining pool 64 T 1, np-weight 0.6, comb2 k=-2 + 15 neutral losses, gates every 2,000 + final, cap 4 h.
- 09 Dec 18:25 CET: Tally-L3 recovered from the shared volume: the pod kept training after the launcher lost contact and died at ~16:48 CET right after the step-4,000 gate. Monitor: holdout MRR 0.843 / loss 0.634 (step 4,000), np_tune 0.545 / 0.548 / 0.565 at 3,000 / 3,500 / 4,000 (best ever). Gate step 4,000 (w 1): Tally alone holdouts 0.486 (np_tune 0.504, best ever); Dcut+Tally − Dcut +0.032 [+0.004..+0.061] (np_holdout +0.017, nplib +0.040, np_tune +0.033). Pulled to artifacts/models/sheetnet_tl3_vol. Tally-L4 initialised from this step-4,000 checkpoint.
- 09 Dec 18:27 CET: RETRACTION: rank averaging's +0.055 was a tie artefact. Equal-weight rank sums tie the answer with a rival in ~30 % of queries and eval_sheetnet_paired.rr counts ties in the answer's favour. With expected reciprocal rank under random tie-breaking: TL2best rank average +0.025 [−0.001..+0.051], TL3 s4000 +0.019; z-sum w 0.6 unaffected (TL2best +0.052, TL3 s4000 +0.039). 037h (rank fusion) dropped. TL3 step 4,000 at w 0.6: holdouts +0.039 vs TL2 best +0.052, np_tune equal (+0.032): TL2 best stays the ship model.
- 09 Dec 18:35 CET: Tally-L4 launcher race: my first 'kill' hit a wrapper subshell, so the original launcher kept retrying and got pod 78dz26zzfdnrk4 (RTX PRO 6000) at 18:21 — the live run (log build/sheetnet_tl4_attempt0.log). The helper's duplicate A100 pod u0k5xqcojkuywz stopped at 18:33 (both wrote to the same volume dir) and was terminated; the duplicate launcher killed. Pod cost of the mess ≈ $1.
- 09 Dec 18:44 CET: --comb-rel (user, 9 Dec): per comb offset the matched peak's sqrt(I / I_base) beside the quantile (Ctx.trel; diag: comb_k + comb2 offsets, pair: child + parent comb_k; appended last, +21 / +10 judge columns at Tally-L4 widths). Smoke-tested (shapes, partial init, toy match, summarise paths). Launcher build/launch_sheetnet_tl5.sh (init Tally-L4 best) for the next run.
- 09 Dec 19:36 CET: Tally-L4 gate step 2,000 (w 1): Tally alone holdouts 0.493 (best ever; np_holdout 0.452, nplib 0.514, np_tune 0.507); Dcut+Tally − Dcut +0.037 [+0.007..+0.066] (np_holdout +0.021, nplib +0.045, np_tune +0.033). Monitor: holdout MRR 0.845 / loss 0.613 (best), np_tune 0.554 (start 0.565).
- 09 Dec 20:03 CET: explained-intensity analysis (scripts/explained_intensity.py, 508 gate queries, 1,146 spectra, top-32 peaks, 20 ppm, decoy = other answer of closest mass, different formula). np_tune/np_holdout intensity share: exact pieces 29-31 % (decoy 8-10), pieces ±H/−2H cumulative 58-59 % (decoy 21-25), + 15 losses 81-82 % (decoy 43-49), + any subformula 87-89 % (decoy 73-75); unexplainable 11-13 % (decoy 25-27). Loss matches among piece-unexplained intensity: 53-56 % true vs 31-36 % decoy (about half the loss matches are chance at 20 ppm x 12k targets). nplib lower throughout (45 / 66 / 81 %).
- 09 Dec 20:34 CET: 037f (033a + Tally-L, w 1) scored LB 0.384 (033a 0.382, 037e 0.371): best own score by 0.001, within noise.
- 09 Dec 20:54 CET: Tally-L4 gate step 4,000 (w 1): Tally alone holdouts 0.491 (np_holdout 0.465, nplib 0.504, np_tune 0.501); Dcut+Tally − Dcut +0.048 [+0.020..+0.076] (np_holdout +0.026, nplib +0.059, np_tune +0.041). Monitor np_tune 0.531 (start 0.565), holdout MRR 0.845.
- 09 Dec 21:07 CET: Tally-L4 finished 4,500 steps. Final gate (w 1): Tally alone holdouts 0.491; Dcut+Tally − Dcut +0.048 [+0.021..+0.077] (np_holdout +0.025, nplib +0.060, np_tune +0.041) = same as step 4,000. Monitor final: holdout MRR 0.848 / top-1 0.742 (series best), np_tune 0.528 (start 0.565). np_tune-best checkpoint = step 2,000. Verdict: NP weight 0.6 + −2H + 15-loss comb: neutral on the gate at w 0.6 (+0.046 vs TL2 best +0.052), slightly positive at w 1, np_tune monitor down. Launcher downloading, then terminates the pod.
- 09 Dec 21:17 CET: Tally-L4 pod 78dz26zzfdnrk4 terminated 21:17 CET (2 h 56 min, ≈ $7.90 + ≈ $1 for the duplicate-pod mess). Files in artifacts/models/sheetnet_tl4 (model.pt = step 2,000 np_tune best; gates 2,000 / 4,000 / 4,500 with scores).
- 09 Dec 21:30 CET: fragmentation measurement batch (scripts/frag_measurements.py, logs build/frag_measurements.log, tables build/frag_meas_*.parquet). A tolerance: pieces±H excess (np_holdout/np_tune) 25.7/25.9 at 5 ppm, 34.4/31.2 at 10, 38.8/33.1 at 20 -> 20 ppm keeps the most signal; the loss class adds ~0 net excess at 20 ppm (true +21, decoy +22) but per-loss conditional hit rates are 2-4x chance for H2O (23 % of residual vs 5.5), CH2O2, CH4O, C2H4O2, 2H2O, NH3, CO2; SO3 / HPO3 pure chance, CH3 / sugars weak. C ±H range: excess k0 23.5, k−1 8.0, k+1 4.9, k−2 2.9, k−3 0.9, k+2 0.3, k+3 −0.7 -> comb_k should be (−3,−2,−1,0,1), not (−1..3). D isotopes: 1.1-1.5 points (skip). E two-loss chains: negative excess (drop). F discriminative share: of explained intensity 83-89 % is shared by >= half of the same-formula rivals, unique 1.4-1.7 %, minority 5-7 %; top-5 peaks 63 % shared, 1 % unique. G: the c1 cache has every answer at rank 1 (not informative for rescore depth; needs a c2 run). H retrieval window: ±10 uncentred recall 100 % (np), median ~200 candidates; centred +1.9 ±7 recall 95-97 % (−20 % candidates), ±5 93-97 %: keep ±10.
- 09 Dec 21:35 CET: follow-ups (scripts/frag_measurements2.py). A2 internal calibration: the true precursor error is small (median 0.5 ppm, IQR −0.2..1.8, |err| > 10 ppm 1 %); calibrating peaks by it raises true pieces±H coverage only at <= 5 ppm (np_tune 3 ppm 26.3 -> 31.6, 5 ppm 40.0 -> 41.7, 10 and 20 ppm unchanged); the decoy's drop is an artefact (a different-formula decoy gets a bogus large shift; same-formula rivals share the true calibration). Conclusion: tolerance stays 20 ppm, calibration not useful for isomer ranking. F2: discriminative peaks (unique / minority among rivals) have the same intensity quantile (~0.54) and relative height (~0.33) as shared peaks; unexplained peaks are weaker (0.44 / 0.28). So intensity features do not work against the discriminative peaks.
- 09 Dec 21:35 CET: depth-3 probe (scripts/frag_depth3.py, 100 np molecules + decoys, no timeouts; compositions median 213 -> 435): exact-piece excess 23.9 -> 33.9 but pieces±H excess 39.2 -> 40.1 (+0.9): depth-3 pieces mostly re-explain what depth-2 ± H already covers, and the rest is chance (decoy +11.8). Depth 3 stays dead.
- 09 Dec 21:39 CET: built (user: discriminative peaks + ±H comb fix): --comb-idf (sheetnet3.rival_idf: per group, 1 − share of candidates whose pieces ± kH explain each peak -> Ctx.tidf; per comb offset the idf of the matched peak, diag + pair, appended last), --comb-k (e.g. =-3,-2,-1,0,1), and tag-based partial init (sheetnet2.judge_in_layout: judge first-layer columns mapped by tag so comb layouts can change under a warm start; unmatched columns start at zero). Integration test on a 3-isomer C9H10O2 group: shared peak idf 0.0, unique-to-truth peak 0.667, noise 1.0; layouts match the weights; remap keeps 168/192 columns.
- 09 Dec 21:50 CET: Tally-L5 launched (build/launch_sheetnet_tl5.sh): init Tally-L4 best (tag remap), comb_k −3..1, idf, rel, 8 losses, np-weight 0.3, EMA-teacher mining pool 64, 4,500 steps, lr 1e-4, gates every 2,000 + final, cap 4 h. A/B vs Tally-L4.
- 09 Dec 21:52 CET: indistinguishability (scripts/frag_indistinguishable.py on Tally-L4 step-4,000 scores, 406 queries): Tally's top rival outranks the truth in 65 %. Among losses, truth-only evidence (intensity only the truth explains, pieces ± kH, 20 ppm) is <= 2 % in 62 %, 2-5 % in 12 %, > 5 % in 26 %; 39 % of losses are mutual ties (neither side unique). Losers: truth-only 3.8 %, rival-only 5.8 % (the rival explains more by mass); winners: truth-only 9.2 %, rival-only 3.0 %. => a mass-matching judge is near its floor (~0.5 within-formula, where Dcut also sits); capacity (XL) unlikely to move it; remaining signal: intensity patterns / energy / piece plausibility. Caveat: 20 ppm ± kH is generous (chance matches inflate 'ties'), so 62 % is an upper bound.
- 09 Dec 21:58 CET: Tally-L5 restarted with INIT=sheetnet_tl4/model_gate2000.pt: both the local and the volume sheetnet_tl4/model.pt are a step-500 checkpoint (np_tune 0.555; not from the main TL4 run — probably the duplicate A100 pod's write into the shared folder). First attempt (pod siksv174o0gygx, ~15 min) terminated.
- 09 Dec 21:59 CET: built --annot-height (annotation head regresses the matched peak's sqrt(I / I_base) via soft BCE; tested on the 3-isomer group). Tally-L6 launcher (build/launch_sheetnet_tl6.sh): L5 best + annot-height + set training (--set-k 3 --set-p1 0.3). Tally-L5 relaunched on A100-SXM (2.19 $/h) at 21:58 CET.
- 09 Dec 22:17 CET: stray pod jq769l46jmhx5h (RTX PRO 6000, 21:19-22:16 CET, ≈ $2.50): the old Tally-L4 launcher re-launched a full L4 run after its retry test found 'no GPU available' in the attempt log shared with the duplicate launcher killed at 18:36. Killed; launchers now use per-process attempt logs (_attempt_$$.log).
- 09 Dec 22:22 CET: user wants parallel runs. runpod_train.py: pods named casmi-train-<run>, duplicate-name guard, name checks by prefix. Tally-L6b launched in parallel with L5 (build/launch_sheetnet_tl6b.sh): L4 base (gate2000) + --annot-height + sets (--set-k 3 --set-p1 0.3), else as L4 (np 0.6, old comb), 4,500 steps, cap 3.5 h.
- 09 Dec 22:40 CET: L7 feasibility (scripts/l7_feasibility.py): LP (w256) prefers the truth in Tally's tied losses only 53-55 % (coin flip; 134 / 84 queries), in its fixable losses 77 %, in Tally's wins 84 %. Alignment fine (LP covers 99 % of Tally pieces by mass, scores 94 % of molecules), but per-piece LP share of peak-explaining fragments, truth vs rival on tied losses: 0.210 vs 0.221, truth higher 50 % per query. => the ties are a floor for LP too; an LP-informed Tally (L7) cannot fix them. L7 dropped. Caveat: no CE in library meta, LP at default energy.
- 09 Dec 22:51 CET: end of active work 9 Dec. Unattended overnight: Tally-L5 (pod i07unk39bk5gp9, cap ~01:58 CET, gate at step 2,000 ~00:20) and Tally-L6b (pod uo9saog82l70ld, cap ~01:54, misses its step-2,000 gate; on-pod side gate scheduled 01:20 by build/tl6b_sidegate.sh). Both launchers download and terminate at their caps. Morning: verify no casmi pods remain (API), judge L5 / L6b as production + Tally vs production (scripts/blend_sweep_sheet.py with the window 'final' column), record 037g's LB.
- 09 Dec 22:57 CET: plan for 10 Dec (user OK): (1) read L5 / L6b gates as production + Tally vs production; (2) LB-gap decomposition on np-h: MRR loss split into answer not in candidates / wrong formula first / right formula wrong isomer / library-hit cases; (3) LB probes only for the largest bucket with expected effect >= 0.05; (4) finals on 12 Dec: 031c fork + best own (033a-based), never 012.
- 09 Dec 23:14 CET: 037g (033a + Tally-L2 best, w 0.6) scored LB 0.391: best own score (033a 0.382, 037f 0.384, 037e 0.371); within noise, ordering matches the gate.
- 10 Dec 06:06 CET: overnight results (both pods terminated ~02:15 CET; API lists no casmi pods). Tie-fair, within-formula gain vs Dcut alone; production = 026r 'final'. production alone +0.054 (np_tune +0.047, np_holdout +0.043). production + 0.6 x: TL2 best +0.059 (np_holdout +0.044), TL4 s2000 +0.059, TL4 s4000 +0.060, TL5 s2000 +0.061 (np_holdout +0.027, nplib +0.078), TL6b s2000 +0.065 [+0.035..+0.099] (np_tune +0.048, np_holdout +0.037, nplib +0.079). Dcut + 0.6 x: TL2 best +0.052, TL5 +0.045, TL6b +0.050 (np_tune +0.045, best). Tally alone: TL5 0.481, TL6b 0.494. Monitor np_tune: TL5 best 0.557 (step 2,500), TL6b 0.556 (step 500), single-spectrum. Verdict: all within ±0.01 of each other over production; idf (L5) neutral; height head + sets (L6b) best by a hair, not significant. L6b reached step 2,000 before its cap (the side gate on step 500 was redundant; its files weren't downloaded).
- 10 Dec 06:24 CET: 038a built (fork 0.514 stack + Tally-L2 best as third fusion scorer, λ 0.6; fork_overlay.load_tally / tally_scores, build_fork --tally-fuse; local test on 3 stand-in molecules OK, 2.5 s/molecule CPU). Kernel pushed for its commit run (smoke); not submitted.
- 10 Dec 06:37 CET: np-h LB-gap decomposition (scripts/np_h_decompose.py, version 026r = LB 0.368, 425 queries): c2-far MRR 0.517; oracle gains: perfect formula choice +0.027, perfect isomer choice within the formula +0.300, answer in list at rank 1 +0.352; answer not in top 25 in 13 % (half with its formula in the list). Share of MRR loss: same-formula isomer at rank 1 61 %, answer missing 27 %, wrong formula at rank 1 12 %. np_holdout c2-far: isomer at rank 1 51 % of queries. c1: library-hit queries 51 %, MRR 0.807 vs 0.529. => the isomer decision is the largest bucket by far; with 9 Dec's tie analysis (~60 % of isomer errors indistinguishable by spectra), most of it needs a non-spectral isomer prior.
- 10 Dec 07:06 CET: SOURCE-ORGANISM PRIOR (user idea: plant / NP-literature prior). COCONUT 'organisms' field (37 % of entries). np-h c2-far isomer losses: answer has a recorded source organism 97 % vs rank-1 rival 61 % (np_holdout); nplib 37 vs 35 % (no signal). Hard 'organism-first within formula' on np-h lists: np c2-far +0.028, nplib −0.093 (too blunt). Soft bonus on the gate windows (z(production 'final') + b x flag within formula; tie-fair; b chosen on np_tune): b 0.5 -> np_tune +0.095 (prod +0.047), np_holdout +0.098 [+0.054..+0.146] (prod +0.043), nplib +0.047 (prod +0.060), holdouts +0.064 (prod +0.054). With 0.6 x Tally-L2: holdouts +0.074, np_holdout +0.084, nplib +0.069. Answers with organism: np_tune 83 %, np_holdout 82 %, nplib 35 %; all candidates 55 %. Flags in build/window_organism_flags.parquet.
- 10 Dec 07:21 CET: NCBI Taxonomy (public domain, data/external/ncbi_taxonomy, user-approved) -> artifacts/db/organism_flags.parquet (scripts/build_organism_flags.py; 71k organism names, 96 % mapped; 186,710 structures, 64 % plant). Gate (tie-fair, tuned on np_tune): prod + 1.0 plant + 0.25 other-org: np_tune +0.140, np_holdout +0.145 (prod +0.043), nplib +0.042. BUT log1p(n_org) gives np_holdout +0.282 and log1p(n_pmid) +0.360 (old prior column +0.360): np answers are famous compounds (median 596 PMIDs, 16 organisms) -> the organism signal on validation is largely a popularity prior, which was neutral on the LB before (026a prior off 0.328; 004 −0.016).
- 10 Dec 07:25 CET: 038a submitted (ref 59638891).
- 10 Dec 07:27 CET: 038b building (build/ship_038b.sh): new private dataset casmi26-organism (organism_flags.parquet, 3 MB), code push (LearnedConfig org_plant_weight / org_other_weight, LearnedRanker.organism_rescore, pipeline organism_flags), commit run; no submit without the user.
- 10 Dec 07:36 CET: 038b commit v1 ERROR: org_plant_weight reached BaselineConfig (LearnedConfig key list in pipeline.build_ranker lacked it); fixed, re-shipping (code refresh + v2).
- 10 Dec 07:52 CET: user: top-32 peaks hide evidence (meroterpenoid pair: both truth-only peaks at intensity ranks 37 / 55, a rival-only peak at rank 32 kept). Tie analysis with more peaks (frag_indistinguishable.py --max-peaks): losses with >= 1 truth-only peak 38 % (top 32) -> 48 % (top 64) -> 52 % (all); truth-only peaks per loss 1.0 -> 1.6 -> 2.4; but truth-only intensity 3.7 -> 3.6 % vs rival-only 5.8 -> 5.3 % (the extra evidence is weak peaks on both sides); intensity-weighted tie share unchanged at 62 %. 038b commit v2 OK: organism prior loaded (186,710), Tally rescore w 0.6, 0 errors, 51.8 s/molecule.
- 10 Dec 07:55 CET: 038b submitted (ref 59639909, kernel v2).
- 10 Dec 08:12 CET: pairwise explanation tests (user idea; scripts/pairwise_cost_test.py, pairwise_height_test.py; Tally-L4 top rival vs truth, all peaks, bond-barrier costs + 1 per H shift). Height-aware depth 2 (405 queries): truth fits observed heights better in Tally wins 57-65 %, fixable losses 48-57 %, mutual ties 44-58 %, rival-unique losses 21-26 %. => bond-cost plausibility, existence or height-aware, is at chance on the ties.
- 10 Dec 08:14 CET: pairwise cost test depth 3 (406 queries, all peaks): truth cheaper in Tally wins 65 % (intensity) / 59 % (count), fixable losses 67 / 60 %, mutual ties 50 / 42 %, rival-unique losses 21 / 35 %. Depth 3 lifts the fixable losses (56 -> 67 %) but not the ties. Conclusion: no bond-cost pairwise reranker; ties stay at chance.
- 10 Dec 08:31 CET: model voting on tied pairs (user idea). Per-model preference truth vs Tally-L4's top rival: mutual ties Dcut 63 %, Dcut-phys 64 %, two-tower 61 %, LP 55 %, FW 52 %, production 60 %, majority vote 47 %; Dcut family agrees 82-88 % (one voice), LP / FW / Tally ~50 % agreement with each other and with Dcut. LP per-peak votes (curve_spectrum, all peaks, energy unknown): truth wins by peak count / intensity in Tally wins 78 / 80 %, fixable losses 52 / 52 %, mutual ties 57 / 54 % (97). => no independent voice above chance on ties.
- 10 Dec 08:38 CET: evidence combination (scripts/pairwise_combine_test.py; symmetric L2 logistic, 10-fold CV by query; truth vs Tally-L4's top rival). Mutual ties (105): production-like models (Dcut, Dcut-phys, two-tower, LP, FW) 64 %; + LP per-peak votes 60 %; + bond-cost explanations 66 %; all 63 %; per-peak evidence alone 50 %. Fitted weights on the per-peak features ~0. First run with Tally as a feature (ties 81 %) was a construction artefact (rival = Tally's favourite) and is discarded.
- 10 Dec 08:52 CET: user idea 'hard-to-measure candidates' -> library-quality feature rejected (leak rule 006); leak-free variant = ionizability from structure vs observed adduct. c2-far isomer losses (178): negative-mode queries answer acidic 61 % vs rival 61 %, discordant pairs 4; [M+H]+ answer basic N 30 % vs 28 %, discordant 5. Wins similar. => rivals almost always share the ionizable groups; no lever.
- 10 Dec 08:56 CET: 038c built (038a + organism prior as 4th score in rerank_multi, λ 1.0; fork_overlay.organism_scores, build_fork --org-lam). λ 1.0 because rerank_multi z-scores within small groups (2-member: position z ±1). Commit run pushed; not submitted.
- 10 Dec 09:26 CET: time guard in casmi/pipeline.py (user-approved): after molecule 5, if elapsed + (molecules left x average s/molecule) > TIME_SAFE_S (7.5 h after run() start; cfg 'time_safe_s'), the rescorer weights (physics, physics2, sheet, organism, vote, xpol) go to 0 for the remaining molecules (Dcut-family ranking only); logs 'TIME GUARD'. Works through TieredRanker (cfg = main ranker's). Unit-tested; goes into the finals' code dataset. Note: submission-to-score time (8.3-8.5 h) includes queueing; notebook runtime estimate 5.8-6.4 h.
- 10 Dec 13:01 CET: Tally-L7 launched (build/launch_sheetnet_tl7.sh; user approved "one more Tally run"): Tally-L6b gate2000 (best over production, +0.065) continued with --max-peaks 64 instead of 32 (44 % of library spectra have > 32 peaks, 24 % > 64); otherwise identical to L6b (annot-height, sets k 3). 3,000 steps, gates every 1,000, cap 4 h. RunPod balance before launch $18.28; no casmi pods running.
- 10 Dec 13:04 CET: Tally-L7 attempt 1 (batch 32, 64 peaks) OOMed on step 1 (95 GB RTX PRO 6000; judge forward); pod qtl8xu8ozybgpz terminated by the launcher at 13:04 (~3 min, ≈ $0.15). Relaunched 13:04 CET with batch 16 (else unchanged).
- 10 Dec 15:33 CET: 038a (031c fork stack + Tally-L2 best as third same-formula fusion scorer, λ 0.6) scored LB 0.505 vs control 031c 0.514 (−0.009, noise level). Third in-house scorer in this slot to land at or below control (LP 031a −0.003, Dcut 031h −0.005): the fork's ICEBERG + GLACIER fusion does not gain from our within-formula judges. Fork final stays 031c unless 038c changes it.
- 10 Dec 15:33 CET: Tally-L7 eval step 500 (held-out 500 structures, 1 + 16 rivals): MRR 0.834 / top-1 0.719 / loss 0.584 vs L6b step 1,500 0.874 / 0.785 / 0.498 (worse; np_tune 0.545 level; train 0.754 slightly up). Running on to the step-1,000 gate; stop rule: held-out < ~0.86 and gate not above L6b.
- 10 Dec 16:05 CET: 038b (037g + within-formula source-organism prior, plant 1.0 / other 0.25) scored LB 0.396 vs 037g 0.391 (+0.005): best own score, within noise. The gate's np_holdout gain (+0.10 over production) did not carry to the LB (~0.04 expected after shrinking). Own final candidate: 038b.
- 10 Dec 16:08 CET: Tally-L7 (64 peaks) step-1,000 verdict. Internal eval (500 held-out structures, 1 + 16 rivals) MRR 0.833 (L6b ~0.874), train-blank control up 0.26 -> 0.33. On-pod paired gate (w 1, vs Dcut): Tally alone holdouts 0.505 (L6b s2000 0.494), np_holdout 0.475 (0.452); Dcut+Tally - Dcut +0.041 [+0.011..+0.071] (L6b +0.038). Tie-fair over production (026r 'final' z + 0.6 x Tally z, gain vs Dcut): holdouts L7 +0.070 [+0.039..+0.104] vs L6b +0.069 [+0.037..+0.105]; L7 - L6b +0.001 [-0.010..+0.012]; np_holdout +0.054 vs +0.048, nplib +0.078 vs +0.079, np_tune +0.056 vs +0.049. Verdict: 64 peaks = 32 peaks over production (tie); the internal-eval drop does not show on the real windows. Pod jinll47dpvty5l stopped at step ~1,100 (16:07 CET; cap could not reach a second gate); API lists no casmi pods. Cost both attempts ≈ 3.1 h × $2.69 ≈ $8.30. Files: artifacts/models/sheetnet_tl7 (model_gate1000 + scores). Tally line closed: production + Tally stays at +0.06..+0.07 over Dcut for every variant since L2.
- 10 Dec 16:20 CET: shipping two commit runs (user: "yes"; no submit without approval). 038e = 038b with Tally-L6b gate2000 (casmi26-tally new version: tl2 + tl6b; casmi26-code refreshed with the time guard; build/ship_038e.sh). 038d = 031c fork + organism prior only (λ 1.0, LP off; build/ship_038d.sh).
- 10 Dec 17:20 CET: 038e commit run clean (organism prior loaded, sheetnet_tl6b, 0 errors, 40.5 s/molecule vs 038b 51.8); submitted (ref 59661648, user approved). 2 slots left today.

- 10 Dec 20:53 CET — 038d push loop gave up: 14+ attempts since ~15:30 CET all failed on the home uplink (HTTP 499 "Expecting value", broken pipe, RemoteDisconnected; the notebook is 1 MB of source). Retry tomorrow morning with build/ship_038d.sh.

- 10 Dec 21:07 CET — **038e scored 0.303** (public LB, MRR@25, higher = better) vs 038b 0.396: swapping Tally-L2 for Tally-L6b cost −0.093 (paired, same queries). The holdout comparison over production had L6b slightly ahead (+0.069 vs +0.059 over Dcut). Kernel log is clean: the L6b checkpoint loaded (path fallback search hit), 0 errors, 12-molecule commit at 40 s/molecule. Own final stays 038b (Tally-L2). Open question: real LB effect or a scorer/checkpoint mismatch for the L6b head on Kaggle.

- 10 Dec 21:50 CET — Tally LB probes (user: validation can't predict the LB, try all plausible Tally variants; L6b again deprioritised). Each = 038b with one Tally checkpoint swapped, time guard raised to 8.5 h (`time_safe_s`) so 038e's guard can't confound: 038f = L7 gate1000 (64 peaks), 038g = L4 gate4000 (tonight); 038h = L3 gate2000, 038i = L gate8000 (tomorrow). casmi26-tally re-versioned with tl, tl2, tl3, tl4, tl6b, tl7 (285 MB). `build/ship_tally_probes.sh`.
- 10 Dec 22:20 CET — 038g (Tally-L4) submitted, ref 59671658; commit 58 s/molecule, 0 errors (L4 checkpoint loaded via the path search). 038f (L7) commit still running.
- 10 Dec 22:25 CET — 038f (L7, 64 peaks) commit: 96.9 s/molecule, 0 errors -> ~10.8 h for 400 molecules; the 8.5 h guard would zero the rescorers for ~1/3 of the test, so 038f is not a clean probe and is NOT submitted. Tonight's last slot goes to 038h (L3) instead; L7 needs a cheaper setting (e.g. Tally on the top 32) first.
- 10 Dec 22:38 CET — 038h (Tally-L3) submitted, ref 59672063; commit 59 s/molecule, 0 errors.
- 10 Dec 22:51 CET — built Tally-weight probes for 11 Dec: 038j = 038b with sheet_weight 0.3, 038k = 1.0 (guard 8.5 h; cfg_038j/k.json). Organism-weight probes dropped: 038b's prior was only +0.005 on the LB over 037g.
- 10 Dec 23:10 CET — 038j/038k commit runs clean (Tally-L2 at weight 0.3 / 1.0 confirmed in the logs; 58 s/molecule, 0 errors). Ready to submit at 01:00 CET with 038i.
- 10 Dec 23:20 CET — user: 038j/038k (Tally weight 0.3 / 1.0) too similar to 038b to spend slots on; commit runs kept, not submitted.
- 10 Dec 23:23 CET — user: schedule 038i and 038d. build/sched_038i_038d.sh: submits 038i at 01:05 CET if its commit run is clean; re-runs ship_038d.sh until the push succeeds (until 10:00 CET) and submits 038d if the commit log is clean. 038j/038k not submitted.
- 11 Dec 01:05 CET — 038i (Tally-L from scratch) submitted by the scheduler, ref 59676174; 038d ship attempt 1 started.

- 11 Dec 02:15 CET — **038g (Tally-L4) and 038h (Tally-L3) both scored 0.303**, exactly 038e's (Tally-L6b) score, vs 038b 0.396 (Tally-L2, same pipeline, no guard) and 033a 0.382 (no Tally at all). Three different models cannot give the identical score unless Tally and the other rescorers did nothing: the only own-pipeline code change between 038b and 038e/g/h is the time guard (pipeline.py mtime 09:25 CET 10 Dec; fork_overlay.py is fork-only). Diagnosis: the guard checked once at molecule 6 with the rate over the first 5 molecules, which include the cold start (tier-2 DB, first torch calls); 395 molecules × an inflated rate passed the threshold, and physics, Learned Physics, Tally and the organism prior were switched off for the remaining 395 molecules. 0.303 is then the Dcut-only score. The 12-molecule commit runs cannot show it (7 molecules left). 038e/g/h say nothing about L6b/L4/L3. 038i (submitted 01:05 CET, same code) is likely lost the same way.
  Fix (casmi/pipeline.py): rate excludes the first GUARD_WARMUP = 5 molecules, first check after GUARD_FIRST = 20 molecules, re-checked at every progress line (20), TIME_SAFE_S 8.5 h, and every progress line prints the projected end so a commit run shows the projection.
- 11 Dec 04:34 CET — user 'go': build/ship_guardfix.sh refreshes casmi26-code with the guard fix, re-pushes 038g/038h/038e as v2 with commit runs; build/submit_guardfix.sh then submits each clean v2 (L4, L3, L6b).
- 11 Dec 04:50 CET — v2 probes submitted with the fixed guard: 038g v2 (L4) ref 59683771, 038h v2 (L3) ref 59683774, 038e v2 (L6b) ref 59683777. Code dataset version took ~2 h to go live (no upload retries). 1 slot left today (038d).
- 11 Dec 05:02 CET — 038i (Tally-L, old guard) scored 0.303: the fourth identical score (038e/g/h/i, four different Tally models) confirms the guard diagnosis. Dcut-only = 0.303 on the public LB; the rescorer stack is worth +0.09 there.

- 11 Dec 09:07 CET — **v2 probes (fixed guard) all scored 0.310**: L4, L3, L6b identical again, +0.007 over the 0.303 of the old guard. Reading: the fixed guard fired at its first check (molecule 20) on the hidden test, so 19 molecules got the full stack (+0.09 × 19/400 ≈ +0.004..0.007) and the rest were Dcut-only. The projection is honest this time (warm-up excluded), so the hidden test really runs at >= ~78 s/molecule (8.5 h / 380 left) against 54-59 s on the local stand-in: the hidden molecules are natural-product-like with ~3.75 spectra each (1,213/400 locally), heavier windows and fragment work. 037g and 038b had no guard and finished (< 9 h), so the stack takes roughly 8.5-9 h on the hidden test. Consequence: with a guard at 8.5 h every own submission loses the rescorers; without one it finishes, as 037g/038b did. The guard cannot be tuned from the stand-in.
- 11 Dec 13:45 CET — 038d pushed on the 4th attempt (12:10 CET), commit run clean (organism overlay lam 1.0 active, LP off, ICE+GL rerank 11/400 in the 12-molecule fast commit, no traceback, 400 rows). The full 138 MB output download timed out twice; fetching only submission.csv + the log via KaggleApi.kernels_output(file_pattern=...) works. Awaiting the user's slot decision (038d vs L4 guard-off today).
- 11 Dec 16:04 CET — user picks 038e3 (038b + Tally-L6b, guard 9.5 h = off) for today's last slot, 038d at 01:05 CET. build/ship_guardoff.sh 038e3: push as kernel 038e v3 + commit run; submit after the log shows 'guard 9.50 h' and 0 errors.
- 11 Dec 16:19 CET — 038e3 submitted (ref 59707740): 038b + Tally-L6b, guard 9.5 h. Last slot today. 038d scheduled for 01:05 CET (user agreed).

- 12 Dec 00:40 CET — **038e3 scored 0.395** (038b + Tally-L6b, no guard) vs 038b 0.396 (Tally-L2): L6b = L2 on the public LB (−0.001, one hit of noise). The guard-off run finished inside 9 h (submitted 16:19, scored 00:40 → ~8.3 h incl. queue), as 037g/038b did. Tally verdict on the LB: L (0.384 at weight 1.0 in 037f), L2 0.396, L6b 0.395 — the Tally plateau seen on the holdouts (+0.06..0.07 over Dcut for every variant) holds on the LB too. Own final stays 038b.
- 12 Dec 02:12 CET — 038d (031c fork + organism prior, λ 1.0) submitted by the scheduler, ref 59727653. 4 slots left today.
- 12 Dec 04:29 CET — user 'go!': four random joint knob wiggles of 038b (cfg_038w1..4, seed 12, guard off) pushed via build/ship_wiggle.sh; build/submit_wiggle.sh submits each clean commit run. Caveat logged on the pages: best-of-4 selection bias ≈ +0.008.
- 12 Dec 04:48 CET — wiggles submitted: 038w1 ref 59731238, 038w2 59731240, 038w3 59731243, 038w4 59731246 (all commit runs clean, guard 9.50 h). 0 slots left today; 038d pending (ref 59727653).
- 12 Dec 09:40 CET — **038d scored 0.493** (031c fork + organism prior λ 1.0) vs 031c 0.514: −0.021. Every own term added to the fork's same-formula fusion is ≤ 0 (LP −0.003, Dcut −0.005, Tally −0.009, organism −0.021); within 2-member groups the λ 1.0 z-score is ±1, a hard override, too strong against the stack's own evidence. Fork final: 031c. No organism follow-up.
- 12 Dec 13:39 CET — **wiggles scored** (public LB, MRR@25, higher = better; all = 038b with every fusion knob moved by a random joint log-step, seed 12, guard off): 038w1 0.371, 038w2 0.393, 038w3 0.380, 038w4 0.395 vs 038b 0.396. None beats 038b; mean 0.385 (−0.011), spread 0.024. The two draws that kept hit_threshold near 0.7 (w2 0.691, w4 0.732) were neutral, the two that moved it most (w1 0.623, w3 0.776) lost 0.016-0.025, but four points can't separate that from noise (SE ≈ 0.035 per score, paired less). Reading: 038b sits on a flat top of the fusion surface; factor-½..2 joint steps don't find a better region on the public LB. Own final stays 038b (0.396), fork final 031c (0.514). No further wiggles planned unless asked (5 slots at 01:00 CET 13 Dec).
- 13 Dec 00:50 CET — round 2 for the 13 Dec slots (user: "two prior probes, two wider wiggles and leave one slot open"). 038p1/038p2 = 038b with the documentation prior (prior_weight) at 0.05 / 0.10; db_cur/cid_meta.parquet is in casmi26-db-np, so it runs as-is. Found while building: the prior was LB-probed twice already, 026a (0.1 -> 0) −0.002 and 033c (pmid prior 0.15) +0.008 — neutral both times, so expect |effect| < 0.01 inside the current stack. 038w5/038w6 = build/make_wiggles.py seed 13, factor 1/4-4 on the 7 weights, hit threshold ±0.1, 038w6 the antithetic mirror of 038w5 (round 1's four draws all raised the Learned Physics weight; the mirror guarantees both directions). 038w5: physics_weight 1.0 -> 2.75, physics2_weight 1.0 -> 2.678, sheet_weight 0.6 -> 1.421, org_plant_weight 1.0 -> 0.516, org_other_weight 0.25 -> 0.077, tier2_pop 0.15 -> 0.517, tier2_promote_s 6.0 -> 8.226, hit_threshold 0.7 -> 0.601. All four guard 9.5 h (off). build/ship_round2.sh (pid build/ship_round2.pid, log build/ship_round2.log): make_035 + push + commit runs, no submit; submission needs the user's OK at 01:00 CET.
- 13 Dec 00:58 CET — user: only one slot for the prior probe → 038p2 (0.10) goes, 038p1 (0.05) stays unsubmitted. Today's plan: 038p2, 038w5, 038w6; two slots open.
- 13 Dec 01:08 CET — round-2 commit runs all COMPLETE, 0 errors, guard 9.50 h; logs confirm prior_weight 0.1 (038p2), hit_threshold 0.601 / 0.799 and the wiggled weights (038w5 / 038w6: physics2 2.678 / 0.373, Tally 1.421 / 0.253, plant 0.516 / 1.938). build/submit_round2.sh ready; awaiting the user's OK.
- 13 Dec 12:14 CET — user 'go': 038p2 ref 59805018, 038w5 ref 59805021, 038w6 ref 59805026 submitted (build/submit_round2.sh). 2 slots left today; scores expected ~21:00 CET.
- 13 Dec 20:50 CET — **round 2 scored** (public LB, MRR@25, higher = better): 038p2 (038b + documentation prior 0.10) 0.397 (+0.001 vs 038b 0.396); 038w5 (wide wiggle, factor 1/4-4, hit threshold 0.60) 0.369 (−0.027); 038w6 (antithetic mirror, hit threshold 0.80) 0.364 (−0.032). Prior: third neutral LB reading (026a −0.002, 033c +0.008, 038p2 +0.001) — the documentation prior adds nothing inside the current stack. Wiggles: both directions of the wide step lose ~0.03 while the four narrow steps (factor 1/2-2) lost 0-0.025, so 038b sits near a local optimum of the fusion surface on the public LB, with a basin of roughly factor 2 in the weights; moving the hit threshold by ±0.1 was part of every losing draw. The 0.397 of 038p2 is one hit of noise and inside the best-of-n caveat; own final stays 038b, fork final 031c. Slots: 2 unused today, 5 tomorrow (submit by ~15:00 CET to score).
- 13 Dec 20:55 CET — user: no ablations, no further submissions. Finals: 031c + 038b (meta/decisions.md entry). Remaining: manual final selection on Kaggle by the user; commit of the uncommitted work and the solution write-up when asked.
- 13 Dec 21:05 CET — user reverses: "zero to lose", two more wiggles with the documentation prior at 0 (= 038b's setting). Round 3 = 038w7/038w8: make_wiggles.py seed 14, factor 0.71-1.41 (log2 ±0.5), hit threshold ±0.05, antithetic pair; 038w7: physics_weight 1.0 -> 1.258, physics2_weight 1.0 -> 0.908, sheet_weight 0.6 -> 0.691, org_plant_weight 1.0 -> 1.284, org_other_weight 0.25 -> 0.276, tier2_pop 0.15 -> 0.155, tier2_promote_s 6.0 -> 7.196, hit_threshold 0.7 -> 0.722. build/round3.sh chains ship_round2.sh (push + commit) and submit_round2.sh (submits each clean log) — uses today's 2 unused slots; scores ~05:30 CET.
- 13 Dec 21:29 CET — round 3 commit runs clean (0 errors, hit_threshold 0.722 / 0.678 confirmed, guard 9.50 h); submitted: 038w7 ref 59827446, 038w8 ref 59827450. 0 slots left today; 5 at 01:00 CET 14 Dec stay unused. Scores ~05:30 CET.
- 14 Dec 05:56 CET — **round 3 scored** (public LB, MRR@25, higher = better): 038w7 (narrow wiggle, factor 0.71-1.41, hit threshold 0.722) 0.387 (−0.009 vs 038b 0.396); 038w8 (mirror, hit threshold 0.678) 0.390 (−0.006). All eight wiggles of 038b now sit below it: narrow −0.006/−0.009, medium −0.001..−0.025, wide −0.027/−0.032 — a consistent picture of 038b at a local optimum whose loss grows with the step size. The eight draws plus 038p2 (+0.001) and 038e3 (−0.001) make 038b's 0.396 look like the top of its neighbourhood, not a lucky draw. Submissions closed: finals 031c (0.514) + 038b (0.396); the user selects them manually on Kaggle before 14 Dec 23:59 UTC (15 Dec 00:59 CET). 5 slots of 14 Dec unused.
