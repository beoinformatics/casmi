# Analog propagation: plan (2026-11-16)

Status: **approved 2026-11-16 (all steps, no per-step check-ins)**. Scope source: AGENTS.md
Phase 5 ("analog vote" fusion feature) and Phase 6 (analog generation). What exists, what is
missing, and the order of work.

## Implementation status (2026-11-16, evening)

- Step 0: `scripts/analog_diag.py` written (ceiling + truth ranks by model / prior / vote /
  combos; `--exact`, `--w-inst`, `--ce-tau` sweeps). Running on pod `artifacts/pod_an1` with the
  2026-11-14 `combined` ranker evaluation.
- Step 1: done in code. `FusionFeaturizer` an_* features, `AnalogIndex` layout/mask/exclude,
  `build_analog_index.py --extra` (train + MassBank + GNPS), evaluator / data builder / pipeline
  `analog` option, packager `--analog`. The index and the fusion training data with analog
  features are being built on the same pod. Training recipe still open: the documented-only
  fusion lost on nplib (c2 −0.02, c2e −0.035) and a spectral-only fusion is e180-dominated, so
  the an_* features will first be judged by the diagnostic and by `fusion_doc`-style and
  `--no-doc` retrains on the new data.
- Step 2: done in code, off by default. Exact modified cosine (`modified_cosine`,
  `AnalogConfig.exact_top_rows`), comparability weights (`w_inst`, `ce_tau`; index built with
  `--ce-inst` carries CE and instrument family per row). Settings to be swept with the diagnostic.
- Step 3: done in code (`casmi/candidates/generate.py`, 33 biotransformations; generated rows
  join the window with `an_generated = 1`, metric IK14, on-the-fly fingerprints;
  `FusionConfig.generate`). Unit-tested (quercetin → isorhamnetin, apigenin glucoside → apigenin).
  Not yet in any pod run.
- Step 4: **gates met (2026-11-16 night)** — documented nplib c2 0.500 → 0.626 with the
  pool-trained fusion (`fusion_pool_mono`, exact analogs, generated candidates, v4), no np_holdout
  loss. Shipped as submission 009 (notebook v15; casmi26-models v3, casmi26-libext v2 with
  `analog_ext`). See `meta/submissions/009-analog-fusion.md`.

## What we already have (built 2026-11-14, never evaluated on the hard splits)

- `casmi/candidates/analog.py`: `AnalogIndex` over the train library (≤ 4 spectra per structure
  and ion mode, 0.02 Da bins), two L2-normalised sparse vectors per spectrum (fragments and
  neutral losses), similarity = max(fragment cosine, neutral-loss cosine) as a cheap proxy for the
  modified cosine; `vote()` = Σ sim⁴ · Tanimoto(candidate, analog) over the top-50 analogs with
  sim ≥ 0.3. Index: `artifacts/analog/` (540 MB), 0.42 s/query. Honours the evaluator's library
  mask (`set_mask(ctx.library)`), so c2/c2e are leak-safe: a held-out structure's own spectra
  cannot vote.
- `casmi/candidates/combined.py` + evaluator predictor `combined`: library hits first, then
  analog vote + 0.1 × prior. Measured only on np_tune: c2 **0.744** vs baseline 0.698 (+0.046),
  c1 0.923 vs 0.913. Never run on nplib / np_holdout (the laptop OOMs), never a fusion feature,
  never shipped.

## What the 0.465 lineage does that we don't

1. True **modified cosine** (peak pairs match at equal m/z *or* shifted by the precursor
   difference) over ±200 Da, top ~80 analogs, sim³ weights. Ours is a bin proxy.
2. Analog evidence is a **feature in a LightGBM fusion**, next to model score, library cosine,
   prior, ppm and fragment matching. Ours was a standalone score.
3. The top analogs **generate candidates**: the mass shift between query and analog is applied as
   a biotransformation (±CH2, ±O, ±H2O, ±hexose/pentose, acetyl …) to the analog structure,
   filtered by exact mass. The only class-3 route that works. We generate nothing.
4. External spectra (their 751 MassBank/MoNA/GNPS spectra) take part. Our 1,005,327 external
   spectra are in `library_ext_*` but not in the analog index.

## Plan

### Step 0 — measure the ceiling (pod, ~40 min, ≈ $1; next pod job after the fusion eval)

- `scripts/analog_diag.py` (new): for the 300 nplib + 125 np_holdout evaluation queries under
  c2 and c2e, record per query: best analog similarity, number of analogs ≥ 0.3, Tanimoto of the
  **true** structure to the best analog and to the vote-weighted analog set, rank of the truth by
  vote alone, by model alone, and by vote + model. Split by documented / undocumented answer.
- Run the existing `combined` predictor on the same queries (c1, c2, c2e).
- **Gate:** the vote alone must put the truth in the top 25 for a clearly larger share of
  documented nplib queries than the model does, or the vote + model rank must beat the model by
  ≥ +0.05 c2 MRR on documented nplib. If analogs with Tanimoto ≥ 0.5 to the truth exist for
  < 30 % of nplib queries, the ceiling is low and Steps 2–3 are dropped (Step 1 stays: cheap).

### Step 1 — analog features in the fusion (1–2 days, one pod build ≈ $2)

- `FusionFeaturizer`: add `an_vote` (weighted Tanimoto), `an_vote_rank`, `an_vote_gap`,
  `an_top1_tan` (Tanimoto to the single best analog), query-level `q_an_max_sim`, `q_an_n`
  (analogs ≥ 0.3), `q_an_shift` (|mass − best analog mass|, 0 for same-mass analogs).
  `AnalogIndex` is loaded by `pipeline.build_ranker` when cfg has `"analog": "analog"`.
- Rebuild the analog index from train **plus** `library_ext_massbank` / `library_ext_gnps`
  (`SpectralLibrary(extra=...)` already concatenates; `set_mask` with `exclude_extra_ik14`
  keeps c2 leak-safe).
- Rebuild `artifacts/fusion/train.parquet` on a pod with the new columns (77 min last time);
  retrain with `--documented-only --folds 5`; evaluate on np_holdout + nplib (documented subset
  is the decision metric). The 006 leak rule applies to every new feature: an analog that *is*
  the held-out structure must be masked (the library mask does this) and nothing may encode
  "has public spectra".
- **Gate to ship as 009:** ≥ +0.05 on documented nplib c2, no loss on np_holdout c1/c2.
  Kaggle: the index (0.5 GB) joins `casmi26-artifacts`; +0.5 s/molecule.

### Step 2 — better analog similarity (1 day, CPU only)

- Two-stage: bin proxy → exact modified cosine (shift = precursor difference) on the top-500
  rows, so the proxy's false analogs drop out. Reuse `cosine_greedy` with a shifted second copy.
- Weight analogs by **comparability** to the query (the user's 2026-11-16 suggestion): same
  instrument family and |ΔCE| small count more; the external libraries' instrument/CE columns
  are already in their meta. Fit the two weights on np_tune only.
- Gate: Step 0's diagnostic re-run; keep only if the vote-alone MRR on nplib improves.

### Step 3 — analog-derived candidates (2 days)

- For the top-10 analogs with sim ≥ 0.5 and |Δmass| matching a known biotransformation (table
  of ~40 shifts: ±CH2, ±O, ±H2O, ±CO2, ±C2H2O, ±hexose, ±pentose, ±deoxyhexose, ±glucuronic,
  ±sulfate, ±phosphate, ±NH3 …), enumerate RDKit edits of the analog structure that realise the
  shift (hydroxylation at any C, O-/N-methylation, glycosylation at any OH, dehydration,
  decarboxylation, hydrolysis of esters/glycosides), filter by exact mass within 5 ppm, dedupe
  by metric IK14, drop anything already in the window.
- Generated candidates enter the window with `an_generated = 1`, get fingerprints on the fly,
  and are scored by model + fusion like any other candidate; fusion retrained with them.
- Gate: nplib c3 (currently 0.003) and the undocumented-answer subset under c2e (currently
  0.004, where the truth is not in the DB) must move; a +0.02 there is ≈ +0.02 on the LB,
  since class 3 is a small share of the test.

### Step 4 — ship

- `pipeline.py` cfg `{"ranker": "fusion", "fusion": "models/fusion_an", "analog": "analog"}`;
  `package_kaggle.py` bundles `artifacts/analog`; runtime check ≤ 30 s/molecule.
- Submission page `meta/submissions/009-analog-fusion.md`; submit only for an expected ≥ 0.08.

## Risks

- The analog index is 540 MB in RAM plus the fusion featurizer's fragment scoring; Kaggle's
  16 GB is fine, the laptop is not — all evaluation stays on pods.
- Analog evidence favours structures *similar to library compounds*. The hidden test is NP-like
  chemistry whose relatives are in the libraries (the 0.48 pipelines prove the route pays), but
  the validation splits over-represent library-like compounds, so gains will look larger on
  validation than on the LB; the documented-nplib subset is the least biased judge we have.
- Step 3's generated structures are new SMILES: every one goes through `chem.inchikey14()`
  before dedup, and a wrong tautomer costs nothing but a slot.

## Cost and time

Pods: Step 0 ≈ $1, Step 1 ≈ $2–3 (fusion rebuild + two evaluations), Step 2 CPU-only,
Step 3 ≈ $2. Calendar: Step 0 tonight, Step 1 by 18 Nov, Step 2 by 19 Nov, Step 3 by 21 Nov,
well inside the 30 Nov milestone.
