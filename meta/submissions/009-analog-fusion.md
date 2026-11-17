# 009 · pool-trained fusion with analog propagation, generated candidates and cleavage v4

- **Date:** 2026-11-16
- **Status:** scored
- **Git commit:** `3f8f2b0`+ (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-artifacts` v4, `casmi26-code` (versioned 2026-11-16 night),
  `casmi26-models` v3 (gpu3, cleavage_v4, fusion_pool_mono), `casmi26-libext` v2
  (`library_ext_massbank/`, `library_ext_gnps/`, **`analog_ext/`**: analog index over train +
  MassBank + GNPS, 1,305,407 spectra, 0.5 GB)
- **Kaggle notebook:** `bindewald/casmi26-inference`, version 19 (v15 errored at start: libext v2
  not yet processed when attached; v16/v17/v18 died of memory growth — see Notes)
- **Config:** `{"ranker": "fusion", "model": "models/gpu3", "prior_weight": 0.1,
  "fwd_model": "models/cleavage_v4", "fwd_weight": 0.15, "frag_weight": 0.1, "rerank_top_k": 30,
  "rerank_max_heavy": 45, "rerank_adducts": ["[M+H]+", "[M-H]-"],
  "library_extra": ["library_ext_massbank", "library_ext_gnps"],
  "fusion": "models/fusion_pool_mono", "analog": "analog_ext", "analog_exact": 300,
  "generate": true}`; 2.84M DB.

## What changed vs previous submission (008)

- **Fusion ranker** (`casmi/fusion.py`, LightGBM lambdarank, 40 features) replaces the additive
  learned score: contrastive model (sim_*), library cosine, documentation (monotone), formula and
  fragment explanation, **cleavage v4 cosine** (`fwd_cos`), **analog propagation** (`an_max_tan`,
  `an_vote`, ...: spectral neighbours within ±200 Da found by a bin proxy and re-scored with the
  exact modified cosine, voting by Tanimoto to the candidates), **analog-derived candidates**
  (`casmi/candidates/generate.py`: 33 biotransformations applied to strong analogs whose mass
  shift matches, mass-filtered, joining the window with `an_generated = 1`).
- **Training data:** 800 "pool" windows from documented, NP-like, non-timsTOF train structures
  outside every validation split (c2 + c1) plus np_tune (c1 + c2); depositor flags masked,
  undocumented-answer leak excluded by construction, monotone documentation constraints.
- **Cleavage v4** (≤ 45 heavy atoms) replaces v3 inside the learned ranker.
- External libraries (008) and the 2.84M DB unchanged.

## Validation (MRR@25, 300 nplib / 125 np_holdout pod queries)

| | np_holdout c1 / c2 / c2e | nplib c1 / c2 / c2e | documented nplib c1 / c2 (163) | undoc. nplib c2e (137) |
|---|---|---|---|---|
| 008 config (base + v3) | 0.874 / 0.715 / 0.707 | 0.559 / 0.490 / 0.280 | 0.636 / 0.512 | 0.004 |
| **009** | 0.858 / 0.844 / 0.836 | 0.858 / 0.600 / 0.408 | **0.868 / 0.626** | **0.159** |

Documented nplib c2 is the decision metric (the test-like subset): +0.114 over 008, +0.126 over
base. Class 3 exists for the first time (undocumented c2e: the answer is not in the DB and is
generated from an analog).

## Kaggle result

- **Public LB:** **0.237** (008: 0.247; −0.010, inside the ≈ 0.035 noise; the team score stays 0.247)
- **Rank:** ≈ 4,060 of 5,423 teams by the team's best (0.247); 4,116 teams score above 0.237
- **Notebook runtime:** 63 min (CPU, 4 cores; 48 s artifact load, 9.25 s/molecule, 400 molecules;
  memory flat at 3.9 GB, peak 4.2 GB)
- **Submission message:** "009 = fusion (pool-trained) + analog propagation + generated candidates + cleavage v4 + external libraries"

## Notes

- **Result (2026-11-17 01:40 UTC): 0.237, no gain.** Validation predicted +0.03 to +0.1 on the
  decision subset (documented nplib c2 +0.114); the LB moved −0.010. Inside noise, so the
  validation is not refuted outright, but a real +0.1 would have shown. Reading (decisions.md
  2026-11-17): the fusion's gain on validation rests on `sim_*` features for structures the
  contrastive model trained on (the pool), and on analog neighbours that exist for library-like
  chemistry; neither transfers to the hidden test as hoped. The class-3 route cannot be judged
  from one LB point. The model-side components (v4, external libraries) stay; the fusion recipe
  needs training windows whose answers gpu3 never saw.

- **v16 (2026-11-16 22:20 UTC): kernel died** 63 min after loading the artifacts (45 s load),
  no Python traceback (`DeadKernelError`), i.e. an OOM kill or a native crash. 008 ran at
  1.74 s/molecule on the same CPU kernel; the pod smoke of 009 was 5.7 s/molecule on many cores,
  so at 4 cores the run was probably 60–90 % through. The pipeline printed nothing between
  "loaded artifacts" and the end, so the location is unknown. Fixes before v17: per-20-molecule
  progress lines with RSS / peak RSS (`pipeline.mem_gb`), a bound on the cleavage model's
  prediction cache (unbounded before), and a cfg `limit` for a 60-molecule diagnostic kernel
  (`casmi26-diag`) run in parallel to read the memory slope.
- **Memory growth, found with the diagnostic kernel (2026-11-17):** +100 MB per molecule
  (3.5 → 9.3 GB over 60 molecules), i.e. death at ~270 molecules on a 30 GB kernel. Cause:
  `FragmentScorer`'s default `lru_cache` of 50,000 fragment tables (0.1–4 MB each; ~50 new
  structures per molecule). The first fix (v18) shrank the learned ranker's scorer only, but in
  the fusion path the featurizer did all fragment scoring with its own default scorer — same
  slope. v19 shares a 256-entry scorer between both: memory flat at 3.8–4.0 GB over all 400
  molecules. Submitted 00:52 UTC.
- **Parity check (2026-11-17 04:38):** the pipeline reproduces the evaluator exactly on the 425
  validation queries in test format under c2 masking (0.844 / 0.601 vs 0.844 / 0.600); the stand-in
  scores 1.000. No inference bug; the gap to the LB is the validation chemistry (EXPERIMENTS
  2026-11-17, novelty analysis).

- Expected LB effect +0.03 to +0.1 (decisions.md 2026-11-16 night): the probe-A class-2 level
  (0.18) says the hidden test is harder than documented nplib (0.50 base), so the relative gain
  may shrink. Anything inside noise (< 0.05) does not refute the validation; a loss would mean
  the fusion over-trusts the contrastive model on the pool structures gpu3 was trained on.
