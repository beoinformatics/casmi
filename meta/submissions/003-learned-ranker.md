# 003 · Learned contrastive ranker (gpu1) for DB candidates

- **Date:** 2026-11-15
- **Status:** scored
- **Git commit:** `d7be307` (notebook/index: `7195c83`, branch `phase-3-baseline`)
- **Kaggle datasets:**
  - `bindewald/casmi26-artifacts` v2 (library + literature DB + `db/fp_morgan2_2048.npy` +
    `models/gpu1`)
  - `bindewald/casmi26-code` v2 (code)
  - `casmi26-db-full` **not attached** (fingerprints are aligned with the 2.84M literature DB)
- **Kaggle notebook:** `bindewald/casmi26-inference` v4
- **Config:** `{"ranker": "learned", "model": "models/gpu1", "prior_weight": 0.1}` →
  `LearnedConfig(ppm=10, tol=0.01, hit_threshold=0.7, prior_weight=0.1)`, DB
  `artifacts/db/candidates.parquet` (2.84M), preprocessing `7cd4feccc2`, split `ba17375dc8`

## What changed vs 002

- **DB candidates are ranked by the contrastive model** instead of the popularity prior:
  `score = mean over query spectra of cos(spec_emb, mol_emb) + 0.1 × (in_coconut + log1p(n_pmid)/5)`.
  Library hits (cosine ≥ 0.7) still come first, as in 001/002.
- **Model:** `artifacts/models/gpu1` — spectrum transformer (d_model 256, 4 layers) + Morgan-2048
  MLP, InfoNCE with 16 hard isomer negatives from the ±10 ppm DB window, 25k steps × 256 on an
  RTX 3090 (10 min; the run was cut at 25k of 40k, see EXPERIMENTS.md). 6.7M params, fp32 on CPU
  at inference.
- **Back to the 2.84M literature DB** (002's 90M DB gave +0.006, within noise, and the
  fingerprint array is built for the literature DB).
- **Hypothesis:** the LB gap (0.18 vs val 0.53) is mostly class 2 with doc-poor structures, where
  a popularity prior is blind; the model is 5× the baseline there on nplib (c2h 0.524 vs 0.098).

## Validation (MRR@25)

prior_weight 0.1 unless marked; baseline 002-equivalent in parentheses.

| split | c1 | c1s | c2 | c2h | c3 | blend |
|---|---:|---:|---:|---:|---:|---:|
| **np_holdout (pw 0.1, as submitted)** | 0.869 (0.865) | 0.736 | 0.710 (0.718) | – | 0.023 (0.005) | **0.534** (0.530) |
| np_holdout (pw 0.2) | 0.890 (0.865) | 0.784 | 0.763 (0.718) | – | | |
| np_tune | | | 0.716 (0.698) | – | | |
| nplib_holdout (pw 0.05) | | | 0.492 (0.195) | 0.477 (0.098) | | |
| nplib_holdout (pw 0.2) | 0.754 (0.714) | 0.570 (0.464) | 0.429 | 0.371 | | |

## Kaggle result

- **Public LB:** **0.239** (002: 0.181, 001: 0.175)
- **Rank:** ~4,030 of 5,300 teams (4,021 strictly above; median 0.433, #1 0.549)
- **Notebook runtime:** 178 s total; 400 molecules in 156 s = 0.39 s/molecule (CPU, fp32)
- **Submission message:** "003 learned ranker gpu1, prior 0.1, literature DB"

## Notes

- **+0.058 LB from a config that is flat on np_holdout.** The hidden test therefore behaves like
  the doc-poor nplib regime, not like np_holdout: popularity priors are blind there and spectral
  evidence for DB candidates pays. np_holdout alone would have called this submission a wash;
  nplib c2/c2h predicted the gain. Weight nplib_holdout more in Phase 4 decisions.
- The LB gap (0.24 vs val blend 0.53) is still large; class 3 (de novo / analogs) is near zero in
  both, and class-2 recall of the true structure in the 2.84M DB is the next thing to measure
  against the test's mass distribution.

- On np_holdout the submitted config is **flat vs the baseline** (blend 0.534 vs 0.530): the
  well-documented np_examples compounds are where the prior already works. The expected gain is in
  the doc-poor / class-2 regime (nplib c2 0.49 vs 0.20), which the LB will arbitrate.

- Local stand-in test (40 molecules): 0.11 s/molecule (0.14 with library hits disabled); every molecule is a cosine-1.0
  library hit there, so only format and runtime are checked.
- The analog (spectral-neighbour) ranker is not in this submission; it becomes a fusion feature
  in Phase 5.
