# 018 · peak-to-fragment cross-attention model (peakatom_v2)

- **Date:** 2026-11-20
- **Status:** scored (ref 58604063, kernel v25, submitted 09:27 CET)
- **Git commit:** `7ad4033` (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-artifacts` (unchanged), `casmi26-code` (versioned at submission),
  `casmi26-models` (new version: peakatom_v2 + mergedz_judge + the 010/016b models),
  `casmi26-libext` (unchanged)
- **Kaggle notebook:** `bindewald/casmi26-inference`, version 25
- **Config:** `{"ranker": "learned", "model": "models/peakatom_v2", "prior_weight": 0.1,
  "library_extra": ["library_ext_massbank", "library_ext_gnps"], "db": "db",
  "db_keep": ["in_train", "in_coconut"]}`

## What changed vs previous submission (016b)

- New model: peak-to-fragment cross-attention (casmi/models/peakatom.py, meta/plan_peakatom.md).
  Each candidate's single-cleavage fragments are matched to the merged spectrum's peaks by mass
  (7 H-shift channels); peaks attend to the fragments; the pair score is the two-tower cosine
  plus the peak-fragment score / scale, for every window candidate (rerank_top 1024).
- Simple learned ranker instead of 016b's fusion (fusion_v2 was trained on gpu6 features and
  would not read the new model's scores), no forward-model rerank / analogs / generation.
- Same candidate pool as 016b (train ∪ COCONUT, full-DB fill) and the same external libraries.

## Purpose

Structural model probe: the first model change that clears both validation splits by a margin
an LB probe can see (validation +0.07–0.09 within formula).

## Validation

Within-formula MRR (EXPERIMENTS 2026-11-20): np 0.459 → 0.544 (+0.085, CI +0.047..+0.126),
nplib 0.565 → 0.630 (+0.066, CI +0.034..+0.098). Pipeline c2 (this config without the libext
channel difference): np_holdout 0.657, nplib_holdout 0.479 (merged control 0.662 / 0.396).
Local dry run (40 stand-in test molecules): 1.0 s/molecule, 3.3 GB.

## Kaggle result

- **Public LB:** **0.282** (best own; 016b 0.259, simple learned rankers 0.239–0.247)
- **Rank:** –
- **Notebook runtime:** stand-in run 913 s total; 400 molecules in 883 s (2.21 s/molecule, Kaggle CPU); 34 lists widened, 0 short
- **Submission message:** "018 = peak-to-fragment cross-attention model (peakatom_v2), learned ranker, train+COCONUT pool"

## Notes

- Reading: 016b (0.259) is the best own score, from a different ranker; no exact like-for-like
  reference exists for a simple learned ranker on this pool. A result ≥ ~0.31 (≥ +0.05) would
  be a signal; below that, LB noise (SE ≈ 0.035).
- **Result (2026-11-20):** 0.282 = +0.023 vs 016b, +0.035 vs 008/010 (0.247), inside one LB SE
  (≈ 0.035) but in the validated direction, with a simpler, ~8× faster pipeline (no fusion,
  analogs, generation or forward rerank). Base case of the pre-submission estimate (bear
  0.24–0.25, base 0.27–0.29, bull 0.31–0.34).
