# 006 · 005 + spectral-library depositor flag in the documentation prior

- **Date:** 2026-11-15
- **Status:** scored
- **Git commit:** `f8ffa3c` (branch `phase-3-baseline`)
- **Kaggle datasets:** `bindewald/casmi26-artifacts` v4 (DB, library, `db/cid_meta.parquet`),
  `bindewald/casmi26-models` v2, `bindewald/casmi26-code` v5
- **Kaggle notebook:** `bindewald/casmi26-inference` v10 (v9 = same without `agg`; v8 errored: it ran the 14:22 code dataset,
  which did not yet pass `w_spectral` through to the learned ranker)
- **Config:** 005's `{"ranker": "learned", "model": "models/gpu3", "prior_weight": 0.1,
  "fwd_model": "models/cleavage_v3", "fwd_weight": 0.15, "frag_weight": 0.1, "rerank_top_k": 30,
  "rerank_max_heavy": 30, "rerank_adducts": ["[M+H]+", "[M-H]-"]}` plus `"w_spectral": 1.0`
  and `"agg": "npeaks"` (per-spectrum similarities averaged with peak-count weights; the user's
  call, noise-level in validation)

## What changed vs 005

- **Spectral-library depositor flag.** `cid_meta.dep_spectral` (built from PubChem's
  CID→SID→source bulk files: the structure has a substance record from MassBank, MoNA, GNPS or
  NIST; 3 % of the 2.84M candidates) enters the documentation prior with weight 1, the same
  weight as COCONUT membership, i.e. +0.1 on the ranker score after the prior weight. Rationale:
  the test's class-2 compounds are purchasable, measured compounds; a spectral-library deposit
  is the most direct public trace of exactly that.
- Rejected in the same sweep (EXPERIMENTS.md 2026-11-15): NP-database depositor flag, substance
  and synonym counts — each lifts np_tune but lowers nplib_holdout.
- Peak-count weighted aggregation of the per-spectrum similarities (0.773 / 0.518 vs 0.774 /
  0.513 for the plain mean, np_tune / nplib) — included at the user's request; the LB delta vs
  005 is therefore the flag plus this noise-level change.

## Validation (MRR@25, c2)

| split | 005 prior | + spectral flag 1 |
|---|---:|---:|
| np_tune (125) | 0.724 | **0.774** |
| nplib_holdout (300) | 0.475 | **0.513** |
| np_holdout (125) | 0.707 | **0.762** |

Measured without the forward-model rerank (it does not fit in the laptop's RAM together with the
evaluation); the rerank's own effect is +0.01 / +0.03 (pod calibration, 005 page).

## Kaggle result

- **Public LB:** **0.240** (005: 0.243 remains best; 003: 0.239)
- **Rank:** unchanged (~4032 / 5337, by 005)
- **Notebook runtime:** 933 s total; 400 molecules in 904 s (2.26 s/molecule)
- **Submission message:** "006 = 005 + spectral-library depositor flag (w 1.0) in the prior, peak-count weighted aggregation"

## Notes

- **Validation leak.** The flag is set for 92–97 % of the np validation truths (DB base rate
  3 %): the c2 simulation removed their spectra but not the flag. The LB result (−0.003 vs 005) is
  the honest reading; see decisions.md 2026-11-15 (late). Evaluator now masks spectral-deposit
  flags for held-out structures under c2/c3; with the mask the flag scores 0.614 / 0.382 vs
  0.724 / 0.475 (np_tune / nplib) — a pure decoy lift.
