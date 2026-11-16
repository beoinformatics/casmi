# 008 · external spectral libraries (MassBank 2026.11 + GNPS) as class-1 references

- **Date:** 2026-11-16
- **Status:** pending
- **Git commit:** `5612447`+ (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-artifacts` v4, `casmi26-code` (versioned 2026-11-16, with
  `SpectralLibrary(extra=...)`), `casmi26-models` v2 (gpu3, cleavage_v3), **new**
  `casmi26-libext` v1 (`library_ext_massbank/`, `library_ext_gnps/`: peaks, meta, structures,
  config; ~0.45 GB)
- **Kaggle notebook:** `bindewald/casmi26-inference`, version 12
- **Config:** 005's config (2.84M DB) plus `"library_extra"`:
  `{"ranker": "learned", "model": "models/gpu3", "prior_weight": 0.1,
  "fwd_model": "models/cleavage_v3", "fwd_weight": 0.15, "frag_weight": 0.1, "rerank_top_k": 30,
  "rerank_max_heavy": 30, "rerank_adducts": ["[M+H]+", "[M-H]-"],
  "library_extra": ["library_ext_massbank", "library_ext_gnps"]}`

## What changed vs previous submission

- **Reference library = train + MassBank 2026.11 (CC BY) + GNPS ALL_GNPS_NO_PROPOGATED
  (CC0)**, searched by the existing greedy cosine (threshold 0.7, hits at rank 1). Structures
  that exist only in the external libraries can be emitted as hits. Nothing retrained; the DB
  is the 2.84M one again (007's 90M DB reversed).
- **Why:** the organisers' class 1 is "has public reference spectra"; train already holds the
  GNPS/MassBank/MoNA ingests, so class-1 test molecules must have been removed from train while
  their spectra remain in the current public dumps. The 0.48 public pipelines match 751 test
  spectra directly this way. This is the one route we never had.
- External indexes: MassBank 121,719 spectra / 9,908 structures (367 in-range structures not in
  train); GNPS 883,608 spectra / 66,262 structures (1,030 in-range structures not in train).
- 007 → 008 is otherwise 005's configuration, so the LB difference to 005 (0.243) measures the
  class-1 route alone.

## Validation (MRR@25)

Condition **c1x** (new): the structure's train spectra leave the library as in c2, its
external-library spectra stay — the hidden-test class-1 situation. Scored on structures that
have such spectra; c2 on the same structures is the control. Learned gpu3, prior 0.1, 2.84M DB:

| structures with MassBank spectra | c2 | c1x | recall@1 |
|---|---:|---:|---:|
| np_tune (107 / 125) | 0.750 | **0.843** | 0.61 → 0.76 |
| nplib_holdout (52 / 300) | 0.534 | **0.855** | 0.42 → 0.81 |

MassBank + GNPS attached (GNPS covers all 125 np_tune structures, 224 / 300 nplib):

| covered structures | c2 | c1x | recall@1 |
|---|---:|---:|---:|
| np_tune (125) | 0.731 | **0.895** | 0.60 → 0.85 |
| nplib_holdout (224) | 0.471 | **0.849** | 0.33 → 0.84 |

c2 on all queries is unchanged by attaching the libraries (0.724 → 0.731, 0.475 → 0.471).
Threshold 0.5/0.6 was tested and rejected (class-2 losses).

## Kaggle result

- **Public LB:** –
- **Rank:** – of – teams
- **Notebook runtime:** –
- **Submission message:** "008 = 005 + external spectral libraries (MassBank 2026.11, GNPS) as class-1 references"

## Notes

- What validation cannot tell: how many hidden-test molecules have spectra in these dumps.
  Decision rule: inside the 0.22–0.24 band → the class-1 hypothesis is wrong or the external
  coverage of the test is small, and the ranker moves to the top of the suspect list.
- MoNA's bulk export needs an account (401 anonymous); it largely mirrors MassBank + GNPS.
