# 008 · external spectral libraries (MassBank 2026.11 + GNPS) as class-1 references

- **Date:** 2026-11-16
- **Status:** scored (ref 58425114, submitted 2026-11-16 10:29 CET) — **+0.004 vs 005, inside noise**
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

- **Public LB:** **0.247** (005: 0.243, 006: 0.240, 007: 0.225)
- **Rank:** ~4,000s of ~5,350 teams (CLI shows only the first page)
- **Notebook runtime:** 12 min (1,005,327 external spectra loaded; 1.74 s/molecule, 400 molecules)
- **Submission message:** "008 = 005 + external spectral libraries (MassBank 2026.11, GNPS) as class-1 references"

## Notes

- **Outcome:** +0.004. The direct-hit route that is worth +0.16 / +0.38 on covered validation
  structures moved the LB by noise. Either the current MassBank/GNPS dumps hold spectra for very
  few hidden-test molecules, or the organisers' class 1 means "has reference spectra *in train*"
  (other libraries/instruments of the same molecule), which our train-library search already
  handles. Both readings say the external libraries are not where the 0.24 → 0.48 gap sits.
- **Lesson (v13):** a notebook's saved output comes from the run on the public stand-in
  `test.parquet` (enveda-180 copies: every molecule a cosine-1.0 hit, masses ≤ 439 Da); Kaggle's
  rerun on the hidden test is scored but never shown. Per-molecule diagnostics of the hidden
  test are therefore unobtainable; the only channel is the LB score of a notebook whose logic
  blanks part of its own predictions (pipeline cfg `"probe": "hits" | "nohits"`).
- **Probe A** (notebook v14, 008 config + `probe: hits`, ref 58427290): **0.091**. Class-1 route
  = 0.091 of 0.247; molecules without a hit = 0.156 (≈ 0.18 MRR on ~88 % of the LB molecules).
  The hidden test is almost entirely class 2/3 for us; the gap to 0.48 is class-2 ranking.

- What validation cannot tell: how many hidden-test molecules have spectra in these dumps.
  Decision rule: inside the 0.22–0.24 band → the class-1 hypothesis is wrong or the external
  coverage of the test is small, and the ranker moves to the top of the suspect list.
- MoNA's bulk export needs an account (401 anonymous); it largely mirrors MassBank + GNPS.
