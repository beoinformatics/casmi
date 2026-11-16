# 007 · full-PubChem DB under the learned ranker

- **Date:** 2026-11-16
- **Status:** pending
- **Git commit:** `20cf086`+ (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-artifacts` v4, `casmi26-code` (versioned 2026-11-16 02:46 CET,
  with `casmi/candidates/fpstore.py`), `casmi26-models` v2 (gpu3, cleavage_v3),
  `casmi26-db-full` v1 (90.2M structures, from submission 002), **new** `casmi26-fp-full` v1
  (chunked zstd Morgan-2048 fingerprints of the full DB, 4.4 GB)
- **Kaggle notebook:** `bindewald/casmi26-inference`, version 11
- **Config:** as 005, plus `"db": "db_full"`:
  `{"ranker": "learned", "db": "db_full", "model": "models/gpu3", "prior_weight": 0.1,
  "fwd_model": "models/cleavage_v3", "fwd_weight": 0.15, "frag_weight": 0.1, "rerank_top_k": 30,
  "rerank_max_heavy": 30, "rerank_adducts": ["[M+H]+", "[M-H]-"]}`

## What changed vs previous submission

- **Candidate DB 2.84M → 90.2M** (every PubChem structure in the mass range, plus COCONUT and
  train). Submission 002 used this DB with the popularity ranker (+0.006 over 001); this is the
  first time the learned ranker, the documentation prior and the forward-model rerank see it.
- **Why:** on the chemistry-matched split only 53 % of the answers are in the 2.84M DB through
  an external source (PubChem-with-literature or COCONUT); the other 47 % are there only because
  they are training structures, which hidden-test class-2 molecules never are. The full DB has
  80 % external coverage (`meta/BACKLOG.md`, 2026-11-14). The 0.48 public pipelines screen a
  105.9M PubChem tier and report 78 % recall of the answer in their 25 slots.
- Candidates per query at ±10 ppm: nplib median 54 → 1,030 (p90 500 → 11,218), np_tune 191 →
  5,347 (p90 602 → 13,175).
- Fingerprints are served from a chunked zstd store (`casmi.candidates.fpstore.ChunkedFP`,
  one chunk per DB row group, 4.8× smaller than the .npy, 24 ms per 5k-row window).
- 006's `w_spectral`/`agg npeaks` are dropped (leak; noise).

## Validation (MRR@25)

Learned ranker gpu3 + prior 0.1, no rerank (the rerank doesn't fit in the laptop's RAM next to
the evaluator), 300 queries per split, c2 (truth always in the DB) and **c2e** (new: the
training safety net is removed, the truth is in the DB only if PubChem/COCONUT has it):

| DB | np_tune c2 | np_tune c2e | nplib c2 | nplib c2e |
|---|---:|---:|---:|---:|
| 2.84M | 0.724 | 0.719 | 0.475 | **0.276** |
| 90.2M | 0.701 | 0.701 | 0.423 | **0.363** |

Dilution costs 0.02 / 0.05; coverage returns +0.09 on the honest nplib number. 0.276 is the first
validation figure in the LB's range (005: 0.243).

## Kaggle result

- **Public LB:** –
- **Rank:** – of – teams
- **Notebook runtime:** –
- **Submission message:** "007 full-PubChem DB (90M) + learned ranker gpu3 + cleavage rerank"

## Notes

- Submitted before the local c2e comparison finished (the user's call: the upload is the long
  pole, the evaluation ran alongside it).
