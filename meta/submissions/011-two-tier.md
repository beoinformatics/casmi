# 011 · two-tier candidates: curated main pool + gated full-PubChem slots

- **Date:** 2026-11-17
- **Status:** scored 0.238 (ref 58495216)
- **Git commit:** see git log at submission time (branch `phase-3-baseline`)
- **Kaggle datasets:** as 010 (`casmi26-artifacts` v4, `casmi26-models` v4, `casmi26-libext` v2,
  `casmi26-code` versioned 2026-11-17 22:47 CET) + `casmi26-tier` v1 (new: `db_cur/`, the
  full DB's `cid_meta.parquet`) + `casmi26-db-full` + `casmi26-fp-full`
- **Kaggle notebook:** `bindewald/casmi26-inference`, version 21
- **Config:** 010's config + `"db": "db_cur", "tier2_db": "db_full"` (slots 2/4/6, gate cosine
  0.9; `artifacts/tier_eval/cfg_011.json`)

## What changed vs previous submission (010)

- Main pool: the curated DB `db_cur` (1.11M = train + COCONUT + PubChem with ≥ 5 PMIDs or ≥ 20
  synonyms or an NP-database depositor) instead of the 2.84M literature DB. The 010 fusion ranks it.
- Tier 2: the 90M full-PubChem DB, minus what the main window holds, ranked by the contrastive
  model + documentation prior; its best 3 go to ranks 2, 4, 6 unless the best library cosine
  is ≥ 0.9. This is the structure of the public base pipeline's PubChem channel (slots
  2/4/6/8/10 below library similarity 0.9), which 007 (one mixed 90M pool, 0.225) was not.

## Why ship without the nplib gate

Five submissions in a row (006–010) moved validation by 0.1–0.4 and the LB by < 0.02. The
user agreed (2026-11-17 late) to judge structural changes on the LB directly, with np_holdout c2
≥ 0.80 as the only guard against a broken pipeline.

## Validation (MRR@25; Kaggle CPU kernels casmi26-tier-cur / casmi26-tier-t2)

| config | np_holdout c2 | np_holdout c2e | nplib c2 | documented nplib c2 | nplib c2e |
|---|---:|---:|---:|---:|---:|
| 010 (2.84M DB; pod numbers) | 0.918 | 0.910 | 0.570 | 0.552 | 0.421 |
| cur (db_cur only) | 0.920 | 0.912 | 0.567 | | 0.421 |
| cur_t2 (shipped) | 0.905 | 0.897 | 0.529 | | 0.394 |

n = 125 np_holdout / 300 nplib_holdout queries (capped); documented-nplib subset not split out.

## Kaggle result

- **Public LB:** 0.238 (008/010: 0.247; −0.009, noise)
- **Rank:** ~4110 / 5485
- **Notebook runtime:** 6140 s total (14.7 s/molecule, 400 molecules; Kaggle CPU)
- **Submission message:** "011 = two-tier: 010 fusion on curated db_cur (1.1M) + full-PubChem
  tier (90M, contrastive + prior) at slots 2/4/6, gated by library cosine 0.9"

## Notes

- Planned follow-up probes (one LB slot each, expected effect ≥ 0.05): public-style prior
  formula on tier 2 (SID + PMID + NP flag), more tier-2 slots (2/4/6/8/10), rank-1 promotion
  when the tier-2 prior is very strong.
