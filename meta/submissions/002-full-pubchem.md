# 002 · Full-PubChem candidate DB (90M), otherwise as 001

- **Date:** 2026-11-14
- **Status:** scored
- **Git commit:** `3dbb167` (branch `phase-3-baseline`)
- **Kaggle datasets:**
  - `bindewald/casmi26-artifacts` v1 (library, unchanged)
  - `bindewald/casmi26-code` v1 (code, new)
  - `bindewald/casmi26-db-full` v1 (2.84 GB, new)
- **Kaggle notebook:** `bindewald/casmi26-inference` v3 (v2 was an interrupted duplicate push, never submitted)
- **Config:** `BaselineConfig(ppm=10, tol=0.01, hit_threshold=0.7, prior="lexi")`, DB
  `artifacts/db_full/candidates.parquet`, preprocessing `7cd4feccc2`, split `ba17375dc8`

## What changed vs 001

- **Only the candidate DB changed:** 2.84M structures (PubChem with literature refs ∪ COCONUT
  ∪ train) became **90.2M** (all of PubChem in the 140–1,200 Da range, with the same element
  filters, ∪ COCONUT ∪ train).
- **Hypothesis:** hidden class-2 molecules are often obscure PubChem compounds with no
  literature, which 001's DB couldn't contain.
- **External coverage** (PubChem ∪ COCONUT, train excluded):

  | split | 001 DB | 002 DB |
  |---|---:|---:|
  | nplib | 52.7% | 80.2% |
  | np_holdout | 94.8% | 97.8% |
  | e180 | 2.4% | 96.1% |

- **Cost:** median candidates per query at ±10 ppm go from about 200 to about 5,200 (np) and
  from 66 to about 1,500 (nplib).

## Validation (MRR@25)

These numbers can't show the coverage gain, because simulated c2 always has the truth in the
DB via train. They only measure the dilution cost.

| split | c1 | c2 | c1 (001) | c2 (001) |
|---|---:|---:|---:|---:|
| np_holdout | 0.865 | 0.714 | 0.865 | 0.719 |
| nplib_holdout | 0.720 | 0.183 | 0.714 | 0.195 |
| e180_holdout | 0.134 | 0.000 | 0.134 | 0.001 |

The `doc` prior (COCONUT + literature + synonym counts) gave np_holdout c2 0.711 and nplib
0.176, no better than `lexi`, which is kept so that only the DB changes.

## Kaggle result

- **Public LB: 0.181** (001: 0.175), submission ref 58353669
- **Rank:** about 4,200 / 5,272 (2026-11-14 snapshot)
- **Notebook runtime:** 271 s in total, 193 s for 400 molecules (0.48 s/molecule)
- **Submission message:** "002 full PubChem DB (90M), lexi prior"

## Notes

- **Result: +0.006, within public-LB noise** (about 125 molecules, so one rank step on one
  molecule is about 0.004). A 30× larger candidate pool barely helped. Either coverage wasn't
  the bottleneck, or the popularity prior can't surface undocumented compounds among
  thousands of candidates, which is likely both.

- If the LB rises a lot, candidate coverage was the bottleneck. Next, improve ranking within
  the large windows (Phase 4 learned ranker, a better prior).
- If it doesn't, the bottleneck is elsewhere: class 1 external spectra, class 3, or ranking.
