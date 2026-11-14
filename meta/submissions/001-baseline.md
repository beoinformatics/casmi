# 001 · Phase 3 baseline (library cosine + DB prior)

- **Date:** 2026-11-14
- **Status:** scored
- **Git commit:** `f71b926` (branch `phase-3-baseline`)
- **Kaggle dataset:** `bindewald/casmi26-artifacts`, version 1 (1.03 GB, private)
- **Kaggle notebook:** `bindewald/casmi26-inference`, version 1 (private, CPU, no internet)
- **Config:** `BaselineConfig(ppm=10, tol=0.01, hit_threshold=0.7, max_per_struct=64)`,
  preprocessing hash `7cd4feccc2`, split hash `ba17375dc8`

## What it does

This is the first submission. There's no machine learning yet. For each molecule:

1. Compute the neutral mass from precursor m/z and adduct (median over its spectra).
2. Run a spectral library search over all 2.54M train spectra (bad labels excluded). Library
   spectra are indexed by the mass of their labelled structure; we use a ±10 ppm window, greedy
   cosine (tol 0.01 Da), same ionisation mode only, and score each structure by the mean over
   query spectra of its best match. Structures scoring ≥ 0.7 go first.
3. Fill the remaining slots from a 2.84M-structure DB (PubChem compounds with literature
   references ∪ COCONUT ∪ train), taking every compound in the ±10 ppm window, ranked by
   in_coconut, then literature count, then the number of PubChem CIDs.
4. Remove duplicates under the metric's InChIKey14, and output 25 SMILES.

## Validation (MRR@25)

| split | c1 | c2 | c3 | blend |
|---|---:|---:|---:|---:|
| np_holdout | 0.865 | 0.719 | 0.005 | 0.530 |
| nplib_holdout | 0.714 | 0.195 | 0.003 | 0.304 |
| e180_holdout | 0.134 | 0.001 | 0.000 | 0.045 |

Expected public LB: roughly 0.30–0.50, depending on the hidden class mix. c3 is ≈ 0 because
the baseline can't generate structures.

## Kaggle result

- **Public LB: 0.175**, submission ref 58350022
- **Rank:** about 4,274 of 5,272 teams on the 2026-11-14 snapshot (#1 0.549, #20 ≈ 0.50, median 0.433)
- **Notebook runtime:** 109 s on Kaggle for the local test.parquet (95 s for 400 molecules, 0.24 s/molecule)
- **Submission message:** "001 baseline: library cosine + DB prior"

## Notes

- **Finding: the local `test.parquet` is a stand-in.** All 1,213 spectra are exact copies of
  `enveda-180` train spectra: same precursor, adduct and peak count, and 95% of molecules map to
  one train IK14. Locally every molecule gets a cosine-1.0 library hit. The hidden test is
  different, so local test runs prove format and runtime only, never accuracy.
- The score is far below the validation-based estimate (~0.42). Our validation is optimistic.

- Purpose: prove the plumbing works (the Phase 3 exit criterion) and get a reference LB score.
- Risks on the first run: Kaggle-image pandas/numpy versions are untested, and the input mount
  paths are found with glob.
