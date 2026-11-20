# 022 · physics-only (training-free fragment counts)

- **Date:** 2026-11-20
- **Status:** scored
- **Git commit:** `d379652` (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-artifacts` (unchanged), `casmi26-code` (versioned: casmi/physics.py,
  casmi/candidates/physrank.py), `casmi26-models` (versioned: + physics_v1, 0.25 MB of tables),
  `casmi26-libext` (unchanged)
- **Kaggle notebook:** `bindewald/casmi26-inference`, version: see below
- **Config:** `{"ranker": "physics", "barriers": "models/physics_v1/bond_barriers", "bond_table": "models/physics_v1/bond_table_x.parquet", "library_extra": ["library_ext_massbank", "library_ext_gnps"], "db": "db", "db_keep": ["in_train", "in_coconut"]}`

## What changed vs 021

- **No trained model scores candidates.** Library spectral matches (cosine search, as every version
  since 008) fill the first slots; the rest of the train ∪ COCONUT mass window is ranked by the
  training-free physics score (casmi/physics.py): fragments after <= 2 cleavages, each weighted by
  the product of its boundary bonds' cleavage probabilities at the spectrum's energy per
  vibrational mode (bond table counted on 200k family-honest training spectra, RRK/Boltzmann
  barriers per bond key), one unit per fragment split over H shifts x isotope envelope, cosine
  against the observed spectrum. Two stages: <= 400 window candidates at depth 1, top 40 at depth 2.
- User decision (2026-11-20): submit regardless of the gate / parity numbers, as an LB data point
  for pure physics ("no out-of-distribution errors").

## Validation

- Within-formula gate (398 queries, physics score alone, no D): np 0.458 / nplib 0.590
  (two-tower 0.447 / 0.559, D combined 0.565 / 0.650). The full-window ranking across formulas
  is not gated; parity run below.
- **Parity run:** `build/rerun/phys.csv` (exact cfg minus model paths, c2 masking): pending
- Dry run (stand-in test, 8 molecules): 2.9 s/molecule, no fallbacks.

## Kaggle result

- **Public LB:** 0.256 (021 = 0.290, 016b = 0.259, 008 = 0.247)
- **Notebook runtime:** 400 molecules in 1,659 s (4.15 s/molecule), 34 lists filled from a wider window, 0 errors
- **Submission message:** "022 = physics only: training-free fragment counts x bond barriers (no learned ranker)"

## Notes

- Result: a training-free ranker (counted bond table + fitted barriers, no neural network scoring
  candidates) is level with the full learned fusion stack of 016b (0.259) and 0.034 below the best
  peak-fragment model (021), about one LB standard error.

- Expectation: the class-1 library part (~0.09 of the LB) is unchanged; the class-2 part depends
  on ranking across formulas, which the physics score was never tuned or gated for.
