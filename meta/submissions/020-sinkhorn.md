# 020 · peak-fragment sinkhorn (peakatom_C)

- **Date:** 2026-11-20
- **Status:** scored
- **Git commit:** see git log at submission (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-artifacts` (unchanged), `casmi26-code` (versioned), `casmi26-models`
  (versioned: + peakatom_C), `casmi26-libext` (unchanged)
- **Kaggle notebook:** `bindewald/casmi26-inference`, version: see below
- **Config:** 018 config with `"model": "models/peakatom_C"`

## What changed vs 018

- Model: v2 + Sinkhorn assignment (3 rounds per cross layer, each fragment absorbs at most 2 units, unexplained unlimited). Same v2 training recipe (warm start mergedz_judge, 20k steps, 16 candidates),
  fixed holdout batches, precomputed graph store. Pipeline code now never crashes
  (nearest-mass fill, caffeine last resort); identical output on the dry run.

## Purpose

LB data point for the assignment-mechanism variants (submitted together: 019 D, 020 C, 021 E).

## Validation

See EXPERIMENTS.md 2026-11-20 (C/D/E gates). Training holdout top-1 among 16 vs two-tower:
C +0.046, D +0.055 (v2 ~+0.04, random holdout batches).

## Kaggle result

- **Public LB:** 0.283
- **Notebook runtime:** –

## Notes

- 018 (v2) = 0.282; LB SE ≈ 0.035, so differences below ~0.05 are noise.
