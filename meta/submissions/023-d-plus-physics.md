# 023 · peak-fragment D + physics rescore (counted ion variants)

- **Date:** 2026-11-20 (datasets and kernel run); submission 2026-11-21
- **Status:** kernel v30 COMPLETE (2026-11-20 22:16 CET, 400 molecules in 2,745 s = 6.9 s/molecule, 0 errors); submitted 2026-11-21 ~01:00 CET (ref 58641968), scored
- **Git commit:** `93e6bbf` (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-code` (versioned: physics rescore in the learned ranker),
  `casmi26-models` (versioned: physics_v1 + variants.json), `casmi26-artifacts` and
  `casmi26-libext` unchanged
- **Kaggle notebook:** `bindewald/casmi26-inference`, version in build/kernel_023.version
- **Config:** `{"ranker": "learned", "model": "models/peakatom_D", "prior_weight": 0.1, "library_extra": ["library_ext_massbank", "library_ext_gnps"], "db": "db", "db_keep": ["in_train", "in_coconut"], "physics_weight": 1.0, "physics_top": 64, "barriers": "models/physics_v1/bond_barriers", "bond_table": "models/physics_v1/bond_table_x.parquet", "variants": "models/physics_v1/variants.json"}`

## What changed vs 019 (D)

- After D scores the window, its top 64 candidates are rescored with the training-free physics
  model (casmi/physics.py: fragments <= 2 cleavages, bond barriers at the spectrum's energy,
  counted ion variants = H-shift prior per cut key, Na+/K+ cation ions, CO / 2CO / H2O / CO+H2O
  losses): score += std(score) * z(physics) over those 64, the gated equal-weight z-sum.

## Validation

- Within-formula gate (398 queries): D 0.565 / 0.650; D + physics (all variants) np 0.573 /
  nplib **0.668** (vs D: np +0.008 (−0.038 .. +0.053), nplib +0.019 (−0.015 .. +0.052)).
- Dry run (stand-in, 8 molecules): 2.74 s/molecule (D alone 0.71), 0 errors.
- **Parity run:** pending (overnight).

## Kaggle result

- **Public LB:** **0.315** (best own; +0.025 vs 021 E 0.290, +0.027 vs 019 D 0.288: within the ~0.05 noise band, first own score above 0.3)
- **Submission message:** "023 = peak-fragment D + physics rescore (counted ion variants)"
