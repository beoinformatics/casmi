# 016b · pool train ∪ COCONUT, full-DB fill

- **Date:** 2026-11-19
- **Status:** scored (ref 58540939, kernel v24, submitted 05:28 CET)
- **Git commit:** `463fb1f`
- **Kaggle notebook:** `bindewald/casmi26-inference` (version: see below)

## What changed

- 016 config unchanged (010 + `db_keep: [in_train, in_coconut]`).
- Fix for 016's hidden-test exception: slots the restricted pool cannot fill within 100 ppm are
  filled from the full DB, below every restricted-pool candidate (see 016 page, "Failure").

## Purpose

The pool-size probe 016 was meant to be: 016b − 010 (0.247) = effect of dropping PubChem-only
structures from the candidate pool.

## Kaggle result

- **Public LB:** 0.259

## Reading

016b − 010 = +0.012, inside LB noise (SE ≈ 0.035). **The candidate pool is not the lever**: our
engine on the reference's 0.7M pool scores like on our 2.84M pool. The reference main engine on the
same pool is ≈ 0.34 (017, incl. ≈ +0.01 PubChem channel), so the ≈ 0.09 gap is in how candidates
are scored/ranked, not in which candidates exist. Commit run: 18.75 s/molecule, 32 lists widened,
0 short.
