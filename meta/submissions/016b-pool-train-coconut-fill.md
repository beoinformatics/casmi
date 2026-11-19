# 016b · pool train ∪ COCONUT, full-DB fill

- **Date:** 2026-11-19
- **Status:** shipping (build/ship_016b.sh)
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

- **Public LB:** –
