# 013 · strict mode (tripwire)

- **Date:** 2026-11-18
- **Status:** scored
- **Git commit:** `693e22a` (branch `phase-3-baseline`)
- **Kaggle dataset:** `bindewald/casmi26-code` (new version with strict pipeline), artifacts as 011
- **Kaggle notebook:** `bindewald/casmi26-inference`, version 22
- **Config:** cfg_011, `strict=True`

## What changed vs previous submission

- 011 unchanged in ranking. `validate_test` raises `InputDataError` on hidden-test anomalies:
  unknown/unparsable adducts, polarity mismatch, non-timsTOF instrument, >5 % unusable CE,
  bad precursor m/z, empty peak lists, missing columns.
- Short lists filled from wider windows (10 → 30 → 100 ppm); raise on any empty list or >2 % short.

## Purpose

Diagnostic. A scoring error means a tripwire fired on the hidden test (a silent input problem
explains part of the LB gap); a normal score near 011's 0.238 means inputs are as assumed.

## Validation (MRR@25)

Same as 011 (ranking unchanged). Stand-in commit run: input checks passed, 13 lists filled, 0 % short,
20.4 s/molecule, total 8,628 s.

## Kaggle result

- **Public LB:** 0.238 (identical to 011): no tripwire fired, hidden-test inputs are as assumed
- **Rank:** –
- **Notebook runtime:** –
- **Submission message:** "013 = 011 + strict mode (input tripwires raise on hidden-test anomalies; short lists filled from wider windows)"
