# 016 · 010 on the train ∪ COCONUT pool

- **Date:** 2026-11-19 (built 2026-11-18)
- **Status:** submitted 01:38 CET (ref 58532588, kernel v23), **failed: Notebook Threw Exception** (hidden-test rerun)
- **Git commit:** `6c389a4` (branch `phase-3-baseline`)
- **Kaggle notebook:** `bindewald/casmi26-inference` (version pushed 2026-11-18 evening)
- **Config:** 010 config + `"db": "db"`, `"db_keep": ["in_train", "in_coconut"]`

## What changed vs 010

- Candidate DB restricted to rows flagged `in_train` or `in_coconut`: 702,201 of 2,840,311
  (the public engines' pool is train ∪ COCONUT, 710,701). No PubChem-only structures.
  Everything else (fusion_v2, proton/cleavage physics features, external libraries, analog
  propagation, generated candidates) unchanged.

## Why

Ablations 014/015: the reference's main engine alone reaches ~0.35 with a method close to our 009/010
(library, analog propagation, spectrum→FP model, MetFrag-lite, subformula, generated derivatives,
LightGBM lambdarank). Its PubChem channel is worth ~0.01. The largest visible difference is the
candidate pool (0.7M vs our 2.84M). 016 isolates that.

## Local stand-in check (30 molecules)

Median window 70 candidates (vs ~160 with the 2.84M DB); 6/30 lists filled from a wider window,
0 short; 11.9 s/molecule.

## Kaggle result

- **Public LB:** –
- **Notebook runtime:** –

## Failure (2026-11-19)

Hidden-test rerun threw. Reproduced locally (synthetic masses in pool gaps): the 013 strict tripwire
`STRICT: no candidates for <mid> at any window (10, 30, 100 ppm)`: some hidden-test molecule has no
train ∪ COCONUT structure within 100 ppm (the stand-in test is all train structures, so the commit
run passed). Fix `463fb1f`: after the restricted windows, slots still empty are filled from the
full DB (so PubChem-only structures can only appear below every restricted-pool candidate). List
lengths now equal 010's on the same input. Resubmit as 016b.
