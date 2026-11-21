# 024 · D + Dphys + physics rescore at half weight

- **Date:** 2026-11-21
- **Status:** submitted 2026-11-21 11:44 CET (ref 58662784), kernel v32; v31 (physics weight 1.0) ran clean, not submitted
- **Git commit:** `c07b8c3` (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-code` (versioned: model2), `casmi26-models` (versioned: + peakatom_Dphys), `casmi26-artifacts` and `casmi26-libext` unchanged
- **Kaggle notebook:** `bindewald/casmi26-inference` v32 (build/kernel_024b.version); v31 = weight 1.0, unsubmitted
- **Config:** 023 + `"model2": "models/peakatom_Dphys"`, `"physics_weight": 0.5` (build/cfg_024b.json)

## What changed vs 023

- A second peak-fragment model scores the window: Dphys (D retrained with physics-ranked fragments
  and each fragment's physics log-weight as input). The two window scores are combined by an
  equal-weight z-sum, mapped back to D's mean / std (prior and physics weights keep their units);
  then the physics rescore of the top 64, at weight 0.5 instead of 023's 1.0.

## Correction (2026-11-21, before submitting)

The gate number below summed z(D) + z(Dphys) + z(physics) without re-standardising the model sum.
D and Dphys correlate 0.97, so physics had about half weight there. The shipped code re-standardises
(`combine_scores`), so v31 (physics weight 1.0) is gate-equivalent np 0.563 / nplib 0.672, i.e.
023. Most of the gain is the physics weight:

| within-formula gate | np | nplib |
|---|---|---|
| 023: D + physics | 0.573 | 0.668 |
| v31: D + Dphys + physics (weight 1.0) | 0.563 | 0.672 |
| D + physics at 0.5 | 0.599 | 0.676 |
| **v32: D + Dphys + physics at 0.5** | **0.610** | **0.680** |

The 0.5 was read off the holdout gate, not tuned on np_tune (user chose to rerun with it).

## Validation

- Within-formula gate (398 queries; stored physics scores): D + physics (023) np 0.573 / nplib 0.668;
  D + Dphys + physics (unnormalised sum) np 0.610 / nplib 0.683 (vs 023: np +0.036 (+0.004 .. +0.070), nplib +0.014
  (−0.004 .. +0.034)). Every pair of peak-fragment models + physics beats 023 on both splits
  (D + E + physics np +0.028, nplib +0.015). Dphys alone does not beat D (EXPERIMENTS 2026-11-21).
- Fitted weights (5-fold CV, 10 repeats) do not beat equal weights out of fold (np 0.610, nplib 0.674).
- Smoke (parity set, 8 molecules): 10.3 s/molecule vs 9.7 for the 023 cfg, 0 errors.
- **Kaggle v31 (weight 1.0):** 400 molecules, 9.9 s/molecule, 0 errors.
- **Kaggle v32 (weight 0.5, submitted):** 400 molecules, 10.3 s/molecule, 0 errors.
- **Parity run:** deferred (user, 2026-11-21).

## Kaggle result

- **Public LB:** 0.311 (023: 0.315; within noise, ~0.035 standard error)
- **Submission message:** "024 = D + Dphys + physics rescore at weight 0.5"
