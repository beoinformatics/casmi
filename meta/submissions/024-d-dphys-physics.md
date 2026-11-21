# 024 · D + Dphys + physics rescore

- **Date:** 2026-11-21
- **Status:** pending (datasets + kernel run)
- **Git commit:** `c07b8c3` (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-code` (versioned: model2), `casmi26-models` (versioned: + peakatom_Dphys), `casmi26-artifacts` and `casmi26-libext` unchanged
- **Kaggle notebook:** `bindewald/casmi26-inference`, version in build/kernel_024.version
- **Config:** 023 + `"model2": "models/peakatom_Dphys"` (build/cfg_024.json)

## What changed vs 023

- A second peak-fragment model scores the window: Dphys (D retrained with physics-ranked fragments
  and each fragment's physics log-weight as input). The two window scores are combined by an
  equal-weight z-sum, mapped back to D's mean / std (prior and physics weights keep their units);
  then the physics rescore of the top 64 as in 023.

## Validation

- Within-formula gate (398 queries; stored physics scores): D + physics (023) np 0.573 / nplib 0.668;
  **D + Dphys + physics np 0.610 / nplib 0.683** (vs 023: np +0.036 (+0.004 .. +0.070), nplib +0.014
  (−0.004 .. +0.034)). Every pair of peak-fragment models + physics beats 023 on both splits
  (D + E + physics np +0.028, nplib +0.015). Dphys alone does not beat D (EXPERIMENTS 2026-11-21).
- Fitted weights (5-fold CV, 10 repeats) do not beat equal weights out of fold (np 0.610, nplib 0.674).
- Smoke (parity set, 8 molecules): 10.3 s/molecule vs 9.7 for the 023 cfg, 0 errors.
- **Parity run:** pending.

## Kaggle result

- **Public LB:** –
- **Submission message:** "024 = D + Dphys + physics rescore"
