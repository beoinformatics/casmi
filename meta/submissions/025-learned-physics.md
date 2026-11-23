# 025 · D + Dphys + Learned Physics (likelihood, weight 1)

- **Date:** 2026-11-22
- **Status:** scored
- **Git commit:** `2e38747` (branch `phase-3-baseline`)
- **Kaggle dataset:** `casmi26-models` (new version: + learned_physics_w256), others unchanged
- **Kaggle notebook:** `bindewald/casmi26-inference`, version 33
- **Config:** 024 (`build/cfg_024b.json`) + `"learned_physics": "models/learned_physics_w256/model.pt"`,
  `"physics_weight": 1.0` (`build/cfg_025.json`)

## What changed vs previous submission

- The physics rescore of the top 64 candidates uses **Learned Physics** instead of Simple Physics:
  the curve + comb network (`casmi.models.fragapp.CurveCombAppearance`, width 256, 4 layers,
  3.18M parameters; `artifacts/models/fragcurvecomb_w256`, epoch 9) predicts each candidate's
  spectrum (breakdown curves over energy, shared intensity budget, H-shift comb, isotopes); score =
  mean log-likelihood of the observed intensity shares (`casmi.learned_physics.LearnedPhysicsScorer`,
  identical to the gate's `curve_ll` on 40 checked candidates). Weight 1.0 instead of 0.5.
- D and Dphys unchanged.

## Validation (within-formula MRR, 0-1, higher is better; curve gate, 364 queries)

| | np phys | np shipped | nplib phys | nplib shipped |
|---|---|---|---|---|
| 024: Simple Physics, W 0.5 | 0.448 | 0.607 | 0.594 | 0.677 |
| **025: Learned Physics (likelihood), W 1** | 0.554 | **0.646** (+0.039) | 0.675 | **0.725** (+0.048) |

- vs Simple Physics at the same weight: np +0.089 (+0.036 .. +0.142), nplib +0.061 (+0.026 .. +0.095).
- W chosen from {0.5, 1, 2} on these holdouts (small selection effect).
- Expected on the public LB: small (+0.01 .. +0.02; within-formula only, validation optimistic,
  LB noise ~0.035): mainly a "not worse" check.
- Smoke (parity set, 8 molecules): see below.

## Kaggle result

- **Public LB:** **0.330**: best own-code score (+0.015 vs 023, +0.019 vs 024; about 0.5 SE of the LB noise ~0.035)
- **Rank:** team rank 1629 of 5805 is still set by 012 (0.485, public-notebook reproduction); 0.330 alone would place about 3955th. LB median 0.441, top 0.552
- **Notebook runtime:** 4896 s total, 400 molecules in 4872 s (12.2 s/molecule), 0 errors
- **Submission message:** "025 D + Dphys + Learned Physics (likelihood) w1"

## Notes

- Adduct-aware Learned Physics (v1-v5) is not in this submission: so far it loses more on standard
  spectra than it gains on Na+/K+/Cl- (EXPERIMENTS 2026-11-22 afternoon).
