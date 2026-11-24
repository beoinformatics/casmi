# 026c · 026a + formula-word (weight 1)

- **Date:** 2026-11-24
- **Status:** submitted 20:15 CET, scoring
- **Git commit:** branch `phase-3-baseline`, same code as 026b
- **Kaggle dataset:** unchanged from 026b
- **Config:** build/cfg_026c.json = 026a + `formula_word: models/formulaword_v1/model.pt`, `physics2_weight 1`

## Ablation chain (user, 2026-11-24: one new term per submission)

025 (D + Dphys + LP, prior 0.1) -> 026a (prior 0) -> 026c (+ FW) -> 026d (+ S, plausibility prior)

## Prediction (written before the result)

Gate cls2 wf: adding FW to D + LP changes np -0.018, nplib -0.025, dev +-0.000 -> expected **026a -0.01 .. +0.00**. An LB clearly above 026a means FW helps on the hidden test beyond what the gate sees.

## Kaggle result

- **Public LB:** **0.351**: best own-code score; +0.023 vs 026a (FW's contribution), +0.021 vs 025. The gate predicted -0.01..0: it underrates FW on the hidden test (as in 026b, +0.03 above prediction). Within 1 SE (0.035).
- **Notebook runtime:** 7228 s total, 400 molecules in 7196 s (18.0 s/molecule), 0 errors
- **Submission ref:** 58846918
