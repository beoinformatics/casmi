# 026a · 025 with prior 0

- **Date:** 2026-11-24
- **Status:** scored
- **Git commit:** branch `phase-3-baseline`, same code as 026b
- **Kaggle dataset:** unchanged from 026b
- **Config:** build/cfg_026a.json = 025 with `prior_weight 0`

## Ablation chain (user, 2026-11-24: one new term per submission)

025 (D + Dphys + LP, prior 0.1) -> 026a (prior 0) -> 026c (+ FW) -> 026d (+ S, plausibility prior)

## Prediction (written before the result)

025 LB 0.330 + prior effect. Doc-neutral validation: dropping the prior is worth +0.03..+0.09 on cls2 (D + 0.1 prior doc-neutral vs D alone); prior alone on the LB 0.10 (001). Expected **about 0.34..0.36**; 004 (prior 0.1 -> 0.05, -0.016) argues for ~0.32. Either way within ~1 SE (0.035).

## Kaggle result

- **Public LB:** **0.328** (-0.002 vs 025: the documentation prior is neutral on the hidden test; prediction 0.34..0.36 too optimistic)
- **Notebook runtime:** 7531 s total, 400 molecules in 7488 s (18.7 s/molecule), 0 errors
- **Submission ref:** 58841746
