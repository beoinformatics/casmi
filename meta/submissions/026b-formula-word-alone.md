# 026b · formula-word alone (top 64 of D + Dphys), prior 0

- **Date:** 2026-11-24
- **Status:** scored
- **Git commit:** see `git log` (branch `phase-3-baseline`), after "pipeline: pass physics2_weight"
- **Kaggle dataset:** `casmi26-models` (+ formulaword_v1), `casmi26-code` (+ casmi/formula_word_scorer.py)
- **Config:** `build/cfg_026b.json` = 025 without Learned Physics, `prior_weight 0`,
  `"formula_word": "models/formulaword_v1/model.pt"`, `"physics2_weight": 20`

## What changed vs 025

- D + Dphys still choose the top 64 of the window; **the formula-word model orders them**
  (weight 20 x std, so it dominates). Learned Physics off.
- **Documentation prior off** (0.1 -> 0).
- Parity: the pipeline scorer reproduces the gate's FW values exactly (32 candidates, max diff 0).

## Prediction (written before the result)

| | gate within-formula (all / np / nplib) | expected LB |
|---|---|---|
| 025 (shipped) | 0.656 / 0.605 / 0.685 | 0.330 (measured) |
| **026b** | about 0.49 / 0.520 / 0.473 (FW alone) | **about 0.25** (gate -> LB slope 0.46) |

The prior goes to 0 at the same time; doc-neutral validation says that is worth about
+0.02..+0.04 on its own (026a measures it separately). An LB clearly above ~0.30 would mean the
gate underrates formula-word on the hidden test.

## Kaggle result

- **Public LB:** 0.28 (expected about 0.25; 025: 0.330). Above the prediction, but below the
  ~0.30 threshold, and within noise of it (SE ~0.035). FW alone holds its own; gate's
  underrating of FW on the hidden test is at most mild.
- **Notebook runtime:**
