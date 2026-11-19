# 017 · ref-abl-noforward-noengine2 (diagnostic, not our code)

- **Date:** 2026-11-19
- **Status:** scored (ref 58532993)
- **Git commit:** `2659733` (scripts/ref_ablation.py)
- **Kaggle notebook:** `bindewald/casmi26-ref-noforward-noengine2`, version 1 (private)
- **Never a final candidate** (public-notebook derivative).

## What changed

- 014 + second engine off (frozen cell 32 subprocess try-block replaced by pass; ENG = {})

## Purpose

014 − 017 = the second engine's contribution (analogue propagation + two HGB rankers + RRF fusion).

## Kaggle result

- **Public LB:** 0.347

## Reading

014 (0.388) − 017 (0.347) = **+0.041 from the second engine** (analogue propagation + two HGB
rankers, RRF fusion at weight 0.6, rank-2 insertion of its top pick); about 1 SE of LB noise, so
"small but probably real". What is left in 017 is the main engine + gated PubChem channel
(≈ +0.01, 014 − 015): main engine alone ≈ 0.34 on its 0.7M train ∪ COCONUT pool. Our 010 = 0.247
on the 2.84M pool; 016b tests how much of that 0.09 gap is the pool.
- **Submission message:** "REF-ABL C: A + second engine off (diagnostic, not a final candidate)"
