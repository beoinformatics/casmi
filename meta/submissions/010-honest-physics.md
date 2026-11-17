# 010 · honest fusion with the physics features (charge, proton-weighted share, factorised forward)

- **Date:** 2026-11-17
- **Status:** pending
- **Git commit:** see git log at submission time (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-artifacts` v4 (unchanged), `casmi26-code` (versioned at submission),
  `casmi26-models` v4 (gpu6_fam_pool, cleavage_v4, proton_v1, cleave_v1, fusion_v2),
  `casmi26-libext` v2 (unchanged: external libraries + `analog_ext`)
- **Kaggle notebook:** `bindewald/casmi26-inference`, version (filled by the chain)
- **Config:** `{"ranker": "fusion", "model": "models/gpu6_fam_pool", "prior_weight": 0.1,
  "fwd_model": "models/cleavage_v4", "fwd_weight": 0.15, "frag_weight": 0.1, "rerank_top_k": 30,
  "rerank_max_heavy": 45, "rerank_adducts": ["[M+H]+", "[M-H]-"],
  "library_extra": ["library_ext_massbank", "library_ext_gnps"], "fusion": "models/fusion_v2",
  "analog": "analog_ext", "analog_exact": 300, "generate": true,
  "proton_model": "models/proton_v1", "cleave_model": "models/cleave_v1"}`

## What changed vs previous submission (009)

- **Honest components throughout.** Contrastive model `gpu6_fam_pool` (gpu3 recipe, every training
  structure within Tanimoto 0.70 of a validation answer *or* a fusion-pool structure excluded:
  13,607 structures), fusion `fusion_v2` trained on pool + np_tune windows featurised with that
  model, so no family recall inflates either the features or the judge.
- **Physics features** (track 4): `frag_charge`, `frag_share_p` (learned "who keeps the charge",
  `proton_v1`, 0.93 on held-out scaffold families), `ffm_cos` / `ffm_share` (factorised forward
  model: proton × cleavage factors, `cleave_v1` AUC 0.90), energy features `ce_order` /
  `ce_low_share`; `frag_share_w` kept unmixed.
- Everything else as 009 (v4 rerank, external libraries, analog propagation, generated candidates,
  2.84M DB).

## Validation (MRR@25, honest judge: documented nplib c2 with the family holdout)

Filled by the chain from `artifacts/pod_fus/eval/fusion_fusion_v2.json` (and the ablation without
the physics features, `fusion_v2_nophys`). Reference points on the same 425 queries: learned gpu6
+ prior 0.1 → documented nplib c2 0.404; + v4 rerank + fragment score → 0.436; candidate bench
re-sort of the top 30 with fwd + fragment + ffm features → 0.537.

## Kaggle result

- **Public LB:** –
- **Rank:** –
- **Notebook runtime:** –
- **Submission message:** "010 = honest fusion (gpu6, family holdout) + physics features (charge
  model, factorised forward model) + v4 + analogs + external libraries"

## Notes

- First submission chosen on the honest judge; it is also the first check of that judge against
  the leaderboard. 009 (chosen on the leaky judge) lost 0.010 against 008's 0.247.
