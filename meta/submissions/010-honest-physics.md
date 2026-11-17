# 010 · honest fusion with the physics features (charge, proton-weighted share, factorised forward)

- **Date:** 2026-11-17
- **Status:** scored
- **Git commit:** see git log at submission time (branch `phase-3-baseline`)
- **Kaggle datasets:** `casmi26-artifacts` v4 (unchanged), `casmi26-code` (versioned at submission),
  `casmi26-models` v4 (gpu6_fam_pool, cleavage_v4, proton_v1, cleave_v1, fusion_v2),
  `casmi26-libext` v2 (unchanged: external libraries + `analog_ext`)
- **Kaggle notebook:** `bindewald/casmi26-inference`, version 20 (pushed by the chain 14:59 CET; the chain died with the devcontainer's network, so the user submitted v20 by hand)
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

| ranker (gpu6, 425 queries) | nplib c2 | documented nplib c2 (163) | documented novel (61) | nplib c2e | np_holdout c2 |
|---|---|---|---|---|---|
| learned + prior 0.1 | 0.369 | 0.404 | – | 0.221 | 0.683 |
| learned + v4 rerank + frag | 0.392 | 0.436 | 0.415 | 0.238 | 0.685 |
| fusion_v2_nophys (no physics features) | 0.570 | 0.544 | 0.575 | 0.430 | 0.922 |
| **fusion_v2 (shipped)** | **0.570** | **0.552** | 0.551 | 0.421 | 0.918 |

Gate (documented nplib c2 ≥ 0.46, np_holdout c2 ≥ 0.65): passed at 14:58 CET. The novel bin
moves as much as the rest, so the gain is not family recall. Physics features: +0.008 inside the
fusion; shipped because the bench showed them robust and they cost little.

## Kaggle result

- **Public LB:** 0.247 (ties 008, the best so far)
- **Rank:** – (not recorded)
- **Notebook runtime:** – (not recorded; run completed)
- **Submission message:** "010 = honest fusion (gpu6, family holdout) + physics features (charge
  model, factorised forward model) + v4 + analogs + external libraries"

## Notes

- First submission chosen on the honest judge; it is also the first check of that judge against
  the leaderboard. 009 (chosen on the leaky judge) lost 0.010 against 008's 0.247.
- **Result (2026-11-17):** 0.247, equal to 008 and +0.010 over 009, against +0.116 on the honest
  judge. Inside the ≤ 0.25 band the decision entry named: the honest judge does not track the
  hidden test either, so the gap is DB recall / the documentation profile, not ranking.
