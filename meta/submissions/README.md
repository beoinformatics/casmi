# Submissions

Each Kaggle submission gets one page, `NNN-short-name.md`, created from `_template.md`.
**Every submission also gets a parity run of its exact pipeline cfg** on the validation molecules
(`artifacts/parity`, c2 masking via `holdout_ik14`; see `build/rerun_versions.sh`), with the
per-molecule output kept as `artifacts/val_by_version/NNN.csv`. These are the inputs of the
LB calibration (`meta/plan_lb_calibration.md`); without them each version has to be rerun. Add the
page *before* submitting, and fill in the leaderboard result once it's scored. Use the
validation numbers for decisions; the public LB is a small, noisy subset of the test set.

## Prediction track record (LB, higher better; predictions written before submitting)

From 29 Nov every page carries a shrunk prediction (LB gains have run at ~1/3-1/2 of validation
gains); fill the actual here when scored.

| # | Prediction | Actual | Error |
|---|---|---|---|
| 026b | 0.25 (gate) | 0.280 | +0.03 (pessimistic) |
| 026c | below 026a (gate: FW -0.02) | 0.351 (+0.023) | pessimistic |
| 028d | flat to slightly below 0.368 | 0.334 | -0.03 (optimistic) |
| 028g | 0.373-0.378 | 0.372 | ~0 |
| 028h | 0.45-0.47 ("bull case") / base 0.39-0.40 | 0.344 | -0.05 to -0.12 (optimistic) |
| 029b | 0.39-0.40 (shrunk; raw predictor 0.428) | 0.349 | -0.04 to -0.08 (optimistic) |
| 029c | 0.37-0.39 (shrunk) | 0.324 | -0.05 to -0.07 (optimistic) |


| # | Date | Page | Val blend (np_holdout) | Public LB | Rank | Status |
|---|---|---|---:|---:|---:|---|
| 001 | 2026-11-14 | [001-baseline](001-baseline.md) | 0.530 | 0.175 | ~4274 / 5272 | scored |
| 002 | 2026-11-14 | [002-full-pubchem](002-full-pubchem.md) | 0.529 | 0.181 | ~4200 / 5272 | scored |
| 003 | 2026-11-15 | [003-learned-ranker](003-learned-ranker.md) | 0.534 | 0.239 | ~4030 / 5300 | scored |
| 004 | 2026-11-15 | [004-gpu3-pw005](004-gpu3-pw005.md) | 0.489 | 0.223 | (003 remains best) | scored |
| 005 | 2026-11-15 | [005-forward-rerank](005-forward-rerank.md) | – | **0.243** | ~4032 / 5337 | scored |
| 006 | 2026-11-15 | [006-doc-prior](006-doc-prior.md) | – | 0.240 | (005 remains best) | scored |
| 007 | 2026-11-16 | [007-full-db-learned](007-full-db-learned.md) | nplib c2e 0.363 | 0.225 | (005 remains best) full-PubChem DB (90M) under the learned ranker | scored |
| 008 | 2026-11-16 | [008-external-libraries](008-external-libraries.md) | c1x np_tune 0.895 / nplib 0.849 | 0.247 | **best so far** (+0.004, noise); 005 + MassBank/GNPS reference spectra | scored |
| 009 | 2026-11-17 | [009-analog-fusion](009-analog-fusion.md) | documented nplib c2 0.626 (008: 0.512); np_holdout c2 0.844 | 0.237 | −0.010 (noise): pool-trained fusion + analog propagation + generated candidates + cleavage v4; validation gain did not transfer | scored |
| 010 | 2026-11-17 | [010-honest-physics](010-honest-physics.md) | documented nplib c2 0.552 (honest judge); np_holdout c2 0.918 | 0.247 | ties 008 (best); +0.010 vs 009; honest fusion + physics features | scored |
| 011 | 2026-11-17 | [011-two-tier](011-two-tier.md) | np_holdout c2 0.905; nplib c2 0.529 | 0.238 | (008/010 remain best) | scored; no gain: curated main pool + gated full-PubChem slots 2/4/6 |
| 012 | 2026-11-18 | [012-ref-public-488](012-ref-public-488.md) | – (not our code) | 0.485 | reproduced | REF diagnostic: unchanged public 0.488 notebook; never a final candidate |
| 013 | 2026-11-18 | [013-strict-mode](013-strict-mode.md) | = 011 | 0.238 | = 011 | tripwire passed: no input anomaly on hidden test; gap is model/prior quality |
| 014 | 2026-11-18 | [014-ref-abl-noforward](014-ref-abl-noforward.md) | – (not our code) | 0.388 | −0.097 vs 012 | REF ablation: 012 with ICEBERG / GLACIER / N1 scoring budgets set to 1 s (frozen cell 41, 3 lines) |
| 015 | 2026-11-18 | [015-ref-abl-noforward-nopubchem](015-ref-abl-noforward-nopubchem.md) | – (not our code) | 0.378 | −0.010 vs 014 | REF ablation: 014 + PubChem channel off (frozen cell 34 subprocess try-block replaced by pass; PC = {}) |
| 016 | 2026-11-19 | [016-pool-train-coconut](016-pool-train-coconut.md) | error | – | – | 010 + candidate pool train ∪ COCONUT (702k); probe for the pool lever |
| 016b | 2026-11-19 | [016b-pool-train-coconut-fill](016b-pool-train-coconut-fill.md) | – | 0.259 | – | 016 + full-DB fill for unfillable slots (016 threw) |
| 017 | 2026-11-19 | [017-ref-abl-noforward-noengine2](017-ref-abl-noforward-noengine2.md) | – (not our code) | 0.347 | – | REF ablation: 014 + second engine off |
| 018 | 2026-11-20 | [018-peak-fragment](018-peak-fragment.md) | within-formula np 0.544 / nplib 0.630 (merged 0.459 / 0.565) | **0.282** | best own | peak-to-fragment cross-attention model, simple learned ranker, train ∪ COCONUT pool | scored |
| 019 | 2026-11-20 | [019-reverse-attention](019-reverse-attention.md) | within-formula np 0.565 / nplib 0.650 | 0.288 | +0.006 vs 018 (noise) | peak-fragment model D: reverse attention (fragments attend to peaks) | scored |
| 020 | 2026-11-20 | [020-sinkhorn](020-sinkhorn.md) | within-formula np 0.525 / nplib 0.629 | 0.283 | +0.001 vs 018 (noise) | peak-fragment model C: Sinkhorn assignment, fixed cap 2 | scored |
| 021 | 2026-11-20 | [021-reverse-sinkhorn](021-reverse-sinkhorn.md) | gate pending (OOM; rerun queued) | **0.290** | best own; = 019 within noise | peak-fragment model E: reverse attention + fixed cap | scored |
| 022 | 2026-11-20 | [022-physics-only](022-physics-only.md) | within-formula np 0.458 / nplib 0.590 (physics alone) | 0.256 | −0.034 vs 021 | physics only: training-free fragment counts × bond barriers, no learned ranker | scored |
| 023 | 2026-11-21 | [023-d-plus-physics](023-d-plus-physics.md) | within-formula np 0.573 / nplib 0.668 (D + cos_vAll) | **0.315** | +0.027 vs 019 (D), +0.025 vs 021; best own | D + physics rescore (top 64, counted ion variants) | scored |
| 024 | 2026-11-21 | [024-d-dphys-physics](024-d-dphys-physics.md) | within-formula np 0.610 / nplib 0.680 (D + Dphys + 0.5 cos_vAll) | 0.311 | −0.004 vs 023 (noise) | D + Dphys (equal-weight z-sum) + physics rescore at weight 0.5 | scored |
| 025 | 2026-11-22 | [025-learned-physics](025-learned-physics.md) | within-formula np 0.646 / nplib 0.725 (D + Dphys + Learned Physics, W 1) | **0.330** | +0.015 vs 023; best own | Learned Physics (curve + comb network, w256) replaces Simple Physics in the top-64 rescore | scored |
| 026b | 2026-11-24 | [026b-formula-word-alone](026b-formula-word-alone.md) | within-formula ~0.49 / np 0.520 / nplib 0.473 (FW alone) | 0.28 | −0.05 vs 025; above the 0.25 prediction | formula-word model alone orders the top 64 of D + Dphys, prior 0 | scored |
| 026b | 2026-11-24 | [026b-formula-word-alone](026b-formula-word-alone.md) | gate FW alone np 0.520 / nplib 0.473 (expected LB 0.25) | 0.280 | -0.050 vs 025; = 018 (D alone) | formula-word orders the top 64 of D + Dphys; prior 0 | scored |
| 026a | 2026-11-24 | [026a-prior-off](026a-prior-off.md) | doc-neutral validation: prior costs 0.03-0.09 | 0.328 | -0.002 vs 025 (prior neutral) | 025 with prior_weight 0 | scored |
| 026a | 2026-11-24 | [026a-prior-off](026a-prior-off.md) | = 025 (doc-neutral) | 0.328 | −0.002 vs 025 (noise) | 025 with prior 0.1 → 0 | scored |
| 026c | 2026-11-24 | [026c-plus-formula-word](026c-plus-formula-word.md) | gate: + FW np -0.018 / nplib -0.025 | **0.351** | +0.023 vs 026a; best own | 026a + formula-word rescore (weight 1) | scored |
| 026d | 2026-11-25 | [026d-formula-word-v2](026d-formula-word-v2.md) | gate: v2 −0.007 vs v1 in the 026c combination | 0.342 | −0.009 vs 026c (noise) | 026c with formula-word v2 final | scored |
| 026k | 2026-11-25 | [026k-np-pool-full](026k-np-pool-full.md) | pool: np answers covered 95.5 % (vs 94.3 %), median window 51 (vs 59) | **0.361** | +0.010 vs 026c; best own | 026c with NP pool DB (638k: train − e180-only + COCONUT + 117k NP depositors) | scored |
| 026l | 2026-11-25 | [026l-lp-ftmore](026l-lp-ftmore.md) | gate: LP fine-tune −0.017 vs w256 in combination | 0.338 | −0.013 vs 026c (noise) | 026c with Learned Physics fine-tuned on 122k molecules | scored |
| 026m | 2026-11-25 | [026m-np-pool-lp-ftmore](026m-np-pool-lp-ftmore.md) | gate: LP fine-tune −0.017 vs w256 | 0.351 | −0.010 vs 026k (noise) | 026k with Learned Physics fine-tuned on 122k molecules | scored |
| 026p | 2026-11-25 | [026p-lib-threshold-085](026p-lib-threshold-085.md) | stage breakdown: library slots cost c2 queries 0.24 (np) / 0.39 (nplib) | 0.346 | −0.015 vs 026k (noise) | 026k with library-hit threshold 0.85 | scored |
| 026n | 2026-11-26 | [026n-np-pool-pmid5](026n-np-pool-pmid5.md) | pool: + PubChem PMID ≥ 5 (975,653 rows) | 0.356 | −0.005 vs 026k | 026k + PMID ≥ 5 pool | scored |
| 026o | 2026-11-26 | [026o-np-pool-iceberg](026o-np-pool-iceberg.md) | local within-formula MRR ICEBERG 0.690 vs LP 0.555 | 0.372 | +0.011 vs 026k | 026k + ICEBERG (public pkg) top 40 lam 1 | scored |
| 026q | 2026-11-26 | [026q-fraghub-library](026q-fraghub-library.md) | + 86k FragHub spectra / 35k structures | 0.361 | ±0.000 vs 026k | 026k + FragHub library | scored |
| 026r | 2026-11-26 | [026r-dcut](026r-dcut.md) | gate: Dcut − D +0.024 within-formula | 0.368 | +0.007 vs 026k | 026k with Dcut for D | scored |
| 026s | 2026-11-26 | [026s-dcut-d2](026s-dcut-d2.md) | holdout cross-entropy 0.180 vs Dcut 0.197 | 0.366 | | 026k with Dcut-d2 for D | shipped |
| 026t | 2026-11-26 | [026t-dcut-d2att](026t-dcut-d2att.md) | holdout cross-entropy 0.168 vs Dcut 0.197 | 0.363 | | 026k with Dcut-d2att for D | shipped |
| 026u | 2026-11-26 | [026u-dcut-iceberg-top100-lam1](026u-dcut-iceberg-top100-lam1.md) | 026o +0.011, 026r +0.007 | **0.371** | | 026r + ICEBERG top 100 lam 1 | +0.003 vs 026r: ICEBERG adds nothing on Dcut |
| 026v | 2026-11-26 | [026v-dcut-iceberg-top40-lam2](026v-dcut-iceberg-top40-lam2.md) | 026o +0.011, 026r +0.007 | – | | 026r + ICEBERG top 40 lam 2 | shipped |
| 026w | 2026-11-26 | [026w-dcut-analog-vote](026w-dcut-analog-vote.md) | windows: + vote 0.5 np +0.052 / nplib +0.024 on the full stack | 0.360 | | 026r + analog vote 0.5 | shipped |
| 026x | 2026-11-26 | [026x-analog-generation](026x-analog-generation.md) | np_holdout c3 MRR 0.235 (75 q) vs ~0 | – | | 026w + analog generation | shipped |
| 026y | 2026-11-26 | [026y-weak-stratum-diagnostic](026y-weak-stratum-diagnostic.md) | diagnostic (weak-stratum share of 026r) | 0.127 | | 026r, weak stratum only | shipped |
| 026x2 | 2026-11-26 | [026x-analog-generation](026x-analog-generation.md) | block from rank 3: c2 nplib −0.02, c3 +0.06/+0.10 | 0.358 | | 026w + generation as a rank-3 block | shipped |
| 027a | 2026-11-28 | [027a-pmid-prior](027a-pmid-prior.md) | cache: np c1 +0.064 / c2 +0.153 top-1 (documented-answer bias) | 0.378 | | 026r + literature prior 0.15 | scored (+0.010 vs 026r; best own, noise) |
| 027b | 2026-11-29 | [027b-lp-max-heavy-80](027b-lp-max-heavy-80.md) | LP silent on 4 % of np answers | – | | 026r + LP max_heavy 80 | moved to 29 Nov |
| 027c | 2026-11-29 | [027c-fw-0.5](027c-fw-0.5.md) | z-sum rebuild np +0.008 / nplib +0.022 | – | | 026r with FW 0.5 | moved to 29 Nov |
| 026z1 | 2026-11-28 | [026y-weak-stratum-diagnostic](026y-weak-stratum-diagnostic.md) | diagnostic (negative-mode molecules only) | 0.224 | | 026r, neg-mode only | scored |
| 026z2 | 2026-11-28 | [026y-weak-stratum-diagnostic](026y-weak-stratum-diagnostic.md) | diagnostic (positive, cos >= 0.825 only) | 0.016 | | 026r, strong positive only | scored |
| 026z3 | 2026-11-28 | [026z3-ref-negative-mode](026z3-ref-negative-mode.md) | REF diagnostic: public notebook, negative-mode molecules only (vs 026z1) | 0.311 | | public 0.488, neg-mode only | scored |
| 027d | 2026-11-28 | [027d-out-of-pool](027d-out-of-pool.md) | diagnostic: only candidates outside the 638k pool (2.30M rows), no hits, no fill | 0.007 | | 026r stack, out-of-pool only | scored |
| 027e | 2026-11-28 | [027e-dcut-ensemble](027e-dcut-ensemble.md) | model alone within-formula np 0.566 -> 0.622, rank 1 +8 of 125 | 0.372 | | 026r with a 6-model Dcut ensemble | scored (+0.004 vs 026r, noise; 48 s/molecule) |
| 027f | 2026-11-29 | [027f-ensemble-pmid](027f-ensemble-pmid.md) | none (combination of 027a + 027e) | – | | 027e + pmid prior 0.15 | |
| 028a | 2026-11-29 | [028a-hit-threshold-09](028a-hit-threshold-09.md) | none (LB probe) | 0.353 | | 026r, hit threshold 0.7 -> 0.9 | scored (−0.015 vs 026r) |
| 028b | 2026-11-29 | [028b-hit-threshold-09-neg](028b-hit-threshold-09-neg.md) | diagnostic, vs 026z1 0.224 | – | | 028a, neg-mode only | |
| 028c | 2026-11-29 | [028c-entropy-similarity](028c-entropy-similarity.md) | c1 AUC true vs false hit 0.864 -> 0.895 | 0.370 | | 026r, entropy similarity, max | scored (+0.002 vs 026r; tie) |
| 028d | 2026-11-29 | [028d-cross-polarity-neg](028d-cross-polarity-neg.md) | vs 026r 0.368; window top-1 0.444 -> 0.607 (neg queries, answer neg refs removed) | 0.334 | | 026r + cross-polarity term | scored (−0.034 vs 026r: term hurts; dropped) |
| 028e | 2026-11-29 | [028e-lp-adduct-aware](028e-lp-adduct-aware.md) | curve gate np +0.021 / nplib -0.017 within-formula MRR; Na/K/Cl queries np +0.016, nplib +0.046 | – | | 026r with adduct-aware Learned Physics | |
| 028f | 2026-11-29 | [028f-lp-adduct-xpol](028f-lp-adduct-xpol.md) | none (028d + 028e) | – | | 026r + adduct-aware LP + cross-polarity term | |
| 028g | 2026-11-29 | [028g-lp-hybrid](028g-lp-hybrid.md) | curve gate hybrid np 0.554 -> 0.570, nplib 0.675 -> 0.699 | 0.372 | | 026r + hybrid Learned Physics (adduct4c for Na/K/Cl spectra) | scored (+0.004 vs 026r, noise; ties best) |
| 028h | 2026-11-29 | [028h-lp-hybrid-xpol](028h-lp-hybrid-xpol.md) | curve gate hybrid np 0.554 -> 0.570, nplib 0.675 -> 0.699 | 0.344 | | 028g + cross-polarity term | scored (−0.024 vs 026r; xpol cost) |
| 029a | 2026-11-29 | [029a-dcut-d2-np8-hybrid](029a-dcut-d2-np8-hybrid.md) | LB-weighted model MRR 0.341 vs Dcut 0.324 | 0.375 | | 028g with Dcut-d2_np8 as main model | scored (+0.003 vs 028g; tie) |
| 029b | 2026-11-29 | [029b-trust-ranker](029b-trust-ranker.md) | CV: 5 of 6 cells up; predicted LB 0.362 -> 0.428 | 0.349 | | 026r + learned library-trust ranker | scored (−0.019 vs 026r) |
| 029c | 2026-11-29 | [029c-analog-ranker](029c-analog-ranker.md) | CV c2-far: nplib 0.614 -> 0.719, np 0.572 -> 0.694 (window order) | 0.324 | | 026r + learned analog ranker, no hits rule | scored (−0.044 vs 026r) |
| 029d | 2026-12-06 | [029d-dcut-all-structures](029d-dcut-all-structures.md) | – (validation structures in training) | 0.371 | | 029a with Dcut-d2_np8_all | scored 0.371 (−0.004 vs 029a) |
| 029e | 2026-11-30 | [029e-glacier](029e-glacier.md) | 014 ablation: public forward pass +0.097 | 0.379 | | 029a + GLACIER final pass | +0.004 vs 029a (noise); predicted +0.02 to +0.06 |
| 030a | 2026-12-01 | [030a-two-level](030a-two-level.md) | smoke only | | | 029a + two-level ranking, channels lib + db | scored 0.346 (−0.029 vs 029a) |
| 030b | 2026-12-01 | [030b-two-level](030b-two-level.md) | smoke only | | | 029a + two-level ranking, channels lib + dcut + lp + fw | scored 0.357 (−0.018 vs 029a) |
| 031a | 2026-12-01 | [031a-fork514-lp](031a-fork514-lp.md) | LP vs ICEBERG on ICEBERG-unseen: fused 0.730 vs 0.664 (n 21) | 0.511 | −0.003 vs 031c | public 0.514 stack (exp355) + our Learned Physics λ 0.5 in the same-formula fusion | scored (−0.003 vs 031c; LP adds nothing) |
| 031c | 2026-12-01 | [031c-fork514-base](031c-fork514-base.md) | control for 031a | **0.514** | control | public 0.514 stack unchanged + ICEBERG wheel fix | scored (reproduces 0.514; fork base confirmed) |
| 031b | 2026-12-02 | [031b-fork514-dcut](031b-fork514-dcut.md) | stand-in: no rank-1 harm (80 molecules) | 0.455 | −0.059 vs 031c | 031c + Dcut ensemble rank fusion λ 1.0 on the final top 25 | scored (clear loss) |
| 031d | 2026-12-02 | [031d-fork514-dch](031d-fork514-dch.md) | stand-in smoke | 0.509 | | 031c + Dcut candidate channel (DB isomers) before ICEBERG + GLACIER | scored: −0.005 vs control |
| 031e | 2026-12-02 | [031e-fork514-dchl](031e-fork514-dchl.md) | local: no push-down cost (10 molecules) | 0.514 | | 031c + Dcut candidate channel, inserted after the group's last member | scored: = control 031c |
| 031f | 2026-12-02 | [031f-fork514-glneg](031f-fork514-glneg.md) | stock GLACIER [M-H]- MRR 0.58 (chance 0.29) | 0.515 | | 031c + GLACIER on [M-H]- for negative-only molecules | scored: +0.001 (noise) |
| 031g | 2026-12-02 | [031g-fork514-dchl-glneg](031g-fork514-dchl-glneg.md) | parts checked as 031e / 031f | 0.515 | | 031e + 031f combined | scored: +0.001 (noise); **fork final** (user, 14 Dec: tie with 031c, carries two own methods) |
| 031h | 2026-12-03 | [031h-fork514-dcfuse](031h-fork514-dcfuse.md) | Dcut vs GLACIER same candidates: +0.107 on unseen nplib | 0.509 | | 031c + Dcut as third scorer in the same-formula fusion (lam 0.5) | scored: −0.005 vs control |
| 032r1 | 2026-12-04 | [032r1-fork514-ablr1](032r1-fork514-ablr1.md) | removal probe | 0.444 | | 031c minus PubChem channel | scored: −0.070 vs control (largest so far) |
| 032r2 | 2026-12-04 | [032r2-fork514-ablr2](032r2-fork514-ablr2.md) | removal probe | 0.423 | | 031c minus Engine 2 | scored: −0.091 vs control (largest) |
| 032r3 | 2026-12-04 | [032r3-fork514-ablr3](032r3-fork514-ablr3.md) | removal probe | 0.483 | | 031c minus generation | scored: −0.031 vs control (load-bearing) |
| 032r4 | 2026-12-04 | [032r4-fork514-ablr4](032r4-fork514-ablr4.md) | removal probe | 0.508 | | 031c minus external ref. spectra | scored: −0.006 (noise) |
| 032r5 | 2026-12-04 | [032r5-fork514-ablr5](032r5-fork514-ablr5.md) | removal probe | 0.473 | | 031c minus all overlays | scored: −0.041 vs control (load-bearing) |
| 033a | 2026-12-05 | [033a-tier2-pubchem](033a-tier2-pubchem.md) | smoke: −0.006 cost (gentle slots) | 0.382 | | 029a + 90M PubChem tier 2 (gentle slots, popularity, promotion) | scored 0.382 |
| 034g1 | 2026-12-05 | [034g1-fork514-graft-own](034g1-fork514-graft-own.md) | – (LB probe) | 0.438 | | 031c stack with our 029a lists in place of Engine 1's | scored 0.438 |
| 034g1r1 | 2026-12-05 | [034g1r1-graft-minus-r1](034g1r1-graft-minus-r1.md) | – (LB probe) | 0.410 | | 034g1 minus the PubChem channel | scored 0.410 |
| 034g1r2 | 2026-12-05 | [034g1r2-graft-minus-r2](034g1r2-graft-minus-r2.md) | – (LB probe) | 0.409 | | 034g1 minus Engine 2 | scored 0.409 |
| 033b | 2026-12-06 | [033b-tier2-margin-promotion](033b-tier2-margin-promotion.md) | np-h c2 0.494→0.490, c2-out 0.153→0.213 | 0.370 | | 033a + tier-2 margin promotion (rel > 0.2) | scored 0.370 |
| 033c | 2026-12-06 | [033c-main-pmid-prior](033c-main-pmid-prior.md) | – (LB probe; 027a +0.010) | 0.378 | | 033b + paper-count prior 0.15 on the main list | scored 0.378 |
| 035a | 2026-12-07 | [035a](035a.md) | c1 cache replay +0.004 | | | 033a + hit/window alternation (window leader at slot 2 under a library hit) | LB 0.380 |
| 035b | 2026-12-07 | [035b](035b.md) | – (coverage probe) | | | 029a engine on the 90M PubChem DB as the single main window (rerank depth 96) | LB 0.238 |
| 035c | 2026-12-07 | [035c](035c.md) | diag replay c2 −0.002 / c2-out +0.029 | | | 033a + tier-2 leader at rank 2 when confident (z ≥ 6), no hit | LB 0.383 |
| 035d | 2026-12-07 | [035d](035d.md) | sum of 035a + 035c | | | 033a + alternation + rank-2 rule | LB 0.381 |
| 036a | 2026-12-07 | [036a](036a.md) | – | | | 033a + analog ranker (window order, hits kept) + adduct-shifted matching | LB 0.338 |
| 037e | 2026-12-09 | [037e](037e.md) | gate Dcut + Tally +0.028 [−0.003..+0.060] (nplib +0.044) | | | 033a + Tally (SheetNet r3b) window rescore beside Dcut, z weight 1 | LB 0.371 |
| 037f | 2026-12-09 | [037f](037f.md) | gate Dcut + Tally-L +0.035 [+0.007..+0.063] (nplib +0.045) | | | 033a + Tally-L (12.4 M, step 8,000) window rescore beside Dcut, z weight 1 | LB 0.384 |
| 037g | 2026-12-09 | [037g](037g.md) | gate Dcut + 0.6 × Tally-L2 +0.052 [+0.028..+0.077] (np_holdout +0.038) | | | 033a + Tally-L2 best (mined negatives + EMA) window rescore beside Dcut, z weight 0.6 | LB 0.391 |
| 038a | 2026-12-10 | [038a-fork514-tally](038a-fork514-tally.md) | precedents 031a 0.511 / 031h 0.509 in the same slot | 0.505 | −0.009 vs 031c | 031c + Tally-L2 best as third scorer in the same-formula fusion (λ 0.6) | scored 0.505 (−0.009 vs control 031c; noise level, same slot precedents −0.003 / −0.005) |
| 038b | 2026-12-10 | [038b-organism-prior](038b-organism-prior.md) | gate np_holdout +0.145 vs prod +0.043 (doc-poor +0.179 vs +0.033) | 0.396 | +0.005 vs 037g | 037g + within-formula source-organism prior (plant 1.0, other 0.25) | scored 0.396 (best own; +0.005 vs 037g, noise level) |
| 038c | 2026-12-10 | [038c-fork514-tally-org](038c-fork514-tally-org.md) | local fusion check (coumaroyltyramine pair) | | | 038a + source-organism prior as a 4th fusion score (λ 1.0) | commit run, not submitted |
| 038d | 2026-12-10 | [038d-fork514-org](038d-fork514-org.md) | 038b +0.005 with the same prior | 0.493 | −0.021 vs 031c | organism prior hurts the fork fusion; 031c stays the fork final |
| 038e | 2026-12-10 | [038e-tally-l6b](038e-tally-l6b.md) | prod + 0.6 × TL6b +0.069 vs TL2 +0.059 (holdouts) | 0.303 | | 038b with Tally-L6b in place of Tally-L2; first own run with the time guard | −0.093 vs 038b; L2 stays |
| 038f | 2026-12-10 | [038f-tally-tl7](038f-tally-tl7.md) | LB probe (validation can't rank Tally variants) | | | 038b with Tally-L7 gate1000 (64 peaks, L6b base); guard 8.5 h | not submitted: 97 s/molecule (~10.8 h) |
| 038g | 2026-12-10 | [038g-tally-tl4](038g-tally-tl4.md) | LB probe (validation can't rank Tally variants) | 0.303 | 038b with Tally-L4 gate4000; guard 8.5 h | 0.303, identical to 038e and 038h |
| 038h | 2026-12-10 | [038h-tally-tl3](038h-tally-tl3.md) | LB probe (validation can't rank Tally variants) | 0.303 | 038b with Tally-L3 gate2000; guard 8.5 h | 0.303, identical to 038e and 038g |
| 038j | 2026-12-11 | [038j-tally-w0.3](038j-tally-w0.3.md) | LB probe: Tally weight curve | | | 038b with Tally-L2 at weight 0.3 (0.6 in 038b); guard 8.5 h | not submitted: too similar to 038b (user) |
| 038k | 2026-12-11 | [038k-tally-w1.0](038k-tally-w1.0.md) | LB probe: Tally weight curve | | | 038b with Tally-L2 at weight 1.0 (0.6 in 038b); guard 8.5 h | not submitted: too similar to 038b (user) |
| 038i | 2026-12-11 | [038i-tally-tl](038i-tally-tl.md) | LB probe (validation can't rank Tally variants) | 0.303 | 038b with Tally-L gate8000 (from scratch, 12.4 M); guard 8.5 h | 0.303: old guard fired (4th identical score) |
| 038gv2 | 2026-12-11 | [038g](038g-tally-tl4.md) | re-run of 038g with the fixed time guard | 0.310 | 038b with Tally-L4; guard fixed (warm-up excluded, first check at 20, 8.5 h) | 0.310, identical again: fixed guard fired at molecule 20 |
| 038hv2 | 2026-12-11 | [038h](038h-tally-tl3.md) | re-run of 038h with the fixed time guard | 0.310 | 038b with Tally-L3; guard fixed (warm-up excluded, first check at 20, 8.5 h) | 0.310, identical again: fixed guard fired at molecule 20 |
| 038ev2 | 2026-12-11 | [038e](038e-tally-l6b.md) | re-run of 038e with the fixed time guard | 0.310 | 038b with Tally-L6b; guard fixed (warm-up excluded, first check at 20, 8.5 h) | 0.310, identical again: fixed guard fired at molecule 20 |
| 038e3 | 2026-12-11 | [038e](038e-tally-l6b.md) | like-for-like: 038b with Tally-L6b, no guard | 0.395 | −0.001 vs 038b | L6b = L2 on the LB; run finished without a guard |
| 038w1 | 2026-12-12 | [038w1-wiggle](038w1-wiggle.md) | random joint knob step (seed 12) | 0.371 | −0.025 vs 038b | 038b with all fusion knobs wiggled: physics_weight 1.0 -> 0.708, physics2_weight 1.0 -> 1.858, s... | scored 0.371; 038b stays the own final |
| 038w2 | 2026-12-12 | [038w2-wiggle](038w2-wiggle.md) | random joint knob step (seed 12) | 0.393 | −0.003 vs 038b | 038b with all fusion knobs wiggled: physics_weight 1.0 -> 1.732, physics2_weight 1.0 -> 1.643, s... | scored 0.393; 038b stays the own final |
| 038w3 | 2026-12-12 | [038w3-wiggle](038w3-wiggle.md) | random joint knob step (seed 12) | 0.380 | −0.016 vs 038b | 038b with all fusion knobs wiggled: physics_weight 1.0 -> 0.957, physics2_weight 1.0 -> 1.809, s... | scored 0.38; 038b stays the own final |
| 038w4 | 2026-12-12 | [038w4-wiggle](038w4-wiggle.md) | random joint knob step (seed 12) | 0.395 | −0.001 vs 038b | 038b with all fusion knobs wiggled: physics_weight 1.0 -> 0.547, physics2_weight 1.0 -> 1.832, s... | scored 0.395; 038b stays the own final |
| 038p1 | 2026-12-13 | [038p1-prior-0.05](038p1-prior-0.05.md) | neutral (026a −0.002, 033c +0.008) | | | 038b with the documentation prior at 0.05 | built; dropped (user: one prior slot, 038p2 goes) |
| 038p2 | 2026-12-13 | [038p2-prior-0.10](038p2-prior-0.10.md) | neutral (026a −0.002, 033c +0.008) | 0.397 | +0.001 vs 038b | 038b with the documentation prior at 0.10 | scored 0.397; **own final** (user, 14 Dec: tie with 038b, full methodology) |
| 038w5 | 2026-12-13 | [038w5-wiggle](038w5-wiggle.md) | random joint knob step, wider (seed 13) | 0.369 | −0.027 vs 038b | 038b with all fusion knobs wiggled: physics_weight 1.0 -> 2.75, physics2_weight 1.0 -> 2.678, sh... | scored 0.369; 038b stays the own final |
| 038w6 | 2026-12-13 | [038w6-wiggle](038w6-wiggle.md) | antithetic mirror of 038w5 | 0.364 | −0.032 vs 038b | 038b with all fusion knobs wiggled: physics_weight 1.0 -> 0.364, physics2_weight 1.0 -> 0.373, s... | scored 0.364; 038b stays the own final |
| 038w7 | 2026-12-13 | [038w7-wiggle](038w7-wiggle.md) | random joint knob step, narrow (seed 14) | 0.387 | −0.009 vs 038b | 038b with all fusion knobs wiggled: physics_weight 1.0 -> 1.258, physics2_weight 1.0 -> 0.908, s... | scored 0.387; 038b stays the own final |
| 038w8 | 2026-12-13 | [038w8-wiggle](038w8-wiggle.md) | antithetic mirror of 038w7 | 0.390 | −0.006 vs 038b | 038b with all fusion knobs wiggled: physics_weight 1.0 -> 0.795, physics2_weight 1.0 -> 1.101, s... | scored 0.390; 038b stays the own final |
