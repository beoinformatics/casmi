# Submissions

Each Kaggle submission gets one page, `NNN-short-name.md`, created from `_template.md`.
**Every submission also gets a parity run of its exact pipeline cfg** on the validation molecules
(`artifacts/parity`, c2 masking via `holdout_ik14`; see `build/rerun_versions.sh`), with the
per-molecule output kept as `artifacts/val_by_version/NNN.csv`. These are the inputs of the
LB calibration (`meta/plan_lb_calibration.md`); without them each version has to be rerun. Add the
page *before* submitting, and fill in the leaderboard result once it's scored. Use the
validation numbers for decisions; the public LB is a small, noisy subset of the test set.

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
