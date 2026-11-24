# Ground truth: what we know, on which yardstick

One page, updated after every probe (user, 2026-11-24: "no solid ground in this project").
Each statement names its yardstick. A number without a yardstick is not evidence.

**Yardsticks:**
- **gate:** within-formula MRR (0-1, higher is better), prior-free, held-out truths vs
  same-formula candidates from the pipeline windows (np_holdout 125, nplib_holdout 299 queries).
- **dev:** the same construction on np_tune (`scripts/build_dev_set.py`), for tuning.
- **pipeline:** MRR@25 of the full ranking per condition. Inflated whenever the documentation
  prior is on (the np validation compounds are famous, ~220 public spectra each).
- **LB:** public leaderboard, 31 % of the test (~124 molecules), standard error ~0.035.

## Established (holds across yardsticks)

| # | Statement | Evidence | Date |
|---|---|---|---|
| 1 | The prior-free gate predicts the LB. | +0.1 gate ≈ +0.046 LB, r ≈ 0.95 over submissions 018-025 | 2026-11-24 |
| 2 | The dev set reproduces the gate's np split. | D 0.558 / 0.541, Dcut 0.581 / 0.565, LP 0.542 / 0.535, D + LP 0.652 / 0.636 (dev / gate np) | 2026-11-24 |
| 3 | Isomer ranking is the main loss; the truth is usually among the candidates. | perfect isomer ranking +0.29, perfect formula +0.04 (validation decomposition); 92-95 % of np truths are in COCONUT, so in the pool | 2026-11-24 |
| 4 | Peak-fragment (D / Dcut) and Learned Physics complement each other. | gate D + LP 0.636 np / 0.685 nplib, about +0.09 over either alone; Dcut + LP 0.649 / 0.678 | 2026-11-24 |
| 5 | ~~Formula-word adds nothing to D + LP.~~ **Refuted by the LB:** adding FW is +0.023 (026c 0.351 vs 026a 0.328), although the gate said -0.02. | gate FW + D + LP 0.618 / 0.660 vs D + LP 0.636 / 0.685; LB 026c vs 026a | 2026-11-24 |
| 6 | A bigger DB does not help. | 007: 90 M PubChem, LB 0.225 vs 0.243 | 2026-11-16 |
| 7 | Validation numbers with the prior say nothing about the LB. | prior alone: np_holdout pipeline 0.83, LB 0.10 (001) | 2026-11-24 |
| 8 | DiffMS generates the truth rarely and slowly. | pilot: truth in samples 1 of 20 unseen, 3 of 20 seen; 3.3 min per molecule on GPU | 2026-11-24 |
| 9 | Formula-word is the best judge of structures outside any DB. | DiffMS pilot after a P >= 0.7 plausibility filter: the unseen hit is rank 1 of 32 by FW (LP 5); top-1 Tanimoto unseen FW 0.285 vs LP 0.247 (4 hits, anecdotal) | 2026-11-24 |
| 11 | The documentation prior is neutral on the hidden test: drop it. | 026a (prior 0) LB 0.328 vs 025 (prior 0.1) 0.330 | 2026-11-24 |
| 13 | The gate underrates architecturally new models (FW). | 026b +0.03 and 026c +0.03 above the gate's predictions | 2026-11-24 |
| 12 | Formula-word alone is about 0.05 behind D + Dphys + LP on the LB, as the gate predicted. | 026b 0.280 vs 026a 0.328 (both prior 0); = 018 (D alone 0.282) | 2026-11-24 |
| 10 | Without the prior, cls2 is about 0.51 on all three splits; wrong library hits cost about 0.05 there, and the hit threshold is no lever. | per-class run, prior 0 | 2026-11-24 |

## Open (only the LB can answer)

| Question | What validation says | Probe |
|---|---|---|
| Is FW's +0.023 real (1 SE = 0.035)? | gate says no gain | a higher FW weight, or FW in further combinations |

## Not established (do not quote as fact)

- Pipeline MRR with the prior on (c1s 0.90, c2 0.71 on np_tune): inflated by the prior.
- Old np_tune numbers (before the dev set): built differently, FW +0.08 too high.
- Model differences below ~0.06 on a single ~120-query set (dev, gate np): within noise.
