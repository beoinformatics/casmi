# 005 · gpu3 + forward-model (cleavage GNN) rerank of the top 30

- **Date:** 2026-11-15
- **Status:** pending
- **Git commit:** `b1233df` (branch `phase-3-baseline`)
- **Kaggle datasets:**
  - `bindewald/casmi26-artifacts` v4 (v3 + `models/cleavage_v2`, 5 MB)
  - `bindewald/casmi26-code` v4
- **Kaggle notebook:** `bindewald/casmi26-inference` v6
- **Config:** `{"ranker": "learned", "model": "models/gpu3", "prior_weight": 0.1,
  "fwd_model": "models/cleavage_v2", "fwd_weight": W_FWD, "frag_weight": W_FRAG}` (weights filled
  in after the np_tune calibration), DB `artifacts/db/candidates.parquet` (2.84M), preprocessing
  `7cd4feccc2`, split `ba17375dc8`

## What changed vs 003 / 004

- **Forward-model rerank.** After the contrastive score + prior orders the ±10 ppm window, the top
  30 candidates get `fwd_weight × fwd_cos + frag_weight × frag_share_w` added:
  - `fwd_cos`: cosine between the spectrum predicted by the bond-cleavage GNN
    (`casmi/models/cleavage.py`, v2: bridge cuts + ring openings, charge side, event softmax;
    `artifacts/models/cleavage_v2`, trained 30 epochs on the small dev set: training structures
    with ≤ 15 heavy atoms, [M±H] spectra, 20k spectra, A40, 5 min) and the observed spectra,
    over distinct fragment masses, ±2 H rearrangement, ≤ 4 spectra.
  - `frag_share_w`: the static fragmenter's depth-weighted explained-intensity share
    (`casmi/fragment.py`).
- **Deliberately out of regime.** The GNN has only seen molecules ≤ 15 heavy atoms and no
  collision-energy conditioning; the test molecules are 157–1,159 Da. This submission is the user's
  request (2026-11-15) for a leaderboard reading of the forward-model line as it stands, not a
  tuned release. Expected: small movement either way; the information is in the direction.
- Model gpu3 and prior weight 0.1 as in 003's configuration (003 used gpu1; gpu3 is +0.006 on
  nplib c2), so the comparison with 003 isolates the rerank.

## Validation (MRR@25)

| split / condition | baseline (gpu3, pw 0.1) | + rerank (light) | + rerank (heavy) |
|---|---:|---:|---:|
| np_tune c2 | 0.724 | | |

Small-molecule isomer ranking (≤ 15 heavy atoms, same formula, ≤ 30 decoys): forward cosine MRR
0.433 / 0.321 (np_tune / nplib), static share 0.390 / 0.311, combined 0.493 / 0.350, random
0.063 / 0.054 (EXPERIMENTS.md, 2026-11-15).

## Kaggle result

- **Public LB:** –
- **Rank:** –
- **Notebook runtime:** –
- **Submission message:** "005 gpu3 + forward-model rerank (cleavage GNN v2, small-set), prior 0.1"

## Notes

-
