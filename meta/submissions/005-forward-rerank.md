# 005 · gpu3 + forward-model (cleavage GNN v3) rerank of the top 30

- **Date:** 2026-11-15
- **Status:** pending
- **Git commit:** COMMIT (branch `phase-3-baseline`)
- **Kaggle datasets:**
  - `bindewald/casmi26-artifacts` v4 (DB, library, cid_meta; 5 MB models folder superseded)
  - `bindewald/casmi26-models` v2 (gpu1, gpu3, cleavage_v2, cleavage_v3; merged into
    `/kaggle/working/artifacts/models` by symlinks)
  - `bindewald/casmi26-code` v4
- **Kaggle notebook:** `bindewald/casmi26-inference` v7
- **Config:** `{"ranker": "learned", "model": "models/gpu3", "prior_weight": 0.1,
  "fwd_model": "models/cleavage_v3", "fwd_weight": W_FWD, "frag_weight": W_FRAG,
  "rerank_top_k": 30, "rerank_max_heavy": 30, "rerank_adducts": ["[M+H]+", "[M-H]-"]}` (weights
  filled in after the np_tune calibration), DB `artifacts/db/candidates.parquet` (2.84M),
  preprocessing `7cd4feccc2`, split `ba17375dc8`

## What changed vs 003 / 004

- **Forward-model rerank.** After the contrastive score + prior orders the ±10 ppm window, the top
  30 candidates get `fwd_weight × fwd_cos + frag_weight × frag_share_w` added:
  - `fwd_cos`: cosine between the spectrum predicted by the bond-cleavage GNN
    (`casmi/models/cleavage.py`: bridge cuts + ring openings, charge side, event softmax,
    collision-energy conditioned; `artifacts/models/cleavage_v3`, trained 8 epochs on 300k
    [M±H] spectra of training structures with ≤ 30 heavy atoms, A40, ~25 min; holdout cosine
    0.767) and the observed spectra, over distinct fragment masses, ±2 H rearrangement, ≤ 4
    spectra.
  - `frag_share_w`: the static fragmenter's depth-weighted explained-intensity share
    (`casmi/fragment.py`).
- **Gated to the model's regime.** The GNN has seen molecules ≤ 30 heavy atoms (≈ ≤ 430 Da) and
  [M±H] spectra only, so the rerank applies only to candidates ≤ 30 heavy atoms and to [M+H]+ /
  [M−H]− spectra; everything else keeps the 003/004 ordering. On the stand-in test, 397/400
  molecules are < 430 Da and 98 % have an [M±H] spectrum, so most of the hidden test is in
  regime. This submission is the user's request (2026-11-15) for a leaderboard reading of the
  forward-model line as it stands, not a tuned release; expected: small movement either way.
- Model gpu3 and prior weight 0.1 as in 003's configuration (003 used gpu1; gpu3 is +0.006 on
  nplib c2), so the comparison with 003 isolates the rerank.

## Validation (MRR@25)

| split / condition | baseline (gpu3, pw 0.1) | + rerank (light) | + rerank (heavy) |
|---|---:|---:|---:|
| np_tune c2 | 0.724 | | |

Small-molecule isomer ranking, v2 (≤ 15 heavy atoms, same formula, ≤ 30 decoys): forward cosine
MRR 0.433 / 0.321 (np_tune / nplib), static share 0.390 / 0.311, combined 0.493 / 0.350, random
0.063 / 0.054. v3 on the ≤ 30 pack (e180 / np_tune / nplib, ≤ 300 queries per split): forward cosine
0.863 / 0.520 / 0.438, static 0.802 / 0.440 / 0.407, combined 0.912 / 0.559 / 0.498, random
0.051 / 0.053 / 0.068 (EXPERIMENTS.md, 2026-11-15).

## Kaggle result

- **Public LB:** –
- **Rank:** –
- **Notebook runtime:** –
- **Submission message:** "005 gpu3 + forward-model rerank (cleavage GNN v3, <=30 heavy), prior 0.1"

## Notes

-
