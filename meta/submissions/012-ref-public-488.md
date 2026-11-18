# 012 · REF: unchanged public 0.488 notebook (diagnostic reproduction)

- **Date:** 2026-11-18
- **Status:** scored
- **Not our code, not a final candidate.** Private copy of `zz3t3rn41/casmi26-peaks-to-structures-v2`
  (public, 0.488 claimed; 131 votes), pulled 2026-11-18 into
  `data/external/notebooks/zz3t3rn41_casmi26-peaks-to-structures-v2_1118/`.
- **Kaggle notebook:** `bindewald/casmi26-ref-488`, version 1 (only id / title / private flag
  changed); T4, no internet; 11 public datasets + `metric/rdkit-2026-3-3-wheel`.

## Why

Decision 2026-11-18: reproduce the public stack, confirm its score, then swap our components in
one at a time on the LB to locate the 0.25 gap. Our validation cannot score it (its models were
trained on all of train incl. our validation structures and enveda-np-examples).

## Kaggle result

- **Public LB:** 0.485 (public notebook: 0.488; reproduced within noise)
- **Notebook runtime:** – (commit run is a 4-min "fast" placeholder; the scoring rerun runs the
  full pipeline, time guard 7.5 h)
- **Submission message:** "REF: unchanged private copy of zz3t3rn41/casmi26-peaks-to-structures-v2
  (diagnostic reproduction, not a final candidate)"

## Notes

- Licences: much of this stack is CC BY-NC-SA 4.0 / unknown (meta/public_notebooks_review.md).
  **Phase 7: select our own two finals manually** so Kaggle's auto-selection never picks this.
