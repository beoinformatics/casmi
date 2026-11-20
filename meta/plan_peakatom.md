# Peak-to-fragment cross-attention model (plan, 2026-11-20)

## Why

Within-formula error analysis (EXPERIMENTS 2026-11-20): the merged two-tower model's misses are
not fingerprint twins (none on np) and not near-duplicate isomers (top wrong candidate has
Tanimoto < 0.5 to the answer in 69 % of np misses). The hard core is nitrogen-free (CHO)
molecules: np within-formula MRR 0.25 vs 0.67 with N, at equal candidate-pool size. A two-tower
model compares a spectrum vector with a molecule vector; the molecule vector (from a 2048-bit
fingerprint) knows nothing about masses or where substructures sit, so the model cannot ask
"which piece of this candidate explains this peak?". The fragmentation chemistry is exactly
that question, and it is what distinguishes CHO isomers whose spectra are dominated by small
neutral losses.

## Model

A cross-encoder scored per (molecule's spectra, candidate) pair, on top of the merged model:

1. **Peaks**: the merged encoder (warm start mergedz_judge) gives per-peak states (B, P, d) and
   the CLS state; consensus peaks carry m/z, polarity and their cross-spectrum features.
2. **Atoms**: a dense GIN over the candidate's heavy-atom graph (casmi/models/propensity.py
   features) gives atom states.
3. **Fragments**: the candidate's single-cleavage fragments (casmi/fragment.py, depth ≤ 1: one
   bridge bond, or one ring opened by a same-ring bond pair; ~100 per molecule, capped at 128)
   plus the intact molecule. Fragment state = mean of its atom states + depth embedding +
   Fourier(mass).
4. **Mass relation (the inductive bias)**: for every peak p and fragment f, 7 match channels
   φ_k = exp(−½ (Δ_k / tol)²), Δ_k = mz_p − (m_f ± m_proton + k·m_H), k = −3..3 (m_f with the
   atoms' hydrogens in the intact molecule: k = −1 the cut piece itself, heterolytic cleavage;
   k = 0 one H gained, small-neutral losses; |k| ≥ 2 further rearrangements), sign by the
   peak's polarity, tol = max(10 ppm, 3 mDa). A neutral loss is covered by the complementary
   fragment of the same cleavage.
5. **Cross-attention**: peaks attend to fragments (+ a learned "unexplained" token) with a
   per-head attention bias w_h · φ; the attended φ also enters the value path. 2 layers.
6. **Score**: s = scale · cos(two-tower) + s_cross, s_cross from the intensity-weighted pooled
   peak states and CLS; last layer zero-initialised, so the model starts as mergedz.

## Training

- Warm start from mergedz_judge; mergedz loss (InfoNCE + BCE + f·z, 64 window negatives) kept.
- Cross loss: listwise softmax CE over the positive + 15 negatives, chosen on the GPU as the
  highest two-tower scores among 23 window negatives sampled per example: the cross model
  learns to fix the two-tower model's own errors (the ones it will rerank at inference).
- Graphs and fragments built in the data workers (2 ms / molecule, LRU-cached).
- Control: the hybrid run's control (merged_control, 0.456 / 0.572) is the matched baseline.

## Inference

Two-tower scores the window; the cross model rescores the top-N (64) by two-tower score.
Judged on the within-formula gate (np_holdout + nplib_holdout), with the CHO / N split reported.

## Deferred

**Isotope channels (user observation, 2026-11-20: peaks come in clusters with decaying
satellites at ±1, 2, 3 Da):** above a peak the satellites are mostly isotopes (13C +1.00336,
2×13C / 18O +2.0067; M+1/M ≈ 1.1 % × carbons of the fragment), below it hydrogen losses
(chemistry). Today a 13C peak can only be "explained" as [f + H + H]+ (k = +1, within 4.5 mDa).
Add two mass-match channels at +1.00336 / +2.0067 and the expected isotope ratio from the
fragment's carbon (and O) count as a feature: separates isotope from chemistry and confirms the
assignment (the right fragment predicts the right satellite height). No learning needed for the
ratio. Also a likely factor in the fixed-cap Sinkhorn loss (run C): isotope satellites exhaust a
fragment's capacity. **One fragment, one budget:** H-shifted and isotope peaks are variants of
the same fragment (same heavy atoms) and share its capacity (isotope share fixed by arithmetic);
a lost / gained heavy atom is a different fragment.


Depth-2 fragments (66 ms / molecule, ~1,100 fragments: too slow and too many tokens for v1);
adduct-cation fragment ions (Na+, NH4+); fine-tuning the GNN from the cleavage forward model.
