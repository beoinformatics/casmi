# Plan: molecule-level set model ("setfp") — 2026-11-19

## Why

Within-formula MRR, model score alone, pool train ∪ COCONUT, c2 (EXPERIMENTS 2026-11-19):

| | gpu6 (family-excluded) | gpu3 (relatives in training) | reference FPNet (their notes) |
|---|---|---|---|
| nplib (library spectra, ~1 per molecule) | 0.549 | 0.678 | 0.739 |
| np (timsTOF, multi-spectrum, like the test) | 0.396 | 0.463 | 0.639 |

On single library spectra we are close to the reference; the gap is on multi-spectrum timsTOF
molecules — the test's format (≈ 4 spectra/molecule; 81 % multi-energy, 27 % multi-adduct). Our
model scores each spectrum alone and averages; the reference merges within a polarity and
averages logits. Neither reads a molecule's spectra jointly. Train supports it: 94 % of the 266k
structures have ≥ 2 spectra (median 4), 86 % several energies, 34 % both polarities.

## Model

- **Per-spectrum encoder** (reuse `SpectrumEncoder`): peaks ≤ 128 (now 64), Fourier m/z,
  sqrt intensity; spectrum conditioning (adduct, polarity, CE, instrument, precursor m/z) as a
  per-spectrum embedding added to every peak token of that spectrum. d 384, 4 layers.
- **Set layers**: 2 transformer layers over the concatenated peak tokens of all the molecule's
  spectra (≤ 6 × 128 tokens), so a peak in the negative-mode spectrum can attend to the
  positive-mode spectrum and a low-energy peak to its high-energy fragments.
- **Pool** (attention pooling over all tokens) → molecule embedding.
- **Two heads**, trained jointly:
  1. contrastive embedding vs `MolEncoder(fingerprint)` with 64 mass-window negatives (our
     proven InfoNCE score);
  2. fingerprint-bit logits (2048 bits, BCE), score f·z as an alternative (the reference's form).
  The gate picks the better head (or their sum).
- ≈ 15–20M parameters (gpu6: 6.8M).

## Training

- Sampler: pick a structure (current weighting), draw k ∈ {1..6} of its spectra uniformly over
  its libraries / polarities / energies (k = 1 in 25 % of batches so singles stay good).
- Augmentation: peak dropout 0.1, intensity jitter (log-normal σ 0.3), m/z jitter 4 ppm.
- Two runs per variant: **judge** (family-excluded, `struct_meta_pool`, vs gpu6) and **ship**
  (relatives included, vs gpu3). Only the judge run decides; the ship run is what gets submitted.
- RunPod `casmi-train` RTX PRO 4500 ($0.72/h): 40k steps × 256 molecules, est. 1–2 h/run.
  Budget ≈ $5 for judge + ablation + ship runs.

## Gate (in order, stop at the first failure)

1. **Within-formula MRR** (script from EXPERIMENTS 2026-11-19), judge run vs gpu6:
   np ≥ 0.48 (+0.08) without losing nplib (≥ 0.53).
2. **Set ablation**: the same weights fed one spectrum at a time and averaged. If that scores
   like the full set, the gain is capacity, not the set — still fine, but we know why.
3. Pipeline `evaluate.py --predictor learned` c2 np_holdout / nplib vs gpu6.
4. LB: 010 config with the ship model swapped in (one submission).

## Code

- `casmi/models/setfp.py` (model), sampler mode in `casmi/models/data.py` (`set_k`),
  `scripts/train_setfp.py` (or a `--set` flag on train_contrastive.py), inference path in
  `casmi/candidates/learned.py`: one molecule embedding from all spectra, then one dot product
  per window candidate (cheaper than now). CPU smoke test with a tiny config before the pod.

## Risks

- np has 125 molecules: ±0.04 noise on the gate; use np_tune as a second check.
- Library spectra of one structure come from different instruments/labs; a set of them is more
  heterogeneous than a test molecule's set (one instrument). Mitigation: prefer same-library
  subsets in 50 % of draws.
- Stage 2 (analog-conditioned model) only after this passes.
