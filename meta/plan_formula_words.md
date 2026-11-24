# Formula-word model: heavy-atom compositions as words (plan, 2026-11-24)

Consolidates `meta/plan_formula_density.md` (20 Nov, with the three 24 Nov addenda) into the
approach we are building. Evidence and tables are in `EXPERIMENTS.md` (24 Nov: top-3 coverage,
ceiling, ambiguity) and in the addenda.

## Why

- **Fragments are lego chemistry (user).** Bond cuts plus ±3 H cannot represent
  rearrangements, migrating groups or non-contiguous ions. Sub-formulas of the precursor explain
  0.909 of the top-3 peak intensity; depth-2 fragments explain 0.774 and depth 1 0.504 (chance
  0.009).
- **Three peaks are enough.** With measured spectra the top 3 rank isomers at 0.927
  within-formula. An m/z at 10 ppm amounts to a formula: 63 % of explained top-3 peaks have
  exactly one ion composition given S (82 % below 150 Da, 17 % above 500).
- **Language view (user):** (S, F1, F2, F3) summarises the spectrum. A molecule is scored by how
  well it "captions" itself with those formulas.

## Model

**Vocabulary per candidate** (closed, built from its formula S; no global dictionary):
- word = heavy-atom composition (C, N, O, P, S, F, Cl, Br, I; no H) ⊆ S, × carrier (proton or
  electron; or the adduct cation retained for Na+/K+/NH4+). Ions in 50 .. precursor − 0.5.
  Median 248 words (81 below 300 Da, ~1,300 above 700 Da). For the largest molecules, cap by a
  cheap prior.
- per word, the ion's H count within the DBE window [−0.5, DBE(S) + 1] (median 20 values).

**Network:**
- GNN over the candidate's heavy atoms (as Learned Physics; warm start from w256's GNN).
- Word tokens: per-element count embeddings of the composition and of the loss S − F, Fourier
  features of the mass, carrier, DBE range, collision energy, adduct, polarity.
- Cross-attention word → atom states (2 layers): "which part of the molecule becomes this ion".
  This is the only bridge from structure to peak, and the only place where isomers differ
  (they share the vocabulary). A rearranged ion is attention over non-contiguous atoms.
- Heads: an intensity logit per word, softmaxed over words + an "unexplained" slot (a fixed
  budget, as in Learned Physics); and per word a softmax over its allowed H counts (as the comb
  head).

**Predicted spectrum:** the share of each ion formula = P(word) × P(H | word).

## Training (true structures only, no decoys)

- Targets: each training peak annotated with *all* sub-formulas of S within 10 ppm
  (`casmi/annotate.py` extended to return alternatives). Intensity is split equally among a
  peak's alternatives; unexplained peaks go to the "unexplained" slot.
- Loss: cross-entropy of the observed vs predicted word shares (shared budget) + the H
  cross-entropy per observed word. Optional: the top-3 caption likelihood (Plackett–Luce over
  word shares). The top-peak tolerance term of `train_toppeak.py` is not used until its gate
  result is understood.
- Selection: the leak-safe spectrum selection of `scripts/build_subform_data.py` (structures
  within 0.70 Tanimoto of a validation answer excluded, ≤ 3 spectra per structure).
- **Checkpoint choice on validation-like data (lesson of 24 Nov):** besides held-out training
  molecules, log the true structures' log-likelihood on **np_tune** each epoch. top3 improved on
  held-out training molecules and got worse on validation molecules.

## Scoring and evaluation

- Annotate the query's peaks against the candidate's S (shared by all isomers). Score =
  log-likelihood of the observed peaks under the predicted ion-formula shares, summed over
  ambiguous alternatives. Also report the top-3-only score.
- Within-formula gate (364 queries; `scripts/compare_gate_models.py`-style tables), alone and
  combined with D / Dcut and Learned Physics; np and nplib; by decoy type.
- Across formulas (15 % of pipeline errors) later, with its own calibration check: earlier
  formula models failed there.

## Stages

1. `casmi/formula_words.py`: vocabulary and all-alternative annotation, with unit tests
   (lattice arithmetic, ambiguity counts reproduce the 24 Nov table, an [M+H]+ and an [M+Na]+
   example).
2. `scripts/build_formula_words.py`: training targets, chunked and resumable (local, few
   workers: RAM budget).
3. `casmi/models/formulaword.py` + `scripts/train_formulaword.py`: CPU smoke test, then a pod.
4. `scripts/formulaword_gate.py`: within-formula gate.

## Risks

- Positional isomers give near-identical words and intensities; the information exists (the
  ceiling), but learnability is open.
- The model must learn from data which atoms belong together, which enumeration supplies for
  free.
- Annotation ambiguity above 500 Da blurs the targets.
