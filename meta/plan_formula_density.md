# Fragment-formula density model (plan, 2026-11-20)

## Addendum 2026-11-24: the language view (user)

Given the spectrum and precursor, the molecular formula S and the ion formulas F1, F2, F3 of
the three largest peaks are usually unambiguous, so the task becomes: which molecules are most
compatible with (S, F1, F2, F3)? The spectrum largely disappears, and it becomes closer to a
language problem.

**Premise checked** (392 gate queries, 4,536 top-3 peaks, true S; distinct ion compositions
within 10 ppm, counting [f+H]+ and the isobaric radical (f+H)•+ once):

| peak m/z | 1 composition | 2 | 3 | 4+ |
|---|---|---|---|---|
| < 150 | 0.82 | 0.14 | 0.03 | 0.01 |
| 150–300 | 0.67 | 0.21 | 0.09 | 0.04 |
| 300–500 | 0.51 | 0.23 | 0.12 | 0.14 |
| > 500 | 0.17 | 0.29 | 0.26 | 0.28 |

89 % of top-3 peaks have a sub-formula of S. Of those, 63 % (61 % of their intensity) have
exactly one. Mostly true below 300 Da; above 500 Da several compositions fit.

**Consequence for the model:** the forward direction is a "captioning" model. Molecule (+ energy
and adduct) → a ranked list of ion formulas, or equivalently neutral losses S − Fi (H2O, CO,
CO2, hexose …, a chemical vocabulary). Candidates are scored by the likelihood of the observed
caption, P(F1 > F2 > F3 | molecule), which is a Plackett–Luce likelihood over the lattice
softmax of the revision below. That replaces the factor-of-3 tolerance with a principled loss
on the top-3 order. Ambiguous peaks are summed over their 2–4 compositions (marginal
likelihood). It is trained on truths only, so there are no decoys and no shortcut.
Ceiling with measured spectra: top-3 positions only 0.793, with sizes 0.927
(`scripts/topk_ceiling.py`); the ranked caption lies between the two. The inverse direction
(formulas → molecule, MSNovelist-like generation) belongs to class 3, not to ranking.

## Addendum 2026-11-24: representation and vocabulary size (user: fixed notation)

**Formulas as count vectors, not words.** A fixed slot order (Hill: C, H, N, O, P, S, F, Cl, Br,
I; `casmi/annotate.ELEMENTS`) with counts. It keeps the lattice arithmetic: the loss S − F is a
vector difference, so "−H2O" is one vector for every molecule. Words ("C7H12O2" as a token) would
make every formula its own vocabulary item, with no generalisation to unseen formulas. The
vocabulary is per molecule (the sub-formulas of S), a closed set to point into, so no global
dictionary is needed.

Token features: per-element count embeddings; loss counts S − F; DBE = C − (H + X)/2 + (N + P)/2 + 1
(also separates even-electron ions from radicals); Fourier features of the exact mass; ion
type ([f+H]+ / radical / cation retained); energy and adduct conditioning.

**Vocabulary size** (398 gate truths, median 31 heavy atoms, 430 Da; ion formulas in
50 .. precursor − 0.5 with DBE ≥ −0.5):

| precursor mass | full ion formulas (median) | heavy-atom compositions (median) |
|---|---|---|
| < 300 Da | 1,173 | 81 |
| 300–500 | 4,577 | 211 |
| 500–700 | 16,797 | 503 |
| > 700 | 64,677 | 1,309 |
| all: median / p90 / max | 6,134 / 66,022 / 613,878 | 248 / 1,430 / 11,869 |

The H dimension makes up most of the size. **So factorise as Learned Physics does (fragment ×
comb):** a softmax over heavy-atom compositions (median 248, comparable to Dcut-d2's 512 slots;
each composition token attends to the atom states), then per composition a small softmax over
its H count. The DBE window [−0.5, DBE(S) + 1] gives a median of 20 values; the observed shifts
are concentrated in far fewer. For the largest molecules (p90 1,430, max 11,869 compositions),
cap the compositions by a cheap prior, as frag_select does for fragments.

## Revision 2026-11-24: drop the connectivity restriction; formula tokens attend to atoms

**Why (user, 2026-11-24):** fragments are "lego chemistry". Cutting bonds and keeping connected
atom sets cannot represent rearrangements, migrating groups or ions whose atoms are not a
connected piece of the molecule. The 20 Nov plan restricted the support to the formulas of
connected subgraphs, so it was lego chemistry too. User analogy: predicting ligands without
an explicit protein structure (sequence models vs docking).

**Evidence** (`scripts/top3_coverage.py`, 392 gate queries, 1,511 spectra, true structures).
Share of the top-3 peak intensity with any explanation (higher = more covered):

| representation | all | np | nplib |
|---|---|---|---|
| any sub-formula of the precursor (10 ppm) | 0.909 | 0.970 | 0.875 |
| chance control (peaks +0.4 Da) | 0.009 | 0.001 | 0.013 |
| depth-2 fragments, ±3 H, isotopes | 0.774 | 0.852 | 0.730 |
| depth-1 fragments | 0.504 | 0.556 | 0.475 |
| Learned Physics w256 predicts ≥ 0.1 % there | 0.640 | 0.760 | 0.570 |

The formula lattice reaches 13 points more of the top-peak intensity than any depth-2 fragment
table (15 on nplib). That is the lego ceiling. Learned Physics loses another 13 points against
its own table, which is the target of the top-peak runs. Formula coverage is the same for all
isomers of a formula, so it is headroom, not a discriminator by itself.

**Revised model:**
- Output: a softmax over the precursor's sub-formulas in the m/z range (as [f + H]+ / [f − H]−
  and the adduct's other ion types), with no connectivity condition, plus an "unexplained"
  slot. A few thousand points for a C20H28O6 natural product.
- Isomers share the lattice and differ only in intensities. Each formula token (Fourier features
  of composition and mass, the neutral loss, ion type, energy and adduct conditioning)
  cross-attends to the GNN atom states: "which part of this molecule becomes this ion?". A
  rearranged ion is attention over non-contiguous atoms. No enumeration, no cut sites.
- Training: the objective of 24 Nov (`scripts/train_toppeak.py`). Spectrum cross-entropy over
  the lattice plus the top-peak term (no penalty within a factor of 3 on each spectrum's
  3 largest peaks), no decoys. Observed targets from `casmi/annotate.py`, with intensity split
  among the 2–4 formulas that fit a peak above ~300 Da.
- Risk (as before): isomers differing only in substituent position give nearly the same
  formula intensities. The ceiling with measured spectra (0.93 within-formula from the top 3,
  `scripts/topk_ceiling.py`) says the information exists at formula resolution, because m/z at
  10 ppm amounts to a formula. Learnability is the open question.
- Order: build after the gate results of the four top-peak / attention runs (24 Nov), so the
  objective is validated before a new model is built on it.


## Idea (user analogy, 2026-11-20)

Explicit fragment enumeration is like chasing every orbital: single cleavages give ~100
fragments, two cleavages already > 1,000 for CHO natural products, and many share a formula
(the CHO ambiguity). Kohn replaced the many-electron wavefunction by one density. Here: describe
a candidate by a **density over fragment formulas** (how much intensity it puts on each
elemental composition) and learn the map molecule -> density (the "functional"). Kohn-Sham
analogue: keep the explicit peak-fragment model for the few dominant cleavages, the density for
everything else.

## Representation

- **Formula lattice of a candidate** with formula C_c H_h N_n O_o (S, P, halogens): sub-formulas
  (a ≤ c, b ≤ h, ...); for C20H28O6 at most 21 × 29 × 7 ≈ 4,000 points, polynomial, while the
  number of fragments is exponential.
- **Realisable support (user, 2026-11-20):** only formulas of *connected* substructures without
  holes can be fragments, so the support is the set of heavy-atom compositions of connected
  subgraphs (hydrogens within ± a few of the atoms' own count, for rearrangements). This set is
  candidate-specific: isomers with the same formula can realise different sub-formulas, which is
  itself discriminative. Computation: search over connected subgraphs with deduplication by
  heavy-atom formula (the number of distinct formulas is small even when subgraphs are many);
  capped per molecule, precomputed in the molecule store (casmi/models/molstore.py).
- **Observed density of a spectrum:** each peak annotated with the sub-formula(s) of the
  precursor formula that fit its m/z within 10 ppm (casmi/formula.py), as [f + H]+ / [f − H]−
  plus H shifts; intensity split over ambiguous annotations (above ~300 Da several formulas fit).
  Isotope peaks (+1.00336) recognised and folded onto their monoisotopic formula; the predicted
  density carries each sub-formula's exact isotope envelope (M+1/M ≈ 1.1 % × carbons), so
  observed satellites are evidence, not noise. Satellites *below* a peak (−1, −2, −3 Da) are
  hydrogen losses (chemistry), a separate learned effect.

## Model

- GNN over the candidate's heavy-atom graph (as peakatom) -> atom states.
- Each realisable sub-formula f gets a state = Fourier features of its composition and mass +
  the mean of the atom states over the connected subgraphs that realise it (the "density" over
  atoms) + collision energy / adduct / polarity conditioning; MLP -> logit; softmax over the
  candidate's support = predicted density p(f | molecule, conditions).
- Score of a candidate for a query = similarity of observed and predicted densities (e.g.
  −KL(obs ‖ pred) restricted to the support, or cosine), averaged over the query's spectra.

## Training

Supervised forward modelling, one target density per training spectrum (all peaks at once, far
more signal per spectrum than the contrastive losses): KL(observed ‖ predicted) for the true
structure, plus optionally a listwise term over window decoys (the gate's task). Family-excluded
holdout as for the other models; warm start of the GNN from peakatom_D possible.

## Evaluation

Within-formula gate (np_holdout + nplib_holdout), CHO-only split, alone and combined with the
two-tower and peak-fragment scores; if the LB calibration (meta/plan_lb_calibration.md) yields
weights, also on the weighted gate.

## Relation to existing work

Forward models: CFM-ID, ICEBERG (explicit fragment DAGs; the reference notebook's forward
models are worth ~0.1 LB: 0.485 with, 0.388 without), MassFormer (binned spectra, no formulas).
MIST annotates peaks with formulas but predicts fingerprints (inverse direction). Ours: a
learned density on the candidate's realisable formula lattice. Earlier in-house pieces:
casmi/models/subform.py (substructure bits), ffm / cleavage forward models (ranker features,
small gains).

## Risks

- Formula-level densities discard which atoms form a fragment: isomers that differ only in
  substituent position produce the same fragment formulas and must be told apart by intensities.
- Annotation ambiguity above ~300 Da blurs the observed density.
- Realisable-support search can blow up for large polycyclic molecules: cap by size / count.

## Milestones

1. Support computation (connected subgraphs, formula dedup) + observed-density annotation;
   check: share of observed intensity inside the true structure's support vs decoys' (a
   training-free discriminator on its own).
   1b. **Training-free count model (user, 2026-11-20):** enumerate plausible fragments
   (connected, no holes, ≤ 2 cleavages), bucket their ion masses (± H shifts), bucket counts =
   predicted peak heights; score = cosine(observed spectrum, count histogram). **No
   overcounting (user, 2026-11-20):** a fragment is defined by its heavy atoms; a lost or gained
   heavy atom is a different fragment (its own enumeration entry), while H shifts and isotopes
   are variants of the same fragment's ion. One unit per fragment, split over its variants
   (isotopes at their exact ratios, H shifts by a prior favouring k = −1 / 0), never a full
   count per variant. The "uniform
   functional" baseline: how much of the spectrum pure combinatorics explains. Compare on the
   gate with classic presence/absence assignment (np 0.401) and peak-fragment D (0.565
   combined). If close, the learned functional only needs to correct the counts.
   1c. **Bond-propensity table (user, 2026-11-20):** the fragmenter opens every ring with
   every same-ring bond pair (benzene: 15 openings) at full weight. Instead weight each fragment
   by the product over its boundary bonds of p_b, a cleavage rate looked up by the bond's
   local chemistry (L0 bond order + elements, L1 + aromatic / degree / H count per side, L2 +
   the side atoms' other bonds), backed off to the coarser level when rare. Rates counted on
   family-honest training spectra (casmi/bondtable.py, scripts/build_bond_table.py), bridge
   bonds and ring bonds separately (a ring bond's p = sqrt of its ring-opening rate, so a ring
   opening weighs the geometric mean). A table, not a network: no fitted weights beyond counts.
   1d. **Collision energy by Boltzmann weighting (user, 2026-11-20):** counts kept per CE bin.
   Per bond key fit a barrier E_a with rate k = A exp(−E_a / k T_eff), T_eff from the CE
   (centre-of-mass energy E_lab · m_gas / (m_gas + M), spread over the precursor's vibrational
   degrees of freedom), A and the T mapping global; then recompute p_b for any query CE.
   Consecutive kinetics are required: our labels show single-cleavage ions at 35–42 % of events
   for 20–40 eV but 13 % at 70 eV and 6 % ≥ 100 eV, because primary fragments break further. In
   the count model that is a survival factor: fragment weight = P(boundary bonds cut) ×
   Π over its internal bonds (1 − P(cut)). Libraries with unknown or normalised CE stay in a
   separate bin; test (timsTOF) CEs are in eV.
   1e. **Learned bond stability (user, 2026-11-20, future):** replace the table lookup by a GNN
   that predicts p_b per bond from the whole molecular neighbourhood (the table is its
   radius-1 special case). Same labels (observed single cleavages per CE bin), so it slots into
   the count model unchanged and can be judged against the table on the same gate. Existing
   starting points: cleavage GNN v4 (casmi/models/cleavage.py, per-bond breakage + charge side,
   bridges only) and cleave_v1 (fingerprint MLP, AUC 0.895 on scaffold-family holdout).
2. Density model + training (one pod run, ~2 h).
3. Gate alone and combined; LB probe only if it clears both splits.
4. **Difficulty-gated combination (user, 2026-11-20):** predict per query, from answer-free
   features, P(learned model's rank 1 is right): within-formula candidate count, CHO flag,
   two-tower margin (top-1 minus top-2 score), agreement between learned and physics top-1,
   heavy atoms, spectrum quality (peak count, explained share). Hard cases lean on the physics
   score, easy ones on the learned score: s = (1 − g) z_learned + g z_physics, g from that
   probability. Only worth it if physics wins on an identifiable subset, so first check per
   bucket (margin / CHO / size) on the gate. Few hundred queries: logistic with 3–4 features,
   fitted on one split and judged on the other (np vs nplib), never on the same queries.
