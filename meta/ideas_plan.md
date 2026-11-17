# Three ideas of our own, then ICEBERG/GLACIER (plan, 2026-11-17)

Status: **approved 2026-11-17** ("lets implement and test those 3 ideas, then after that start
joining the club of Iceberg users"). Context: decisions.md 2026-11-17 — no inference bug (parity
exact), a fifth of the validation score was family recall, the honest judge is **documented
nplib c2 with the family holdout in training** (model `gpu4_fam`, 0.40 to beat; novel bin
< 0.55 Tanimoto to training structures: 0.26, n = 21). The public 0.48 lineage = ICEBERG/GLACIER
forward-model engines + analog propagation + PubChem prior + engine fusion; none of the three
ideas below is in it as far as the public notebooks show.

Order of work after the two pending evaluations (idea 2 sweep, honest fusion rebuild):
track 4 steps 1 and 4 (proton retention, whole-window physics features), idea 3's judge on the
honest fusion, xTB experiment, then ICEBERG/GLACIER; idea 1 demoted.

All evaluation on Kaggle CPU (`scripts/kaggle_jobs.py`), model `gpu4_fam`, 300 nplib / 125
np_holdout queries, conditions c2 / c2e (+ c1 where slots matter). Nothing ships unless the
documented-nplib judge and its novel bins improve and np_holdout does not fall.

## Idea 2 first — diversity-aware slot allocation (1 day)

**Status 2026-11-17: parked (one variant tested).** Similarity-penalty MMR, λ sweep {0.25, 0.5,
1, 2} with gpu4_fam: monotone loss (documented nplib c2 0.402 → 0.401 / 0.398 / 0.394 / 0.380;
novel bin 0.26 → 0.24): when the answer is not first it is usually a near relative of the top
guess, so similarity to the leader is evidence, not redundancy. Untested variants of the idea:
interleaving *sources* (library hit / model / analog vote / generated) by calibrated confidence
(AGENTS.md Phase 5 slot allocation), hedging only when the top-score gap is small. The rank data
(24 % rank 1, 63 % top 5) say the order of the first five slots is where the value is. Code kept
(`casmi/candidates/slots.py`, cfg `diversity`), default 0.

MRR@25 pays for the first correct guess; our 25 slots are filled greedily by score, i.e. with
isomers of the top hypothesis. When the model is uncertain, hedging across distinct scaffolds
raises the expected reciprocal rank. Maximal marginal relevance: pick slot by slot
`argmax score_z − λ · max Tanimoto(candidate, already selected)` (score standardised within the
window; λ in SD units), fingerprints from the DB (generated rows: on the fly). Applies to both
rankers' final selection (`casmi/candidates/slots.py`, cfg `diversity`). Sweep λ ∈ {0.1, 0.2,
0.4, 0.8} on np_tune, judge on documented nplib c2 / c2e and np_holdout.
Gate: ≥ +0.02 on the judge, no loss on np_holdout c2. Expected: small but real (the honest
model's rank-1 share is low, so hedging has room).

## Idea 1 — the test set as one sample: joint reasoning across molecules (2–3 days)

**Status 2026-11-17: parked, conditional.** Ceiling measured on nplib (`scripts/network_ceiling.py`):
only 12 % of documented queries have a spectral neighbour (cos ≥ 0.5) whose answer is a relative,
73 % of such edges are false — but nplib was never one sample, so the premise (biosynthetic
families in the hidden test) is untested, not refuted. Reopens if the competition's description of
the test's origin (extracts vs purchased standards) supports family richness; edge and mass-shift
code exists.

Natural-product samples contain biosynthetic families; a class-1 identification should anchor
its class-2 relatives. Build a network over the molecules of a run: edges where two molecules'
spectra are similar (modified cosine, our `AnalogIndex` code) *and* their neutral-mass difference
matches a biotransformation (`generate.TRANSFORMS`) or is zero (isomers). Propagate: a candidate
gains when it is structurally consistent (Tanimoto, or exactly one transformation apart) with the
top candidates / library hits of its neighbours; a few iterations of label propagation; the
result is a fusion feature (`net_support`) or a re-ranking bonus.
Validation bed: nplib_holdout — 34 % of its 1,000 answers have another nplib answer at Tanimoto
≥ 0.70 (np examples: 19 %), so evaluate on all 1,000 nplib queries as one "sample" (and on the
250 np examples). Unknown: how family-rich the hidden test is; the idea only pays if it is.
Gate: ≥ +0.03 on documented nplib c2 of the queries that have a network neighbour; no loss on
the rest.

## Idea 3 — energy-resolved fragmentation as physics (2 days)

**Status 2026-11-17 (bench):** `ce_order` / `ce_low_share` carry weak signal (pairwise 0.64 / 0.69 on
the 81–91 multi-energy nplib windows) and do not move MRR on nplib; judged properly only on
np_holdout (prior-dominated) or with the parametric barrier/temperature model of track 4.
Features implemented (`casmi/energy.py`: `ce_order`, `ce_low_share`, `q_ce_n`). Applicability: ≥ 2 distinct collision energies
for 81 % of stand-in test molecules, 58 % of np_holdout, 19 % of nplib (library spectra are
single-energy), so the judge for this idea is np_holdout plus the 190 multi-energy nplib
structures. Honest fusion rebuild in progress: gpu6_fam_pool (validation *and* pool families
excluded), pool + np_tune features on Kaggle, fusions with / without the ce features.

Each molecule has several spectra (collision energies, adducts). We average scores over them.
The energy at which a fragment first appears says which bond breaks first; our `FragmentScorer`
gives per peak the cleavage depth and the bond type of the simplest explaining fragment. Feature
per candidate: consistency between observed appearance order (low-CE peaks) and predicted
lability (depth-1 cleavages of glycosidic / ester / amide bonds first), plus the share of low-CE
intensity explained by depth-1 fragments. Fusion features (`ce_order`, `ce_low_share`), fusion
retrained on gpu4_fam features with the family holdout (pool recipe or np_tune + nplib-700 —
needs a decision; see decisions.md).
Gate: ≥ +0.02 on the judge for molecules with ≥ 2 collision energies.

## Then — ICEBERG / GLACIER (3 days; external models, approved to *evaluate*, ship on evidence)

ms-pred (Coley group, MIT): predicted spectra for the top-k candidates per molecule, cosine to
the observed spectra as a fusion feature next to `fwd_cos` (our cleavage v4). CPU inference is
the constraint: top-30 candidates × 400 molecules must fit the 9 h; measure on Kaggle first.
Gate: ≥ +0.03 on the judge.

## Cost and time

GPU: none for ideas 1–3 (CPU features + LightGBM); ICEBERG inference on Kaggle CPU or a short
GPU pod (≈ $0.5). Calendar: idea 2 by 18 Nov, idea 1 by 21 Nov, idea 3 by 23 Nov,
ICEBERG/GLACIER by 27 Nov; the 30 Nov milestone (LB median 0.435) stays the target but is not
expected from ideas 1–3 alone.

## Track 4 — a factorised forward model: proton retention × cleavage probability (added 2026-11-17)

**Status 2026-11-17 noon:** proton_v1 (pairwise 0.93) and proton_additive (0.92: a per-fragment
basicity scale), cleave_v1 (AUC 0.90) trained; depth-1 factorised forward model `casmi/models/ffm.py`;
on the candidate bench ffm_cos has the best pairwise accuracy (0.73) and ffm_share ties the best
hand-made feature (MRR@30 0.473 vs base 0.426); plain fragment features + ffm_share re-sort the
honest ranker's top-30 to 0.516 (novel bin 0.398 → 0.468). Parametric lability (barrier per bond +
temperature(CE)) tested: −0.03 AUC vs the free model (12:03) — lability is not purely additive
(charge-directed cleavage); CE transfer works for both (free model AUC 0.895 on held-out 40 eV).
Next: barrier coupled to the basicity difference, depth-2 simulator, whole-window application,
xTB comparison of f.

Headroom (honest ranker gpu4_fam, documented nplib c2): the answer is rank 1 for 24 %, in the
top 5 for 63 %, in the top 10 for 72 %, missed for 17 %. A reranker that orders the top 10
correctly lifts the judge from 0.40 to 0.72; expensive candidate-specific physics is affordable
there (400 × 10 structures per run; ≈ 25 core-seconds per candidate inside Kaggle's 9 h).

1. **Learned "who gets the proton"** (first; labels are free). For every training spectrum,
   enumerate depth-1 cleavages; each gives two complementary fragments and two possible m/z (one
   per side keeping the proton); the spectrum says which side appears and how strongly → tens of
   millions of labelled pairs. A small model over the two fragment substructures + protonation
   context predicts P(side keeps H+); it is local chemistry (amines, amides, carbonyls near the
   cut), so it generalises across scaffolds. Use: weight each peak explanation in
   `casmi.fragment.FragmentScorer.explain` (today either side with ±2 H is accepted), tighten the
   frag_* and ce_* features and the biotransformation mass rules. Validation: held-out structures
   (family holdout), agreement of predicted and observed side; QM proton affinities on a subset.
   Cost: hours of CPU for labels, < 1 h GPU.
2. **xTB experiment** (CPU only, tens of core-hours). *Started 2026-11-17 13:10:* `scripts/xtb_pa.py`
   (GFN2-xTB via tblite + ASE on Kaggle CPU with internet) computes proton affinities of the 1,500
   most frequent cleavage fragments (33 % of label sides) for comparison with the learned basicity
   scale f (proton_additive); then QM labels for out-of-library fragments. Original plan: top-10 candidates of the honest ranker for
   the 300 nplib queries; GFN2-xTB proton affinities and cleavage (reaction) energies for the
   depth-1 fragments; replace the depth weights in the fragment / energy features by them; does
   the correct isomer move up? If yes → a learned surrogate for the energies (QM labels on our
   own training structures) so inference fits Kaggle.
3. Full QM dynamics (QCxMS-style) is out: hours per molecule and, in benchmarks, below trained
   models for CID; QM energies as features is the pragmatic path.

4. **Whole-window application.** Fragment enumeration costs tens of ms per candidate, so with
   the proton model the frag_* / ce_* features move from the top-20 (`frag_top_k`) to the whole
   mass window (~400 candidates × 400 molecules ≈ a few core-hours on Kaggle). That changes who
   enters the top 25 (17 % of documented answers are currently ranked below 25), not only the
   order of the top 10. Judge both: top-25 recall and MRR on the family-holdout judge.
5. **Factorised forward model.** Intensity of a fragment ion ≈ P(protonation site) ×
   P(cleavage k | site, energy) × P(this side keeps H+ | cleavage), summed over pathways, plus
   sequential fragmentation of the product. ICEBERG and our cleavage v4 learn the (bond, side)
   intensity in one pot; CFM-ID separated break probability from charge placement. Separating
   gives each factor its natural data (retention: spectral labels + QM proton affinities, local
   chemistry → transfers across scaffolds; cleavage: spectra + xTB energies, with the collision-
   energy ramps measuring the energy dependence directly) and small, data-efficient models.
   Order: retention model (step 1) → cleavage-probability model fitted on the same spectra with
   retention held fixed → product replaces the depth heuristics in the fragment / energy features
   and becomes a second forward score next to v4. Kaggle budget: inference per candidate must stay
   ≈ 25 core-seconds for the top-10 and milliseconds for the whole window.

Gate for the track: ≥ +0.03 on the judge with no loss on np_holdout; the novel bin must move;
for step 4 also top-25 recall on documented nplib (0.83 today).
