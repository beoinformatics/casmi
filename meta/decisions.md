# Decision log

Newest entries go at the top. Each one records the evidence, the decision and what would change
it. Detailed numbers live in `EXPERIMENTS.md` and `meta/submissions/`.

## 2026-12-14 — Finals switched to 031g (fork track) and 038p2 (own track)

**Evidence:** both switches are ties on the public LB (noise ≈ 0.035). Own track: 038p2 0.397 vs
038b 0.396; the runs share every model and knob except the documentation prior (0.10 vs 0.0).
Fork track: 031g 0.515 vs control 031c 0.514; 031g = 031c + the Dcut candidate channel (031e,
flat at 0.514) + GLACIER on [M-H]- spectra for negative-only molecules (031f, 0.515). The additions
touch ~30 test molecules and left the public score unchanged within one molecule.

**Decision (user, 14 Dec):** finals = **031g** and **038p2**, replacing 031c and 038b. Reason:
equal scores, and each pick carries more of our own methodology: 038p2 runs the complete own stack
(organism prior + documentation prior), 031g carries two in-house contributions (Dcut channel,
negative-mode GLACIER) inside the fork. Selected manually on Kaggle; never 012.

**What would change it:** nothing; the deadline is 14 Dec 23:59 UTC.

## 2026-12-13 — Final selection: 031c (fork track) and 038b (own track); submissions closed

**Evidence:** fork track: 031c 0.514 is the best score; every own term added to its fusion scored
at or below it (031a LP −0.003, 031h Dcut −0.005, 038a Tally −0.009, 038d organism −0.021). Own
track: 038b 0.396 is the best own score; the like-for-like Tally swap 038e3 scored 0.395, the
documentation prior 038p2 0.397 (+0.001, third neutral LB reading of the prior after 026a and
033c), and six random joint knob wiggles scored 0.364–0.395 (narrow steps, factor ½–2: 0.371–
0.395; wide steps, factor ¼–4, both directions: 0.364–0.369). 038b therefore sits near a local
optimum of the fusion surface with a basin of about a factor 2; the best-of-n selection bias
(≈ +0.008 for 4 draws) covers 038p2's +0.001. Hidden-test runtime of the own stack is 8.3–8.8 h
incl. queue, so no component can be added (L2+L6b ensemble projected 9.3–9.8 h; L7 ~10.8 h).

**Decision (user, 13 Dec 20:55 CET):** finals = **031c** and **038b**, selected manually on
Kaggle (never 012). No ablations ("ablationed out"); the 2 remaining slots of 13 Dec go to two more
narrow wiggles with the prior at 0 (038w7/w8, user 21:00 CET: "zero to lose"); the 5 of 14 Dec stay unused. The own pipeline ends at 0.396–0.397 public LB, just below the user's
0.4 "minor success" mark; the fork at 0.514.

**What would change it:** nothing before the deadline (14 Dec 23:59 UTC); the private LB (69 %
of the test) decides the final rank.

## 2026-12-12 — Retrospective: two things to do earlier next time (user)

**Evidence:** the own pipeline plateaued at 0.39-0.40 by 9 Dec; validation stopped ranking
variants (Tally L/L2/L3/L4/L6b all +0.06-0.07 on the holdouts, 0.384-0.396 on the LB); every own
term added to the fork's fusion was <= 0 (LP -0.003, Dcut -0.005, Tally -0.009, organism -0.021).
Daily slots went unused on 10-11 Dec while single-knob probes were weighed one by one.

**Lessons:** (1) the random joint-knob "wiggle" of the final config (038w1-4) should have started
days earlier: once the LB and validation disagree, free slots are the cheapest experiments left, and
a seeded random walk uses them without a hypothesis per slot (record seed, knob values and the
best-of-n selection bias). (2) Joining another team was never evaluated before the 7 Dec merger
deadline; it should have been a dated item on the plan.

**What would change it:** a competition where validation keeps predicting the LB, or where slots
are scarcer than ideas.

## 2026-12-04 — Reopen the 90M PubChem tier for our own final, as a gated, promotable channel

**Evidence:** removal probes on the 0.514 fork (032, public MRR@25, higher is better): no
PubChem channel 0.444 (−0.070), no overlays 0.473 (−0.041), no generation 0.483 (−0.031); R2/R4
pending. The fork's PubChem channel searches ~105M structures outside its main pool, adds a
popularity term z(fit) + 0.15·(log1p SIDs + log1p PMIDs), interleaves gated slots and promotes a
confident, documented leader to rank 1 (its notes: promotion alone ≥ +0.024). Our 011 (two-tier,
slots 2/4/6, old contrastive model, no popularity term, no promotion, base 0.247) scored −0.009.

**Decision (user, 4 Dec):** lift the 14 Nov deferral for the own final. Re-run the tier-2 channel
on the 029a base (LB 0.375) with the main model (peakatom Dcut-d2_np8; graph rerank of the top
64 tier-2 rows), the popularity term and a promotion rule, rebuilt from primary PubChem files
(MIT-clean). Kaggle datasets casmi26-db-full / casmi26-fp-full / casmi26-tier are reused.
Validation caveat: n_sid counts spectral depositors, so np-h numbers for the popularity term
and promotion are optimistic (leak rule, 15 Nov); the LB judges.

**What would change it:** tier 2 + promotion within noise of 029a on the LB, or R2/R4 showing a
larger single part.

---

## 2026-12-01 — Fork the public 0.488 stack as the LB base; graft our models into it

**Evidence:** two weeks of single changes on our own stack sit at 0.35–0.38 (026k–030b), within
LB noise of each other; reranking variants (029b, 029c, 030a/b two-level) were flat or negative.
Our stack is ~0.11 below the public stack (012 reproduction: 0.485). **Decision (user, 1 Dec):**
reverses the 17 Nov "no fork" rule. The private 012 copy of `zz3t3rn41/casmi26-peaks-to-structures-v2`
becomes the base for LB work; our components (Learned Physics, Dcut ensemble, FW) go in as
overlay cells late in its chain, one per probe. Two finals: one fork-based (rank), one fully our
own (029e or better; MIT-clean, prize-eligible, the portfolio piece). Replacing the fork's
CC BY-NC-SA / unknown-licence parts with ours is a later, optional step. **Would change it:** if
no graft moves the fork after ~3 probes, stop grafting and spend the remaining time on the
write-up.

## 2026-11-30 — The LB judges the remaining stacks; validation becomes a bug check

**Evidence:** the last three optimistic misses (028h, 029b, 029c: -0.04 to -0.12 vs prediction)
were all changes to how library evidence is used, judged on validation queries whose libraries are
unrealistic. nplib c1 queries had near-copies of their own spectra (89 %); np compounds carry ~300
cross-instrument references each; neither split shows the LB's negative-mode gap (np-h c1x,
EXPERIMENTS 30 Nov). The public stack cannot be compared cleanly on validation (trained on all of
train). Model swaps that use train-only models were predicted well (028g ~0 error).
**Decision (user, 30 Nov):** no more validation gating. The remaining <= 20 stacks are fixed in
`meta/lb_plan.md`, each a single change against 026r / 028g, and judged on the public LB. Bug check
= `scripts/smoke.py` (20 np-h molecules, ~10 min), not a full validation run. Holdout structures may
enter training (trust layer, final fine-tunes). Ties within 0.02 go to the simpler stack. Replaces
the "two decision splits" rule (AGENTS.md status note 15 Nov) for the rest of the competition.
**Would change it:** LB results that contradict each other on repeated comparisons (noise larger
than assumed), or a test-like validation set that orders past LB results correctly.

## 2026-11-29 — Trust ranker v1 not kept (LB 0.349)

**Evidence:** 029b (026r + learned library-trust ranker) LB 0.349 vs 026r 0.368; CV and the
LB-fitted predictor (+0.066) were wrong in sign. **Decision:** 028g (0.372) stays the base; no
029c; the LB-fitted predictor is used for model-score changes only, not for changes that reorder
library hits or are trained on validation regimes. **Would change it:** a ranker variant that keeps
the hit rule (hits first + ranker on the rest) and is judged on np-h c2-far before a slot.

## 2026-11-29 — Learned library-trust ranker; holdout queries become its training data

**Evidence:** the public 0.488 engine learns library trust in a LightGBM ranker; our strata are
level with it where the library cannot help (0.127) and behind where it can. Prototype
(scripts/ranker_proto.py, 5-fold by query on the 319 cached holdout queries): predicted LB 0.457
vs 0.361 for rebuilt 026r (+0.04 from fusing the model scores alone, +0.05 from library evidence).
**Decision (user, 29 Nov: option 2):** train the shipped ranker on np_holdout + nplib_holdout (all
cached queries, c1 + c2-sim cells) plus np_tune. From now on np_holdout / nplib_holdout are not
clean for judging this ranker; judges are the cross-validated estimate above, the LB-fitted
predictor, np-h c2-far, and the LB. Reverses the 23 Nov "model over ranker" line for this one
ranker (base models stay in-house; ranker features are ours).
**Would change it:** the first ranker submission scoring at or below 026r.

## 2026-11-29 — Cross-polarity term dropped; hybrid Learned Physics kept

**Evidence:** LB 028d (cross-polarity term) 0.334, -0.034 vs 026r; 028h (with the hybrid) 0.344;
028g (hybrid alone) 0.372 (+0.004). The c2-sim test of 28 Nov evening had predicted the loss
(wrong candidates with positive references overtake answers without spectra).
**Decision:** drop the cross-polarity term and every library-evidence term below the hit
threshold; keep the hybrid Learned Physics in the stack; judge library-side changes only under
the hidden-test class mix (np-h c2 / c2-far, LB-fitted weights).
**Would change it:** a library term that is neutral on np-h c2-far and gains on c1.

## 2026-11-28 — New evaluation set np-h ("h" for hidden), calibrated to the LB

**Evidence:** every library-evidence idea tested on 28 Nov gained in c1 and lost in c2-sim, and the
verdict hinged on the class mix, which our blends weigh about 50/50 while the LB has ~10-15 %
library hits (probe A). Validation answers are library compounds, so their relatives are in the
library more often than the hidden test's. The 20 Nov calibration plan (plan_lb_calibration.md)
stalled because the per-version reruns never finished.

**Decision (user OK, 28 Nov):** build a separate evaluation set **np-h** (existing splits
untouched): the parity queries (np_holdout 125 + nplib_holdout 300, test.parquet format, run
through the Kaggle pipeline) under three conditions: c1 (only the query rows leave the library),
c2 (answers leave the library) and the new **c2-far** (also every library structure within Tanimoto
>= 0.7 of an answer, simulating "no relatives with spectra"). Rerun ~8 submitted versions spanning
LB 0.25-0.37 on it and fit the condition / split weights to their LB scores; np-h becomes the judge
only if it orders the versions like the LB (leave-one-out).

**Would change it:** np-h not tracking the LB better than the current blends.

## 2026-11-28 — Structural fixes first; knob-turning and external tools only after the LB median

**Evidence:** the LB gap to the public reference sits in negative-mode molecules (026z1 0.224 vs
026z3 0.311). Today's diagnosis: our library search ignored references of the other polarity (59 %
of library structures are positive-only) and Learned Physics treated Na+/K+ fragments as
protonated. Fixes 028d (cross-polarity term), 028g (hybrid Learned Physics), 028h (both) are queued
for 29 Nov. Small refinements tested today (entropy for the term, FW off for negative spectra,
learned matcher v2) give +2..+3 of 117 validation queries each.

**Decision (user):** until the LB median is reached, slots go to new ideas that attack a diagnosed
cause, not to knob tweaks or attribution probes. Once at the median: phase A, knob-turning (term
weights, FW off for negative spectra, hit threshold 0.9, entropy, LP / FW weights, literature
prior); phase B, select external tools after licence checks, as additions on top of the in-house
stack (forward-model reranking overnight, bigger PubChem tier + popularity prior, pretrained
embeddings). Finals chosen by hand; at least one fully in-house.

**Would change it:** 028d / 028h flat on the LB (then the negative-mode gap lies elsewhere: false
hits or the prior, and those become the next structural tests).

## 2026-11-27 — Analog vote and generation off; the strong stratum gets the work

**Evidence:** 026w (+ analog vote 0.5) LB 0.360 vs 026r 0.368; 026x2 (+ generated analogs from rank 3)
0.358. Window validation had promised np +0.052 / nplib +0.024 for the vote. 026y: our weak stratum
(library cosine < 0.825, positive only) scores 0.127, the same as the public 0.500 line; our strong
stratum scores 0.241 vs their 0.373. In the weak stratum the answer is at rank 1 or missing (public
reversal probe), so tools that reorder ranks 2-25 there cannot pay.

**Decision:** no further analog-vote or generation slots (code stays, default off). 28 Nov slots go to
splitting the strong stratum (026z1 negative mode, 026z2 positive hits >= 0.825) and to the np8
fine-tunes; local work moves to library-hit ordering and negative-mode handling.

**What would change it:** a strong-stratum diagnosis showing analog-based candidates fixing misses
there (e.g. hits whose library structure is a near-isomer of the answer).

## 2026-11-25 — The gate stops being a veto; the LB decides, slots get filled

**Evidence:** 29 submissions in 12 days of 60 possible slots (none on 23 Nov, one on 17 and 22
Nov). The within-formula gate underrated FW twice (026b, 026c: about +0.03 above prediction; FW
gave our best LB, 0.351), and ideas were dropped on the gate alone without an LB test (v7
ranking fine-tune, v6, depth-3 cuts, ICEBERG demoted, FW v2 nearly). Prior changes went the
other way (004, 006, 026a). The gate's noise (about +-0.015..0.03 paired), its unlike-the-test
molecules (public libraries, all in train) and its one-stage view mean it cannot predict LB moves
at the 0.02 scale where most changes live; the LB itself is +-0.035. A gate run also takes about
1 h, and waiting for it stalls the work (user, 2026-11-25).

**Decision:** (1) the gate only screens for breakage and large regressions (clearly worse than
about -0.05); anything that runs cleanly goes to the LB as a single-change probe. (2) Fill 4-5
slots a day in the user's order: new concepts, then new fine-tunes, then re-weightings (queue in
meta/BACKLOG.md). (3) Gate and validation runs are diagnostics (where the score is lost, why
something works) and run in the background; nothing waits for them.

**Would change it:** a gate variant that predicts LB differences across our paired submissions
(full-pipeline MRR on timsTOF np queries is the candidate).

## 2026-11-24 — Development is measured without the documentation prior

**Evidence:** on np_holdout c2 the PMID prior alone scores 0.81 and the model alone 0.30
(17 Nov diagnostic), while the prior alone is worth about 0.10 on the public LB (001). Our np
validation compounds are famous (~220 public spectra each), so every pipeline number that
includes the prior (c1s 0.90, c2 0.71 on np_tune today) is inflated for the LB and hides the
methodology. The within-formula gate is prior-free and tracks the LB (about 0.95 over 018-025);
the gate-identical dev set reproduces the gate's np split within 0.02 for D, Dcut, LP and their
combinations.

**Decision (user):** while we develop methodology, every evaluation runs with
`prior_weight 0`. Where the prior is needed (a submission decision), validation runs with
`doc_neutral: true`: a held-out truth's documentation counts (n_pmid, n_sid, n_syn) are set to
its window's median, so it looks like an average documented candidate, not a famous one.
Submissions keep `prior_weight 0.1` (LB-validated in 004) until an LB probe says otherwise.

**What would change it:** an LB probe showing that doc-neutral validation mispredicts the LB, or
that the submission does better with a different prior weight.

## 2026-11-24 — External model approved: DiffMS (structure generation for class 3)

**Evidence:** class 3 (not in PubChem / COCONUT) is near zero for every approach, and only a
generator can propose a structure that is in no reference. DiffMS (Bohde et al., ICML 2025,
github.com/coleygroup/DiffMS) has a transformer encoder over peak formulae and neutral losses and
a graph-diffusion decoder constrained to the heavy-atom composition of a known formula, with
pre-trained checkpoints on Zenodo. Licence: MIT (checked in the repository's LICENSE). Training
data: decoder pre-training on HMDB, EPA DSSTox, COCONUT (2025-03) and MOSES structures; encoder
(MIST) on CANOPUS (NPLIB1) and MassSpecGym spectra. All public.

**Decision (user, 2026-11-24, after a search for public decoders):** adopt DiffMS as the class-3
candidate generator; rank its samples with our forward models. Fallback if it does not
integrate: IBM SMI-TED (Apache-2.0) as a frozen SMILES decoder.

**Caveat:** our validation truths overlap DiffMS's training data (COCONUT; MassSpecGym holds
89 % of the Enveda structures), so class-3 numbers on our splits are optimistic. Report them on
truths outside its training sets.

**What would change it:** runtime beyond the Kaggle budget, or no gain over zero on the
non-overlapping truths.

## 2026-11-24 — Build the formula-word model (heavy-atom compositions as words)

**Evidence:** sub-formulas of the precursor explain 0.909 of the top-3 peak intensity,
against 0.774 for depth-2 fragments (the "lego" ceiling: rearrangements). With measured spectra
the top 3 peaks rank isomers at 0.927, and 63 % of the top-3 ion formulas are unique given S.
As words, heavy-atom compositions number a median of 248 per molecule.

**Decision (user):** build it as in `meta/plan_formula_words.md`. Per-candidate vocabulary of
compositions; word tokens attend to the GNN atom states; intensity softmax plus H softmax;
trained on true structures only (cross-entropy, no decoys); checkpoints judged on np_tune as
well as on held-out training molecules.

**What would change it:** the stage-1 checks failing (annotation coverage well below 0.9 on
training spectra), or a first model that cannot beat w256 within-formula on np_tune.

## 2026-11-24 — Four parallel runs: top-peak objective and atom attention, on both base models

**Evidence:** see the three entries below. The ranking signal lives in the 1–2 largest peaks,
positions matter more than sizes, and the model's main error is giving true fragments almost no
intensity. Dcut lacks depth-2 fragments for 45 % of the top-peak intensity. Atom attention had
only been tried in the Peak Shape head (v6), never where intensity is decided.

**Decision (user):** a 2 × 2 on parallel pods (same cost, less waiting): Learned Physics with the
top-peak term, with and without cut-atom attention in the intensity head (`top3`, `top3att`);
Dcut with depth-2 fragments (512 slots by physics weight), with and without cut-atom attention
for the fragment states (`Dcut-d2`, `Dcut-d2att`). Each attention variant is zero-initialised, so
its control is the run without it. The Dcut runs leave the top-peak term off: the trained Dcut
assigns only 0.5 % of its matched top peaks to 'unexplained', so the term would be inactive.
About $9 in total (balance topped up to $24).

**What would change it:** a gate result flat on np_holdout for both LP runs would send the
objective back to design (shared peaks, the 66 % of top-3 rows it does not reach yet). Attention
is kept only if it beats its control on both splits.

## 2026-11-24 — Training objective: spectrum fidelity, focused on the largest peaks

**Evidence:** v7 (truth vs isomer ranking loss) raised train-query MRR from 0.63 to 0.81 and
lost on the gate (−0.048 alone, −0.029 shipped), most where the decoys were COCONUT-only, while
its spectrum cross-entropy rose from 2.71 to 3.03. Across 11 Learned Physics runs, the truth's
spectrum fidelity predicts gate MRR (Spearman 0.73), but not among the good models. With
measured spectra in place of predictions, the 3 largest peaks rank isomers at 0.93
within-formula (all peaks 0.90; Learned Physics 0.755 on the same 140 queries). Size errors up to
a factor of 3 cost ~0.03; random sizes still give 0.835.

**Decision (user):** no unconstrained ranking losses. Spectrum fidelity is the objective, with
MRR as the check. Ranking may improve "along the ridge", with fidelity held as a constraint.
The new term rewards predicting enough intensity (within a factor of 3) at each training
spectrum's 3 largest peaks. It needs no decoys, so the library-vs-COCONUT shortcut cannot
arise, and noise peaks drop out by design. Held-out cross-entropy may rise by at most 0.02.

**What would change it:** a top-peak model that gains in training but not on the gate (as v7
did) would mean the term still finds a shortcut, or the clean-piece restriction biases it.

## 2026-11-24 — Depth 3 and background terms: not used

**Evidence:** depth-3 fragments explain more intensity for truth and isomers alike (0.518 →
0.611 vs 0.490 → 0.583); re-ranking with them is ±0.005. As a normalised background density
(user idea: depth 3 as an ensemble statement, never as weighted fragments) it is null at three
floors. The large peaks no depth-2 fragment explains are half inside the depth-3 regions and
half unexplained even at depth 3, both the same for truth and isomer (0.071 / 0.071 vs
0.084 / 0.075), so they cancel. Across formulas, a perfect formula decision would be worth at
most +0.04 MRR@30 (perfect isomer ranking +0.29), so a formula-level background is not worth
building now.

**Decision (user):** depth 3 stays out of scoring in every form ("tea-leaf reading": it explains
more and rules out less). Effort goes into accuracy at depths 1–2.

**What would change it:** evidence that the shared unexplained large peaks (~7 % of intensity)
are a specific ion class the fragment model could add (rearrangements, H shifts beyond ±3).

## 2026-11-24 — v7 (isomer-ranking fine-tune) rejected; v6 not adopted

**Evidence:** v7: see above. v6 (new Peak Shape head with cut attention, instrument input):
gate at 114 queries −0.014 (−0.046..+0.019), and it reproduces the truth's spectrum slightly
worse on validation molecules (log-likelihood −5.421 vs −5.380).

**Decision:** w256 stays the shipped Learned Physics model. No v7b with a smaller ranking weight;
the constrained top-peak objective replaces it.

**What would change it:** none pending.

## 2026-11-23 — Dcut: fragments as cleavage events (cut-site pools in the peak-fragment model)

**Evidence:** D represents each fragment as the mean GNN state of its atoms, so the model sees
which piece survived but not where it broke. Isomers with shared fragment masses can then differ
only through those averages. The fragment appearance model (`casmi/models/fragapp.py`), which
pools the cut atoms, the atoms across the cut and the outside separately, gave a strong signal
for which fragments appear (21 Nov). Same within-formula gate (364 queries), MRR, higher is
better: D combined np 0.561 / nplib 0.643, Learned Physics 0.554 / 0.675, DreaMS adapter
0.361 / 0.541. D and Learned Physics beat DreaMS in every polarity group with enough queries.

**Decision (user, "a real conceptual enhancement"):** add `PeakAtomConfig.cut_pools`
(`--cut-pools`). Per fragment, three more mean pools over the GNN atom states are concatenated
and projected (zero-initialised) into the fragment state:
- `cut_in`: fragment atoms on a broken bond;
- `cut_out`: outside atoms bonded to the fragment (what kind of bond broke);
- `rest`: the outside atoms (the neutral loss).

The masks are derived in the model from the existing membership matrix and bonds, so the
molstore and data pipeline are unchanged. Run `build/run_peakatom_Dcut.sh`: D's exact recipe
(init mergedz_judge, 20k steps, `--reverse`) plus `--cut-pools`, so the original D run is the
control. This replaces the first idea of warm-starting from D plus a continued-D control: one
run instead of two, and no continued-training confound. About 2 h and $1.50 on an RTX PRO 4500.
Judge alone, combined and in the shipped form with Learned Physics at W 1, on np and nplib.

**What would change it:** Dcut flat or worse on np_holdout (the D vs v2 differences were about
+0.02, within one seed's noise, so a gain must hold on both splits). If it is flat, try pooling
the cut bonds' features too before dropping the idea.

## 2026-11-22 — Raw PubChem downloads and old event sets deleted (Mac disk full)

**Evidence:** the host Mac's disk (the project is a virtiofs mount of it; check with
`df -h /workspaces/casmi`, not `df /`) reached 98 %.

**Decision (user):** deleted `data/external/pubchem` (15 GB raw bulk files; the candidate DB and
`cid_meta` built from them stay) and `artifacts/fragevents{,_v2,_v3,_v4,_me}` (6.6 GB; replaced by
`fragevents_full`, trained models stay). Rebuilding the DB now needs a fresh PubChem download.

## 2026-11-21 — Train energy-dependent models on single-energy spectra only

**Evidence:** 19.5 % of training spectra (495k) and ~25 % of the (local stand-in) test spectra are
stepped-energy merges (collision_energy_ev = [20, 40, 60] etc.), read so far as one energy (40).
A stepped spectrum is the sum of spectra at each step, so its energy is ambiguous.

**Decision (user):** train energy-dependent models (breakdown curves) on single-energy spectra
only (`artifacts/ce_steps.parquet`, steps <= 1), like training the appearance model on clean
peaks. Stepped spectra are handled at inference by averaging the trained model's prediction over
the steps.

**What would change it:** too little single-energy data for some chemistry, or evidence that
stepped spectra behave unlike the average of their steps.

## 2026-11-21 — Exclude low-precision spectra (for now)

**Evidence:** a gallery failure (N-acetylmuramic acid, nplib_holdout) had cosine 0.002 because its
spectrum's masses were recorded to one decimal (138.3 for 138.055): nothing can match at 10 ppm.
Such spectra (m/z to 1 or 2 decimals) are 6.6 % of nplib_holdout gate spectra and 1.7 % of the
training library (MS-DIAL 27 %, MassBank 9 %, MoNA 6 %), none in np_holdout or the enveda sources.

**Decision (user):** exclude them from scoring, gates and training of new models; detect with
`casmi.io.low_precision`. Not used yet: may be revisited with a wide tolerance if needed.
Same for noise-dominated spectra (many peaks of similar height, `casmi.io.low_signal`; user,
2026-11-21): 0.3 % of enveda-180, 4.6 % of enveda-np-examples, up to 9 % of other sources.
Per-spectrum flags: `artifacts/spectrum_quality.parquet` (`scripts/build_spectrum_quality.py`).
Applies to training data and library references; validation and test queries stay as they are
(the hidden test may contain such spectra).

**What would change it:** evidence that the hidden test contains low-precision spectra (it is
timsTOF, so unlikely).

---

## 2026-11-20 — Calibrate validation to the leaderboard by importance weighting

**Evidence:** validation and LB disagree by a factor of ~3 on class 2 (probe A: ≈ 0.18 MRR on the
~88 % of hidden-test molecules without a library hit, vs 0.48–0.66 on nplib / np c2). Model
gains shrink on the way to the LB: within-formula np +0.10 (016b → 019) became +0.03 on the LB
(0.259 → 0.288). The peak-fragment gains are largest on N-containing molecules (+0.13) and
smaller on CHO-only (+0.04–0.08), which would fit a hidden test richer in CHO-only molecules.

**Decision (user idea):** fit per-molecule weights on the validation set so that, for every
submitted version, the weighted validation score reproduces its public LB score; use the
weighting (if it predicts held-out versions) as the judge, and read its coefficients as a
description of the hidden test ("are there more CHO-only / heavier / more aromatic molecules
than in validation?"). Method and data: `meta/plan_lb_calibration.md`. From now on every
submission keeps a parity run of its exact cfg (`artifacts/val_by_version/`). No work on priors.

**What would change it:** leave-one-version-out shows no better LB prediction than the
unweighted validation score, or the fit needs more than a handful of parameters (fitting LB
noise).

---

## 2026-11-19 — More data for the model: unused adducts, simulated natural products

**Evidence:** train already holds every major public library (MSnLib, RIKEN, GNPS, MassBank,
MoNA, MS-DIAL, spectraverse); MassBank/GNPS add 1,449 structures (+0.5 %). Training on close
relatives of the validation molecules (gpu3 vs gpu6) is worth +0.07 within-formula np, more than
any architecture change: chemistry coverage matters. The merged model overfits after ~25k steps
(train loss 0.45, held-out 0.99), so capacity is not the limit.

**Decision (user, "yes to all"):** (1) train on the 358k spectra in non-test adducts
(mostly dimers, seen as the monomer: `--monomer-view`, +5.9k structures); (2) prototype
simulated spectra for 100k COCONUT structures with our own forward model (ffm; cosine to real
spectra only 0.15, so a test of the idea, not of a good simulator); (3) **ICEBERG (simulator)
and DreaMS (pretrained encoder) are approved for consideration** if the prototype shows a gain;
licences to be checked (both MIT as far as known) before anything ships.

**What would change it:** neither (1) nor (2) moves within-formula np on the judge run.

**Update (same day, user concern):** simulation paused after 15k structures (chunks kept,
resumable). The simulator was trained on the same train spectra, so its output adds no new
measurements, only its generalisation, and at cosine 0.15 to real spectra that is mostly wrong.
Real new information comes from the unused adducts and from unlabelled real spectra (DreaMS
pretraining); the forward model is better used as a ranking-time second opinion than as data.

---

## 2026-11-19 — The pool was not the lever either: the gap is the scoring engine

**Evidence:** 016b (our pipeline on the reference's 0.7M train ∪ COCONUT pool) 0.259 vs 010
0.247 on our 2.84M pool: neutral. Reference ablations: full 0.485, no forward models 0.388, + no
PubChem channel 0.378, + no second engine 0.347 (014 − 017 ≈ +0.04). Same pool, reference main
engine ≈ 0.34 vs ours ≈ 0.25. Every prior/pool/slot change since 003 landed at 0.24–0.26: that
band is our engine's level, not a symptom of priors or dilution.

**Decision:** stop prior/pool/slot experiments. Next work is the scoring engine itself: a
component-by-component comparison (library search, analogue propagation, ranker trained on
whole-engine simulations, feature set) on our validation, then rebuild the biggest missing piece
MIT-clean. Forward models (≈ +0.10 in the reference) are the second lever.

**Would change it:** a component comparison that shows no single difference worth ≥ 0.03.

---

## 2026-11-18 — 011 scored 0.238; substructure model parked; reproduce the public 0.488 stack

**Evidence:** 011 (two-tier, full-PubChem slots 2/4/6) 0.238 vs best 0.247: since 003 (0.239)
no submission has moved the LB beyond noise, whatever validation said. The substructure model
(subform_v1, EXPERIMENTS 2026-11-18) fails its gate: alone 0.19 on documented nplib c2 vs 0.405,
novel bin 0.07; best mix +0.02. Leaderboard (5,485 teams): 1,557 at 0.48–0.50 (the public
lineage), flat ~90 per 0.02 bin around our 0.25, 36 above 0.50.

**Decision (user):** stop own-development experiments; reproduce
`zz3t3rn41/casmi26-peaks-to-structures-v2` (0.488) unchanged as a private kernel
(`bindewald/casmi26-ref-488`), confirm its LB score with one submission, then swap our
components in to locate the gap. This is the diagnostic named in the 17 Nov (late) entry, whose
trigger (011 below 0.30) is met. Whether a reproduction may become a final submission is the
user's call (licences: much of the stack is CC BY-NC-SA / unknown, meta/public_notebooks_review.md).

**What would change it:** a reproduction far from 0.488 (then the notebook needs inputs we
lack), or a component swap that closes most of the gap with our own code.

---

## 2026-11-17 (late) — no fork of public notebooks for submission; own MIT pipeline, judged on the LB

**Evidence:** 006–010 moved validation by 0.1–0.4 and the public LB by < 0.02 (0.237–0.247);
probe A: 0.09 from library hits, ≈ 0.18 on no-hit molecules vs ≈ 0.4 for the public stack.

**Decision (user):** prize eligibility matters, and the project is above all a portfolio piece
for job applications. Final submissions stay our own MIT-releasable pipeline; public notebooks
are a source of ideas rebuilt from primary sources, never forked for submission. A fork may be
run only as a private diagnostic (swap our components in to find the weak one), never selected
as final. Structural changes are now tested directly on the LB (2–3 slots/day, expected effect
≥ 0.05), with np_holdout c2 ≥ 0.80 as the only pipeline-sanity guard; 011 (two-tier) is the
first. The Phase 7 write-up is a deliverable in its own right.

**What would change it:** if 011 and the PubChem-channel probes all stay below ~0.30, run the
public 0.488 stack once as a diagnostic baseline (component swaps), not as a submission.

---

## 2026-11-17 (evening) — 010 scored 0.247: the honest judge does not track the LB either; next lever is coverage

**Evidence:** 010 (gpu6_fam_pool + fusion_v2 + physics) 0.247 on the public LB, equal to 008 and
+0.010 over 009, against +0.116 on documented nplib c2 (0.436 → 0.552) and np_holdout c2 0.92.
Removing family recall from the judge did not make validation gains transfer.

**Decision:** per the afternoon entry's rule (≤ 0.25), stop optimising ranking on the current
judge. The next lever is coverage: the 2.84M DB misses 46 % of NP-like library compounds, and the
hidden test differs from documented nplib in DB recall / documentation profile in a way the
novelty bins do not capture. Physics track and ICEBERG/GLACIER wait until coverage is addressed.
008 and 010 are tied best; 010 is the better-founded pipeline.

**What would change it:** a coverage change that lifts recall on validation without an LB gain
would point back at ranking (or at a test distribution we cannot simulate).

---

## 2026-11-17 (afternoon) — ship 010: the first submission chosen on the honest judge

**Decision:** 010 = gpu6_fam_pool (family holdout) + fusion_v2 (pool + np_tune windows featurised
with gpu6; 47 features incl. the charge model and the factorised forward model) + v4 + analog
propagation + generated candidates + external libraries. Chain runs unattended to the score
(user: "do everything automatically all the way to submission").

**Why:** on the honest judge (documented nplib c2, no family recall in model or features) the
fusion gives 0.552 vs 0.436 for the honest reranked model, the novel bin 0.415 → 0.55, np_holdout
0.92; the candidate bench had predicted a re-sort gain of this size without any fusion. Physics
features add +0.008 inside the fusion (robust on the bench, cheap) — their main value is
transfer to novel scaffolds, which only the LB can show.

**What would change it:** the LB is the first check of the honest judge itself. If 010 lands
≤ 0.25, the hidden test differs from documented nplib in a way the novelty bins do not capture
(DB recall / documentation profile), and the next lever is coverage, not ranking. If it lands
≥ 0.30, the judge is trusted and the physics track continues (energy-dependent lability, whole
window, xTB labels, then ICEBERG/GLACIER as features).

---

## 2026-11-17 — three ideas of our own first, then ICEBERG/GLACIER

**Decision (user, 2026-11-17):** implement and test, in this order, (2) diversity-aware slot
allocation, (1) joint reasoning across the molecules of a run (biosynthetic families), (3)
energy-resolved fragmentation as physics; then integrate ICEBERG/GLACIER (ms-pred, MIT; external
models — approved to evaluate). Plan and gates: `meta/ideas_plan.md`. Judge for everything:
documented nplib c2 with the family holdout (model gpu4_fam; 0.40 to beat; novel bins reported).

**Why:** honest stock-taking — every component built so far re-implements published ideas
(CSI:FingerID/MIST, ICEBERG, the public analog/prior/fusion lineage) with less data; the three
ideas are not in the public notebooks; they are CPU-only and cheap to test now that the judge
exists. No more GPU for the contrastive model until a lever is shown to move novel-chemistry
ranking.

**What would change it:** an idea that fails its gate is dropped without a second attempt;
ICEBERG/GLACIER move up if ideas 1–3 all fail.

---

## 2026-11-17 — no inference bug; a fifth of the validation score was family recall; the model's honest class-2 level is 0.40

**Evidence:** parity run (pipeline on Kaggle vs evaluator on the same 425 queries): 0.844 / 0.601
vs 0.844 / 0.600 — the code is right. Stand-in submission: 1.000. Novelty analysis: validation
answers have a training relative at Tanimoto ≥ 0.70 in 74 % of cases (train among itself: 39 %);
model MRR on documented nplib falls from 0.57 (near-duplicates) to 0.28 (novel). Family holdout
in training (gpu4_fam, 4.4 % of structures excluded): documented nplib c2 0.50 → 0.40, the
near-duplicate bin 0.57 → 0.37; scaffold weighting + look-alike negatives (gpu5_famneg): no gain.

**Decision:** (1) every contrastive model from now on trains with `--exclude-val-sim 0.7`
(family-level holdout, protein-style), and the judge is documented nplib c2 under that rule
(0.40 to beat; the sampling tricks are dropped). (2) The validation → LB gap is data, not code:
stop looking for bugs. (3) The remaining 2× gap (0.40 vs ≈ 0.17 on the hidden no-hit molecules)
is the model's generalisation to novel scaffolds plus DB recall; the levers are the model's
objective and pretraining (explicit substructure prediction head; DreaMS-style pretrained
spectrum encoder, on the approved list), not sampling. The 2.84M DB's 46 % miss rate on NP-like
library compounds needs a decision too (full DB lost 0.018 in 007 because the ranker could not
cope with 30× more decoys).

**What would change it:** a model whose novel-bin MRR (< 0.55, n = 21; SE ≈ 0.1) moves clearly
above 0.3 while the family-holdout judge improves — that is the first thing expected to move the
LB.

---

## 2026-11-17 — 009 scored 0.237: the pool-trained fusion does not transfer; next recipe needs unseen answers

**Evidence:** 009 (fusion_pool_mono + analogs + generation + v4 + external libraries) 0.237 vs
008 0.247 on the public LB (−0.010, noise), against +0.114 on documented nplib c2 and +0.14 on
np_holdout c2. The 2026-11-16 (night) entry named this outcome: "an LB move ≤ 0 means the
pool's gpu3-seen structures taught the fusion to over-trust the model".

**Decision:** 008 remains the team's best; 009's components stay in the code but the fusion
recipe is not shipped again until its training windows have answers the contrastive model never
saw. Two options, both needing the user's call: (a) retrain gpu3 with the 800 pool structures
held out (one GPU run, ≈ $1.5 on the RTX PRO 4500) and rebuild the pool features; (b) split
nplib_holdout 700/300 and train the fusion on the 700 (a validation-split change, approval
required). Option (a) keeps every split intact and is preferred. Second lesson: the documented
nplib subset is still library chemistry; a judge closer to the test would be documented
structures with *no* close analog in the libraries (max analog Tanimoto < 0.5), reported as its
own column from `analog_diag.py`.

**What would change it:** a probe showing that 009's loss comes from one component (e.g.
generation off ≥ +0.02) would let the rest ship; the LB rerun of 009 with `generate: false`
costs one slot.

---

## 2026-11-16 (night) — ship 009: pool-trained fusion with analog propagation, generation and v4

**Decision:** submission 009 = fusion ranker `fusion_pool_mono` over gpu3 + prior 0.1 + v4
forward rerank, external libraries (MassBank, GNPS), analog index over train + external spectra
with exact modified-cosine re-scoring (300 rows), analog-derived candidate generation. The
fusion is trained on test-like windows (documented NP-like train structures outside the splits)
plus np_tune, with monotone documentation constraints and masked depositor flags.

**Why:** documented nplib c2 0.500 → 0.626 (every earlier fusion: ≤ 0.504), nplib c1 0.634 →
0.868, np_holdout c2 0.707 → 0.844, no np_holdout c1 loss; the class-3 route exists for the first
time (undocumented nplib c2e 0.004 → 0.159). Expected LB effect: if the hidden test's class-2
molecules behave like documented nplib, ≈ +0.1; the probe-A level (0.18) says they are harder,
so the honest range is +0.03 to +0.1 — above the 2026-11-16 submission threshold only at the
upper end, but this is the first change with a validated ≥ 0.1 effect on the decision subset.

**What would change it:** an LB move ≤ 0 (inside noise) means the pool's gpu3-seen structures
taught the fusion to over-trust the model; the next recipe is then a pool from structures the
contrastive model has not seen (retrain gpu3 without them) or the nplib 700/300 split, which
needs the user's approval.

---

## 2026-11-16 (evening) — v4 ships; the fusion recipe is the open problem; np_holdout is decided by documentation

**Decision:** cleavage v4 replaces v3 in the next shipped config (≤ 45 heavy atoms): +0.02 /
+0.037 / +0.017 on np_holdout c2 / nplib c2 / nplib c2e over base, +0.03 on documented nplib
answers — holds everywhere, too small to submit alone. No fusion ships yet: the documented-only
fusion loses on nplib (c2 −0.02, c2e −0.035), a spectral-only one is e180-dominated. The analog
plan proceeds (ceiling 54 % of documented nplib answers have a Tanimoto ≥ 0.5 relative among
the 50 analogs) with the exact modified cosine as the first fix, because the proxy similarity
does not rank true relatives (corr −0.10 with Tanimoto to the truth).

**Why:** the Step 0 diagnostic shows np_holdout c2 is 0.81 from the PMID prior alone and 0.30
from the model alone, so any np-split gain of a documentation-using fusion says nothing about
class-2 ranking; documented nplib (163 queries) is the judge. The fusion must be trained so that
documentation cannot encode "answer" (leaks 1 and 2) and so that spectral features are learned
on NP-like, not drug-like, chemistry — np_tune (123 documented queries) is too small for the
latter and e180 teaches the wrong distribution.

**What would change it:** a fusion variant (analog features, monotone documentation, exact
analog similarity) that beats base by ≥ +0.05 on documented nplib c2 without an np_holdout
loss → ship as 009 with v4. Otherwise the ranker itself (NP-focused contrastive fine-tuning,
hard negatives from nplib-like windows) becomes the next line.

---

## 2026-11-16 (late) — the fusion's validation gain was two leaks; documented-only training, honest judge pending

**Decision:** no fusion ships until it gains on *documented* answers on both np_holdout and the
documented nplib subset (163 of the 300 pod queries), evaluated with the depositor flags
masked. The fusion is retrained on documented answers only (`--documented-only`), the training
parquet's held-out answer rows have `dep_spectral` masked, and the featurizer now applies the
006 mask. Cleavage v4 is kept (better isomer ranking, ≤ 45 gate) but the forward rerank stays a
+0.01–0.02 effect and is no longer where the effort goes.

**Why:** the first fusion evaluation (np_holdout c2 +0.17, nplib c2 +0.21) decomposed into
undocumented-answer queries (nplib c2 0.44 → 0.83) and an unmasked `dep_spectral` (0.976 on
np_tune answers vs 0.035 on decoys). Both signals are absent for hidden-test class-2 answers
(documented, no public spectra) and would promote train-only / spectral-library decoys over the
truth. On documented nplib answers the leaky model gained +0.05 (c2) and lost −0.04 (c1).

**What would change it:** the documented-only fusion holding ≥ +0.05 on documented nplib c2 and
not losing on c1 → ship as 009 (expected LB effect depends on how documented the hidden-test
compounds are, which only the LB can tell; the LB class-2 level ≈ 0.18 vs np_tune's 0.72 says
"much less than np_tune").

---

## 2026-11-16 (night) — probe A: the LB is 0.09 class 1 + 0.16 class 2/3; class-2 ranking is the gap

**Decision:** all effort goes to class-2 ranking on hidden-test-like chemistry: the fusion
reranker (data built on a RunPod pod; the laptop OOMs at 5.6 GB), then model training against
the failure the fusion features expose. nplib c2e and its doc-poor subset are the decision
metrics; np_tune c2 (0.72) is known to be unrepresentative of the test. No further
external-library or candidate-tier work; no submission below a validated +0.08.

**Why:** probe A scored 0.091 (hits only) against 0.247 for the full 008. Direct public spectra
cover ~10–15 % of the public-LB molecules; on the rest we score ≈ 0.18, the documentation prior
alone ≈ 0.10 (001), and the 0.48 pipelines ≈ 0.4. Candidate coverage is not the visible
problem (007's 90M DB: −0.02 ± 0.03), so it is ordering inside the window.

**What would change it:** a probe showing the 0.156 is dominated by a few lucky molecules, or a
validation split whose c2 reproduces ≈ 0.18 (then that split becomes the judge).

---

## 2026-11-16 (evening) — the public LB is 124 molecules: every move since 003 was noise

**Decision:** LB differences below ~0.05 are not evidence. The two "the LB tracks the np split"
inferences (004, 007) are withdrawn; the reversal of the full DB stands on validation grounds
(np_tune −0.02, the "holds on both splits" rule), not on the LB. Submissions are reserved for
changes whose expected effect is ≥ 0.1 and for probes that decompose the score.

**Why:** the LB page states 31 % of the test data ≈ 124 molecules. SE of an MRR near 0.25 is
≈ 0.035 (one rank-1 hit = 0.008). 004–008 span 0.223–0.247 (< 1 SE). Only 001 → 003 (0.175 →
0.239) was real.

**Consequences:** probe A (008 + `probe: hits`) decomposes 0.247 into class-1 and class-2/3
contributions; a result ≥ 0.15 or ≤ 0.05 is interpretable, anything in between is not.

---

## 2026-11-16 (later) — reversal: back to the 2.84M DB; the LB tracks the np splits, not nplib

**Decision:** submission 007 (full 90.2M DB under the learned ranker) scored 0.225 against
005's 0.243, past the ~0.005 threshold set below, so the 2.84M literature/COCONUT/train DB is
the shipped candidate DB again. The full DB, its fingerprint store and the c2e condition are
kept as diagnostics.

**Why:** the LB moved with np_tune (0.724 → 0.701, −0.02) and against nplib c2e (0.276 →
0.363, +0.09). The same happened in 004 (prior 0.05: nplib up, np_holdout down, LB down). Two
clean disagreements both resolved in favour of the np split mean the hidden test's class-2
compounds are documented, well-known natural products like `enveda-np-examples`; for them the
answer is already in the 2.84M DB and the extra 87M undocumented structures are decoys that
outrank it. nplib's missing-coverage problem is real for nplib but not for the test.

**Consequences:** candidate-tier changes obey the "holds on both splits" rule like prior
changes, with np_tune/np_holdout as the first gate; a bigger tier returns only as a
*documented* middle tier (PubChem structures with synonyms, several depositors or patents) if
it holds on np_tune. The next lever is ordering inside the 25 slots (recall@25 0.93 on np_tune
vs recall@1 0.58): the Phase 5 fusion reranker over the top 30–50 and the external spectral
libraries for class 1.

**What would change it:** a middle tier that holds np_tune c2 ≥ 0.72 while raising nplib c2e,
or evidence on the LB that class 3 / undocumented compounds are a larger share of the test.

---

## 2026-11-16 — coverage first: the 90M full-PubChem DB becomes the candidate DB

**Decision:** the learned pipeline runs on the full-PubChem DB (90.2M structures, built
2026-11-14 for submission 002 and kept) instead of the 2.84M literature/COCONUT/train DB, and
coverage and prior changes are judged on the new honest condition **c2e** (nplib_holdout), where
a held-out structure stays in the DB only if an external source has it.

**Why:** 47 % of the nplib truths sit in the 2.84M DB only as training structures, which no
hidden-test class-2 compound is; c2 hid this and reported 0.52 where the LB paid 0.24. Under c2e
the full DB scores 0.363 against 0.276 for the small one (gpu3, prior 0.1, no rerank), the
dilution cost being 0.02–0.05. The 0.48 public pipelines all screen a ~106M PubChem tier; their
documentation prior matters because it ranks that tier, which is why ours showed nothing inside
a DB already filtered to documented compounds.

**Consequences:** fingerprints are served from a chunked zstd store (4.4 GB, own Kaggle dataset
casmi26-fp-full); the notebook config carries `"db": "db_full"`; the documentation prior
(PMID, COCONUT, substance/synonym counts, NP-source flags — never spectral-deposit flags) is
re-tuned on the full DB under c2e. The fork-a-leading-notebook route was considered and declined
(CC BY-NC-SA assets, no offline validation, the median is that fork).

**What would change it:** 007 on the LB below 005 (0.243) by more than noise (~0.005).

---

## 2026-11-15 (late) — spectral-deposit flags leak class-1 membership into class-2 validation

**Decision:** features derived from the existence of public spectra (PubChem depositor flags for
MassBank/MoNA/GNPS/NIST, and later any external-library membership) are masked for the held-out
structures under the c2/c3 simulations, and documentation-prior changes are judged only with that
mask on. 006 shipped the unmasked flag on a +0.05 validation gain and lost 0.003 on the LB.

**Why:** our validation structures come from public spectral libraries, so 92–97 % of the
np-split truths carry the flag against a 3 % base rate; removing their spectra (c2) but not the
flag makes the flag a label. The hidden test's class-2 compounds have no public spectra by
definition.

**Consequences:** the spectral flag stays at weight 0 for class 2; external libraries are
ingested for class-1 matching (spectra, not flags). The PMID / COCONUT / substance / synonym
terms are not spectra-derived and remain legitimate, but their sweep (EXPERIMENTS 2026-11-15)
should be re-read with the knowledge that nplib's disagreement was the honest signal.

## 2026-11-15 · Course correction after 003: nplib decides, documentation becomes a feature

**Evidence**
- 003 (learned ranker, prior 0.1): flat on np_holdout (0.534 vs 0.530), +0.3 on nplib c2,
  **+0.058 on the LB** (0.239). The LB followed nplib for the second time.
- The prior weight splits the validation sets: np_holdout c2 0.617 / 0.707 / 0.763 at
  pw 0.05 / 0.1 / 0.2; nplib c2 0.498 / 0.482 / ~0.43. No global weight serves both.
- gpu3 (64 hard negatives, regularised, 40k steps) beats gpu1 by only +0.006 c2 on nplib: the
  ranker is not where the next 0.1 comes from.
- All timsTOF training spectra are drug-like `enveda-180`; np-examples are all in validation.
- Public notebooks at 0.48 gain +0.024–0.037 from a PubChem depositor/documentation prior and
  more from external libraries; forward-model reranking gives them +0.006.

**Decision**
- `nplib_holdout` is the decision split; `np_holdout` is the instrument sanity check; `c2h`
  reported separately. (CLAUDE.md and AGENTS.md updated.)
- Milestone: LB median (0.433) by 30 Nov. Route: PubChem documentation prior → external
  libraries (MassBank, MoNA, GNPS) → Phase 5 fusion with documentation depth as a feature.
  All three approved by the user on 2026-11-15.
- Class 3 and forward-model reranking demoted until the milestone is reached.
- 004 (gpu3, pw 0.05) submitted as a regime test of the prior weight, not as an expected gain.

**What would change it**
- 004 scoring clearly below 003 (test compounds are documented → prior weight back to ≥ 0.1,
  but documentation depth still becomes a feature). **Happened the same day: 004 = 0.223.**
  Amendment: the model term is judged on nplib_holdout, the prior term on np_holdout (which
  predicted the LB direction for both 003 and 004); the documentation prior work goes ahead.
- The documentation prior failing to move nplib c2h by ≥ 0.02.

---

## 2026-11-14 · First GPU model: the learned ranker becomes the main DB-ranking signal

**Evidence**
- A 25k-step contrastive model (6.7M params, 16 hard isomer negatives, RTX 3090, 10 min of
  GPU) ranks the ±10 ppm DB window at nplib c2 **0.484** vs 0.195 for the popularity prior, and
  **0.524 vs 0.098** on doc-poor structures (c2h). On well-documented np_tune compounds the
  model alone loses (c2 0.327 vs 0.698); model + 0.2 × prior gives 0.749, on par with the analog
  ranker (0.744).
- The analog (spectral-neighbour) ranker is now fast enough (0.5 s/query) but adds only about
  4 points over the prior on np_tune and could not yet be measured on the hard splits.

**Decision**
- Phase 4 continues as the main line: the DB window is ranked by model score plus a small prior
  term; the analog vote becomes a fusion feature (Phase 5), not the primary ranker.
- Training runs unattended on RunPod via `scripts/runpod_train.py` (pod terminated in `finally`,
  3 h hard cap, no persistent volume). Next run completes the 40k-step schedule.
- The container has only about 6 GB of usable RAM; evaluations run one at a time.

**What would change it**
- The model failing to beat baseline + prior on np_holdout, or the LB not moving when the
  learned ranker is submitted (submission 003).

---

## 2026-11-14 · After submissions 001 (0.175) and 002 (0.181): add spectral evidence for DB candidates

**Evidence**
- **001**: the baseline with library cosine and a popularity prior over 2.8M structures scored
  **0.175**. Our np_holdout validation predicted about 0.42 to 0.53.
- **002**: identical except for a 90M full-PubChem DB, which raised nplib external coverage from
  53% to 80%. It scored **0.181**, a gain within public-LB noise (about 125 molecules, so one rank
  step on one molecule is about 0.004).
  - **Conclusion:** coverage alone doesn't help while DB candidates are ranked only by
    popularity (in_coconut, then literature count). With 1,500 to 10,000 candidates per mass
    window, an undocumented true compound almost never reaches the top 25.
- **The local `test.parquet` is a copy of `enveda-180` train spectra**, so local runs say nothing
  about accuracy.
- **Our validation is optimistic.** The np splits are famous, heavily measured compounds, so the
  library and literature priors look far better than they are on the hidden test. Public
  notebooks show the same gap (panel about 0.97, LB 0.488). Decisions should weight nplib more.
- **Public notebooks (`meta/public_notebooks_review.md`):**
  - haideptry's standalone pipeline reaches **0.30 to 0.34** with a pool of only 711k (COCONUT ∪
    train). Its edge is spectral evidence for ranking candidates:
    - analog propagation (modified cosine ±200 Da, analog structures vote via sim⁴ × Tanimoto);
    - a learned spectrum→fingerprint model (FPNet);
    - a MetFrag-lite fragment score;
    - all fused by a HistGBDT over about 31 features.
  - The 0.465 base adds a 106M-PubChem documentation prior, ICEBERG/GLACIER and RRF fusion.
  - The 0.47 to 0.49 notebooks are mostly LB-noise overlays on top of that base.

**Decision (user-approved)**
1. **Next: analog propagation.** It uses our own 2.54M-spectrum index and RDKit, with no new
   data. It should help c2 (structural neighbours vote for candidates) and give a foothold on c3.
2. **In parallel: the Phase 4 learned ranker** (contrastive spectrum ↔ fingerprint). The first
   real training run goes on RunPod, budget **about $1 to 3** (1 GPU, 1 to 3 h).
3. **Then a Phase 5 fusion model** (GBDT) over library cosine, analog score, model score,
   prior, ppm error and fragment score. The model reorders ranks 2 to 25 freely, but moves rank 1
   only on strong evidence. That's the lesson from the public notebooks.
4. **Keep the 90M full-PubChem DB.** It costs little (3 ms lookup, 0.48 s/molecule on Kaggle)
   and becomes useful once candidates are ranked by evidence.

**Deferred or needs approval later:** PubChem SID counts (documentation prior), external
spectral libraries built from original sources (GNPS/MassBank/MoNA), LOTUS/PubChemLite,
ICEBERG weights, a de novo generator.

**What would change this:** if analog propagation plus the learned ranker don't move the LB
above about 0.25, re-examine the hidden-test class mix. Class 3 or class 1 molecules with
external-only spectra may dominate, which would shift priority to external libraries and de novo
generation.
