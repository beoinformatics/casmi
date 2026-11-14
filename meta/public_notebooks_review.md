# Public Kaggle notebooks: review (2026-11-14)

The notebooks were pulled read-only into `data/external/notebooks/<owner>__<slug>/` with
`kaggle kernels pull -m`. None of their code was run; cells were read with `json.load`, and the
embedded module bundle (`MODULES[...]`, `FROZEN_B64`) was parsed with `ast`/base64. "Cell N"
below is the 0-based cell index in that notebook's `.ipynb`.

Besides the 8 notebooks in the brief, I pulled three more from the score-sorted list:
`heliosli/casmi26-0-489` (the best public claim), `zz3t3rn41/casmi26-peaks-to-structures-v2` and
`ozertuu/0-500-casmi26-dual-neural-physical-isomer` (titled "0.500+", but its text says
"verified 0.487"; the "0.500+" is a target).

## TL;DR

- **Nearly every notebook in the 0.47–0.49 band is the same pipeline.** It is a frozen copy of
  dmitriigluzdov's 0.465 notebook, which is itself built on canqiang's E006 and Ahmed Berat
  Özer's engines. That copy is embedded as base64 and SHA-checked. On top of it sit 5–10
  fail-safe "overlay" cells that reorder the 25-slot lists. The gain from 0.465 to 0.489 comes
  from about 8 overlays worth +0.001 to +0.006 each. The public LB has about 125 molecules, so
  one molecule moving from rank 2 to rank 1 is worth about 0.004, and most of these deltas are
  within noise.
- **The core value is in the base, not the overlays:**
  - learned spectrum→fingerprint nets (FPNet) and LightGBM rankers over many evidence
    features;
  - analog propagation;
  - a 106M-structure PubChem channel with a documentation prior;
  - ICEBERG/GLACIER forward models and a MetFrag-lite fragment score;
  - reciprocal-rank fusion (RRF) of 2–3 engines.
- **Their offline panels mispredict the LB badly.** Panel MRR is about 0.97 while the LB is
  0.488 (alexchilton cell 1), because their panel is `enveda-np-examples` and most models were
  trained on it. Our `np_holdout` (blend 0.530) has the same weakness: a heavily measured,
  well-documented chemistry. **The test is much harder than np-examples.**
- **Licences:** most of the stack is CC BY-NC-SA 4.0, "other" or "unknown", plus verbatim copies
  of others' code. We can't fork it into an MIT-releasable solution. Only the ideas are reusable.

## Summary table

| Notebook | Claimed LB | Key idea | Learned model? | Class-3 approach |
|---|---:|---|:-:|---|
| heliosli/casmi26-0-489 | 0.489 (title) | busyaprime 0.477 base + RR3 isomer reranker + **FRIGID de novo** (SAFE-GPT) inserted at rank 2 | y (+ 2 private datasets) | FRIGID generation with a formula filter, rank 2 if fp-sim ≥ 0.7 |
| alexchilton/…-peaks-to-structures-network | 0.488 | Full overlay stack + external-library rank-1 promotion + within-test molecular network | y | analog generation in the base engine only |
| zz3t3rn41/…-peaks-to-structures-v2 | 0.488 (PB in text) | Same as alex + a third external library (extlib2, 490k) + library-weighted network | y | same |
| heliosli/casmi26-0-486 | 0.486 | 0.477 base + RR3 same-formula reranker (GNN + transformer) | y (private dataset) | same |
| prvsiyan/analog-propagation-… | 0.487 (v47); 0.486 with FRNet | Today a fork of alex's 0.487; originally the analog-propagation author | y | analog propagation (±200 Da) |
| ozertuu/0-500-…-physical-isomer | 0.487 (text) | alex stack with `V8='BOTH'` and a 3-tier extlib promotion | y | same |
| romanrozen/0-482-… | 0.482 (title); alex measured 0.481 | Gold Apex V22 + timsTOF **mass prior** + LightGBM isomer reranker (RR8) | y | same |
| busyaprime/lb-0-477-… | 0.477 | Spectral Parallax: neural RRF 0.25/0.75 + fragment-check leader moves only | y | same |
| dmitriigluzdov/casmi-26-from-spectra-to-structures | 0.455 (v55); later 0.465 is the frozen base | **The base pipeline** (E006): 3 engines, FPNet, LightGBM, PubChem 106M, ICEBERG/GLACIER, RRF | y | main engine "generates" by modifying spectral analogues; DreaMS mass fill |
| haideptry/…-fast-spectral-cosine-baseline | 0.300–0.336 (text) | Standalone 4-channel retrieval + HistGBDT (an older prvsiyan-style pipeline) | y | analog propagation only |
| inversion/casmi-denovo-tutorial-notebook | none (organiser tutorial) | Transformer encoder–decoder, spectrum → BPE SMILES, 1 epoch | y | pure de novo (sampling 25) |

## Lineage

```
canqiang E006 (0.440)  ← Ahmed Berat Özer v4n/v4b engines, FPNet; prvsiyan analog propagation; ICEBERG/GLACIER
  └ dmitriigluzdov "From Spectra to Structures" (0.455 → 0.465 = the FROZEN_B64 base everywhere)
      └ sanpier/Saner Turhaner 0.466: neural scorer (casmi-spectrum-model-v1) RRF on the frozen lists
          └ romanrozen 0.468: leader-safe consensus.py + outsiders.py (w_top 0.25 / w_mid 0.50)
              └ alexchilton 0.472 (w_mid 0.75) + romantamrazov "Spectral Parallax" fragment check (0.472)
                  └ busyaprime 0.477: merge of the two, keeping only the fragment check's leader moves
                      ├ heliosli 0.486 (RR3) → heliosli 0.489 (+FRIGID)
                      └ bgunshui 0.480 (dual neural z-blend) → zz3t3rn41 Gold Apex V22 (doc/NP priors, LOTUS fill)
                          → popwenman/romanrozen v9 0.481 (mass prior) → ozertuu 0.482–0.484 (extlib overlay)
                          → guhongbin/rogersjohnson 0.487 → analyticaobscura/alexchilton 0.488 (N-1c network)
                          → prvsiyan v47 0.487, zz3t3rn41 v55 0.488
haideptry: an independent, older line (prvsiyan-style 4-channel + GBDT). inversion: the organisers' tutorial.
```

The "hundreds at 0.48–0.49" on the LB are almost certainly forks of the alex/zz3t3rn41 stack.
The kernel list shows many zero-vote copies, such as `rogersjohnson/casmi26-w1-alex0488-network`
and `knightfork/...alex-chilton-0-488`. alexchilton cell 0 notes that **the same code varies by
about ±0.002 between reruns**, because optional stages are skipped when time guards trip.

## Per-notebook notes

### dmitriigluzdov — the base pipeline (cells 70, 99–121, 126–127)

**Candidates:**
- Main pool: 710,701 structures (train ∪ COCONUT).
- PubChem tier: **105,875,489** structures, mass-sorted.
- Second engine: train, COCONUT, 98k ChEBI/LIPID MAPS and 386k PubChemLite.
- Fill: mass-matched DreaMS structures.

**Retrieval:** ±10 ppm on the median neutral mass over the molecule's spectra, widening to
±30 ppm when the window is empty. It uses only the most common adduct (`ad = max(adducts,
key=adducts.count)` in the frozen config).

**Main engine:**
- FPNet "full1" predicts substructure fingerprints from up to 16 spectra plus metadata.
- 4 LightGBM boosters combine fingerprint agreement, measured-spectrum similarity, fragment
  matches and analog relations.
- It also emits *generated* candidates, i.e. modified spectral analogues.
- The top 60 are reordered by `z(ranker) + 0.15·pop`, where
  `pop = ln(1+SID) + ln(1+PMID)`.

**PubChem channel:**
- A 5,000-row fingerprint shortlist (FPNet A+B plus a fold-safe checkpoint) is ranked by
  `z(fp) + 0.15·pop_PC`, where
  `pop_PC = pop + 0.5·I_spectral_depositor + 1.0·I_NP + 0.5·ln(1+LOTUS refs)`.
- Proposals are inserted only when library similarity is below 0.9, at slots 2/4/6/8/10 or
  4/8/…/20 depending on the fingerprint margin Δ.
- A proposal is promoted to rank 1 if Δ > 150, or if score > 6 and pop_PC ≥ 5.
- On their panel, adding the documentation prior took top-1 from 40% to 93% (cell 80). That
  panel is well-documented NPs, so the number is inflated.

**Second engine:** two LightGBM rankers, depth 6, with 8 + 4 bagged models, over library
match, analog propagation, fingerprint and fragment features. It returns up to 40 structures.

**Fusion and final order:**
- Fusion: `1/(3+r_main) + 0.6/(3+r_second)` after collapsing by metric identity.
- The top 40 are then reordered within each formula, by GLACIER where it has scores
  (`[M+H]+` only), else ICEBERG, else MetFrag-lite. MetFrag-lite counts 1–2 bond cleavages
  with H-shifts; a peak explained only by a 2-cleavage fragment counts 0.6. The sort key is
  `z(fused) + 0.5·z(frag)`.
- The second engine's leader is then forced to rank 2.

**Version history (cell 126):** each component's LB gain is listed. The forward models
contributed about +0.007 to +0.016, RRF with the second engine +0.015, and the rank-2 insert
+0.002.

**Negative results (cell 125):** each of these lowered or failed to raise the LB:
- stepped-CE GLACIER;
- MSEntropy centroiding;
- per-adduct spectra in the second engine (−0.016);
- JESTR fusion (−0.022);
- CFM-ID 4 LOTUS spectra (−0.018 at weight 1).

**Runtime:** "hours". One public timing of an earlier E007 version is about 2 h 40 min on T4.

**Licences:** the models collection is CC BY-NC-SA 4.0. The fold-safe FPNet is under the
competition's NC terms (its scripts are Apache-2.0).

### sanpier neural scorer (embedded `neural_scores.py`, `ranking.py`; used by every descendant)

- `SpectrumCandidateModel` has `encode_spectra(peaks, lengths, meta, adduct) → (Z, P)` and
  `encode_molecules(fp) → M`.
- The score is `cos(Z, M)/T + w·(P·F)/bits`, averaged over **every** query spectrum, with no
  merging. This is a CLIP model with an auxiliary fingerprint head, the same design as our
  Phase 4 v1.
- Dataset `sanpier/casmi-spectrum-model-v1` is **Apache-2.0**. Its training data isn't stated;
  presumably it was trained on the competition train set.
- How the scorer is used:
  - It only reorders the frozen lists (`consensus.py`).
  - The rank-1 weight is kept low (`w_top` 0.25) and ranks 2–25 get `w_mid` 0.75.
  - Letting it move rank 1 more freely loses heavily: weight 0.50 → 0.448 and 1.00 → 0.359
    (busyaprime/heliosli concl. 6/12).

### busyaprime 0.477 (= heliosli 0.489 cells 0–22)

- Spectral Parallax (romantamrazov) with a merge cell (cell 15): rank 1 comes from the
  fragment check's leader move on the V2 order, and ranks 2–25 come from the 0.75 order.
- 13 submissions document the ablations (cell 18). The useful ones:
  - long-trained neural model: −0.019;
  - NX isomer reranker: −0.058.

### alexchilton 0.488 (cells 0–1, 5, 20–25)

The overlays on top of the 0.477 base:

- **Documentation/NP prior on ranks 2–25** (cell 21):
  - score `1/(3+b) + 0.75/(3+n) + 0.12·pop/20 + 0.12·I_spectral (only if lib ≥ 0.78) + 0.12·I_NP`;
  - backed by `pool_popularity.csv`;
  - in-pool IK14 dedup;
  - fill from outsiders, then from LOTUS within ±15 ppm.
- **timsTOF mass prior** (cell 20), described under the romanrozen section below. On the LB it
  scored +0.000 (cell 1).
- **External-library rank-1 overlay** (cell 25). This is the **largest single overlay gain:
  0.478 → 0.484 at TAU 0.80**. The matching rule:
  - libraries: takumuhata extlib (GNPS + MassBank + MoNA, about 324k, CC0 label) and MassBank
    harmonized (139k, CC BY-NC-SA, `is_casmi_subset` rows dropped);
  - precursor within 10 ppm + 0.002 Da;
  - greedy sqrt-cosine, tol 0.015, at least 4 matched peaks;
  - cosine ≥ 0.80 promotes to rank 1, unless the pipeline's own library max is already ≥ 0.90.

  **This means part of the test has public reference spectra that are not in `train.parquet`.**
- **N-1c within-test molecular network** (cell 24):
  - test molecules are linked by modified cosine ≥ 0.6 with ≥ 6 peaks;
  - each candidate gains `w⁴·Tanimoto` to the neighbours' top-5;
  - the new order is `z(−log rank) + 0.25·z(N)`.

  Result: +0.001 on the LB, −0.003 offline.
- **Negative results** (cell 1): a retrained FPNet that was **26.5% better offline on
  Tanimoto lost on all 7 LB swaps** (−0.013 to −0.038). Offline metrics often mispredict the
  board.

### romanrozen 0.482 / v9 (cells 0, 18–22)

- **Mass prior:** on the 250 enveda NPs, the true exact mass sits at **−1.5 ppm**
  ((exact − neutral)/neutral, median). 93% are within ±3 ppm and 98% within ±5 ppm. Because of
  the sign convention, this matches our +1.9 ppm finding.
- The rule:
  - ranks 2–25 lose up to 0.15 beyond 3 ppm from the centre, with the full penalty at 8 ppm;
  - a leader more than 5 ppm off is swapped with a top-3 candidate that is within 3 ppm.
- **RR8:** LightGBM lambdarank on 102 spectrum↔structure features (explained intensity from
  0/1/2-bond pieces, cleavage cost, ppm, neutral losses such as sugars, acids and methoxy, and
  the MetFrag-lite scores).
  - Offline, out-of-fold, among same-formula isomers: 0.728 vs 0.691 for MetFrag-lite.
  - On the LB: **−0.020** (`'RR'`/`'BOTH'` → 0.460/0.461).

### heliosli 0.486 / 0.489 (0.489 cells 11, 23–25)

- **RR3** (cell 24): a same-formula reranker. It scores peaks matched to 1–2-cut fragments with
  a graph network plus a transformer.
  - The model scores training structures about 0.34 SD lower than the rest of their list. To
    compensate, training structures keep their slots and only the others are reordered.
  - Skipped when lib ≥ 0.9.
  - It is gated by a self-test.
- **FRIGID + E1** (cells 11, 25): de novo generation from a predicted fingerprint with a
  formula filter.
  - The formula comes from the rank-1 candidate.
  - It uses a SAFE-GPT backbone (`datamol-io/safe-gpt`) and runs on the **second T4** in the
    background until 8.2 h.
  - FRIGID's first candidate goes to rank 2 if its fp-sim to the predicted fingerprint is
    ≥ 0.7 and it has ≤ 30 heavy atoms. Rank 1 is never touched.
  - This is the only real class-3 generator in the set. Both of its datasets are **private**
    (empty strings in `dataset_sources`), so it isn't reproducible.
- **Identity bug:** the FRIGID merge keys on the raw `MolToInchiKey[:14]`, without tautomer
  canonicalisation or stereo stripping.

### zz3t3rn41 v2 / ozertuu "0.500+" (zz cells 0, 23–24; oz cells 4, 23)

- Same stack as alex, plus:
  - a third library, `nakhun/casmi26-extlib2` (490k: GNPS2, NIH NP, TargetMol, MCE; licence
    "other");
  - an adduct-aware neutral-mass match with an 11-adduct table and an ExactMolWt sanity gate at
    15 ppm;
  - promotion tiers: cosine ≥ 0.80 → rank 1; 0.72–0.80 → insert at rank 2; 0.65–0.72 → move an
    in-pool candidate to rank 2.
- The "0.504" in the title is a target; the measured scores are 0.487 and 0.488.

### prvsiyan (cells 0–4, 22)

- The original analog-propagation author. Analog propagation means a reference within ±200 Da
  lends its structure when the peaks match under a constant mass shift, weighted by
  `sim⁴ × Tanimoto`.
- Since 10 Nov the notebook just runs alex's 0.487 code.
- **FRNet** (agentili, a GNN plus a transformer fragment reranker on ranks 2–25):
  - offline, on held-out pools: +0.012 to +0.014;
  - on the LB: **−0.001**.
  - prvsiyan's explanation: ranks 2–25 already carry fragment evidence.
- prvsiyan's own datasets are CC BY-NC-SA 4.0.

### haideptry (cells 0–7)

A self-contained pipeline, useful because it is readable:
- 4 channels:
  - library search with entropy-weighted similarity at ±8.5 ppm;
  - analog propagation (±200 Da, top 100 analogs, sim⁴);
  - MetFrag-lite;
  - FPNet with 6,930 selected bits from Morgan2/3 4096, RDKit-path 2048 and MACCS.
- 31 features feed a HistGBDT (depth 6, 500 iterations, 2 class priors × 4 seeds).
- Pool: 711k (COCONUT 462k ∪ train).
- Their tuning notes: ±8.5 ppm beat ±10 by +0.003 on c2; `sim^4` beat `sim^1` by +0.027;
  ChEBI/LIPID MAPS diluted results; linear intensity with entropy weighting beat sqrt.
- Claimed LB 0.300–0.336. It predates the PubChem prior and the forward models.

### inversion — organisers' de novo tutorial

- Encoder: a peak transformer with sinusoidal m/z embeddings (Voronov et al.), max 128 peaks
  with the precursor prepended.
- Decoder: a transformer over BPE SMILES (vocab 512) with softcapped logits, sampling 25
  candidates.
- Built with PyTorch Lightning and trained for 1 epoch in the notebook.
- No LB score. It is a format and plumbing reference, not competitive.

## What they do that we don't (ranked by likely LB impact)

1. **Learned spectrum↔structure scoring of DB candidates (class 2).**
   - Notebooks: dmitriigluzdov cell 70 (FPNet + LightGBM), haideptry cells 1–7 (a readable
     version), sanpier `neural_scores.py` (alex cell 12 `MODULES`).
   - Our c2 ranking is only `in_coconut`, then `n_pmid`. This is the Phase 4 plan and the
     biggest lever.
   - Their lesson: use the model to **reorder ranks 2–25 freely**, but move rank 1 only on
     strong evidence.
2. **Large PubChem coverage with a documentation prior.**
   - They query 106M PubChem structures through a fingerprint shortlist and rank by
     `ln(1+SID) + ln(1+PMID)`, plus an NP-membership bonus and `ln(1+LOTUS refs)`
     (dmitriigluzdov cell 70; alex cell 21).
   - We have only the 2.59M PMID subset and no SID count. The PubChem tier is in `BACKLOG.md`.
   - The SID count and the "spectral-library depositor" flag are cheap extra prior features
     from PubChem Extras.
3. **External spectral libraries for class 1** (alex cell 25; zz3t3rn41 cell 24).
   - Promoting a match against GNPS/MassBank/MoNA spectra not in train to rank 1 gave +0.006
     on the LB.
   - **Ask:** check how much of `takumuhata/casmi26-extlib` (CC0 label) is already in our
     `train.parquet` `ingest_lib`s. The MassBank harmonized set is CC BY-NC-SA. extlib2's
     licence is "other".
4. **Analog propagation (class 2 and 3).**
   - Mass-shifted (modified) cosine against the library within ±200 Da; the analog's structure
     votes for candidates via `sim⁴ × Tanimoto` (haideptry `analog_sim`, cell 6; CFG
     `SIM_POWER`).
   - It needs no external data, and our 2.54M-spectrum index already supports it.
5. **Fragment and forward-model evidence within formula groups.**
   - MetFrag-lite: 1–2 bond cleavages, H-shifts, 0.6 weight for 2-cut peaks; sort key
     `z(fused) + 0.5·z(frag)` (dmitriigluzdov cell 70; haideptry cell 6).
   - ICEBERG/GLACIER (MIT, from coleygroup/ms-pred) gave +0.007 to +0.016 for them.
   - MetFrag-lite needs no external data. ICEBERG weights would need approval.
6. **Fill all 25 slots with distinct metric identities.**
   - Their order of sources: overflow, then other engines, then LOTUS/DreaMS within the mass
     window (alex cell 21, steps 2–2c).
   - **We output as few as 5 guesses.** Filling is free MRR.
7. **Multi-engine RRF fusion with offset 3, and a leader-safe merge.**
   - `1/(3+r_a) + w/(3+r_b)`; rank 1 changes only when sources agree (`consensus.py`;
     dmitriigluzdov cell 112).
   - Useful once we have both a library score and a model score (Phase 5).
8. **Mass-accuracy prior.**
   - Centre −1.5 ppm, free band 3 ppm, penalty up to 0.15 at 8 ppm (alex cells 5 and 20). The
     LB gain was about 0 for them, but our ranking ignores ppm entirely, so it is a cheap
     feature.
   - Their adduct table **misses** `[M-H2O+H]+`, `[M-2H2O+H]+` and `[M-H2O-H]-`, which ours
     handles.
9. **Within-test molecular networking** (alex cell 24): +0.001. Low priority.
10. **De novo / class 3.**
    - heliosli FRIGID at rank 2 (0.489 cell 25). The weights are private; SAFE-GPT itself is
      Apache-2.0.
    - The main engine's "generated" analog modifications.
    - Nobody publicly shows a measurable class-3 gain. AGENTS.md Phase 6 (biotransformation
      enumeration) is still the cheapest option.

## What we do that they don't

- **Metric-exact identity everywhere.** Our identity strips stereo before tautomer
  canonicalisation. Several of their overlays use
  `MolToInchiKey(TautomerEnumerator.Canonicalize(m))[:14]` without `RemoveStereochemistry`
  (zz3t3rn41 cell 24, ozertuu cell 23), or raw InChIKey (heliosli FRIGID merge). That causes
  occasional duplicate slots or missed matches.
- **Leak-free, class-simulated validation.**
  - Their panels reuse `enveda-np-examples`, which full1 and others were trained on (dmitriigluzdov
    cell 85: full1 reaches 89% top-1 on the panel because of training exposure).
  - Their offline wins routinely fail on the LB.
  - Our splits are by IK14, with sim-c1/c2/c3, plus nplib and e180 checks.
  - Even so, our np split is optimistic in the same way, so we should weight nplib more.
- **The full 2.54M-spectrum library with an electron-correct 10-adduct table** and junk-label
  awareness. Their main pool is 711k structures, and the frozen base uses only the most common
  adduct per molecule.
- **Speed:** 0.15 s per molecule, about 70 s for a full run, against hours with stages skipped
  by time guards. This leaves the budget for a learned model, forward models and an ensemble.
- **Clean licensing:** a CC0 COCONUT, PubChem and own-code stack that can be released under
  MIT. Theirs can't.

## Recommended next steps for us

1. **Free wins, no approval needed:**
   - Fill to 25 distinct metric identities. Order: more DB window candidates by prior, then a
     wider window, then analog-propagated structures.
   - Add a ppm-error feature centred at our measured offset.
   - Measure on np_tune and nplib.
2. **Analog propagation and MetFrag-lite as ranking features**, using our own implementation
   over our library index. Only train data and RDKit are needed.
3. **Phase 4 learned ranker.** The sanpier design (CLIP + fp head, mean over all spectra)
   matches `meta/phase4_plan.md`. Then a GBDT (Phase 5) over the model score, library cosine,
   analog score, frag score, ppm, `pop` and NP flags.
   - Rank-1 conservatism and per-molecule z-scores are cheap protections.
   - Their evidence says to trust our split, not panel MRR.
4. **Ask the user first** (new external data or models; licence checks):
   - (a) PubChem **SID counts** and depositor flags from PubChem FTP. These are probably fine,
     since we already use PubChem, but they are a new file. Also decide on the PubChem tier
     from `BACKLOG.md`: their 106M channel suggests that breadth plus a strong prior pays off.
   - (b) **External spectral libraries:** MassBank (CC BY), MoNA (mixed CC BY/CC0), GNPS
     (mostly CC0). Build our own from the original sources rather than using the Kaggle
     repacks (CC BY-NC-SA and "other"). First quantify the overlap with train's `ingest_lib`.
   - (c) **LOTUS** frozen export (CC0, Zenodo 19360665) and PubChemLite (CC0) as candidates or
     NP priors. NPAtlas is CC BY-NC, so avoid it for MIT.
   - (d) **ICEBERG/GLACIER** (ms-pred, MIT code). Weights trained on NIST would be a licence
     problem; check which data they used.
   - (e) A SAFE-GPT/FRIGID-style generator (Apache-2.0) for class 3. Only if time allows.
5. **Don't fork their notebooks.** The assets are NC/SA or unknown, and the code is unlicensed
   or copied. The prize requires MIT.
