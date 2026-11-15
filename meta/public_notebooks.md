# What the 0.48 public notebooks do (read 2026-11-15)

Pulled with `kaggle kernels pull` into `data/external/public_kernels/` (gitignored; public code,
read only). Summary from a full read of the three top scorers (0.489 heliosli, 0.488 alexchilton,
0.482 romanrozen), prvsiyan's analog-propagation notebook and the host's de novo tutorial.

## One lineage, many overlays

All high scorers embed, byte for byte, dmitriigluzdov's "frozen 0.465 pipeline" (itself a chain of
earlier public notebooks) and differ only in post-processing overlays on its 25-lists. The LB median
of 0.433 is thousands of forks of this lineage. Public-split noise is about ±0.002, and one rank-2→1
move is worth about 0.004 (public split ≈ 125 molecules).

### Frozen core (0.465)

1. **Candidates:** train structures + COCONUT + ChEBI/LIPID MAPS + PubChemLite (385k) in ±10 ppm
   (30 ppm fallback); a separate **105.9M-row PubChem tier** screened by fingerprint nets.
2. **Evidence per candidate:** library cosine vs train (+751 MassBank/MoNA/GNPS spectra, adduct
   shifted), **analog propagation** (±200 Da, 80 analogs, sim³, analog's structure lends Tanimoto
   evidence; also *generates* candidates by modifying analogs), several spectrum→fingerprint nets
   (FPNet A/B/full1, "fold-safe" FPNet), MetFrag-lite fragment matching, mass-error ppm.
3. **Rankers:** LightGBM (depth 6, bagged) per engine; two engines fused by RRF
   (1/(3+r1) + 0.6/(3+r2)).
4. **PubChem popularity prior:** S = z(fp score) + 0.15·pop, pop = ln(1+substances) +
   ln(1+PubMed) **+0.5 if deposited by a spectral library (MassBank/MoNA/NIST)** +1.0 if in
   COCONUT/LOTUS/NPAtlas + 0.5·ln(1+LOTUS refs) + 0.5·ln(1+synonyms). The depositor flag is
   effectively a "has public reference spectra" (class 1) prior: 89.8 % of panel answers vs 2.2 % of
   decoys carry it. PubChem promotion was worth **+0.024 to +0.037** for them.
5. **Forward models:** ICEBERG + GLACIER (ms-pred) simulate spectra for the top ~100; rerank
   *within the same formula* by z(score) + z(ICE) + z(GL); [M+H]+ only; budget ~1.5 h. Worth about
   +0.006.
6. **Slot allocation:** gated PubChem interleave at even slots when no library hit (lib_max <
   0.9); engine-2 leader forced to rank 2; dedup by official IK14; backfill from LOTUS and DreaMS
   mass-matched structures; unprocessed rows get `CCO`.

### Overlays (0.465 → 0.489)

- Neural scorer (sanpier, contrastive spectrum model + fingerprint head trained on competition
  data) in a leader-safe rank fusion: +0.007.
- "Fragment check": a same-formula contender in ranks 2–6 takes rank 1 when fragment score,
  CE-pair votes, neural margin and cosine all agree: +0.005.
- Doc prior + dedup + dual neural ensemble + **mass prior** (penalty beyond 3 ppm from a −1.5 ppm
  timsTOF centre, full at 8 ppm): ≈ +0.005.
- **External-library rank-1 overlay:** CC0 measured MS/MS (MassBank etc.) within 10 ppm, sqrt-cosine
  ≥ 0.80, ≥ 4 peaks → rank 1 unless lib_max ≥ 0.90: ≈ +0.004 to +0.006.
- Test-set network (link test molecules by modified cosine, boost candidates similar to
  neighbours' top-5; transductive): +0.001.
- 0.489 only: two *private* datasets (an isomer reranker and a SAFE-GPT de novo generator);
  without them it degrades to 0.477.
- Things that *hurt* them: replacing the lineage's model with their own retrained one (0.460),
  seven retrained FPNets, two isomer rerankers (−0.02, −0.058), heavier GLACIER weight (−0.02).

## Caveats / smells

- `train.parquet` inchikey14 is read at inference to freeze training-set candidates (a class-1
  share prior). Test-ID md5 detects the visible test and runs only 12 molecules in commit, so public
  outputs are unverifiable.
- Licences: popularity prior "Other"; reproduction assets CC BY-NC-SA 4.0 (not MIT-compatible);
  FPNets trained on competition data (CC BY-NC). Anything we take must be rebuilt from the public
  primary sources, not copied.

## Host tutorial, analog propagation

- Tutorial: transformer encoder over peaks → decoder over BPE SMILES, 25 samples per spectrum at
  T=1, dedup by IK14, rank by log-prob. A de novo baseline, not a ranker.
- Analog propagation: a reference spectrum within ±200 Da that matches under a constant mass shift
  lends its structure as evidence (Tanimoto to candidates) and as a seed for generated analogs.

## What this means for us (0.239)

Ranked by expected gain per effort, all consistent with our validation findings:

1. **PubChem popularity prior with the spectral-library depositor flag** and PubMed/substance
   counts over a large PubChem tier. Our 002 (90M DB, lexicographic prior) gained +0.006 because the
   prior was weak; theirs gained +0.03 with a good one. Primary sources are public (PubChem
   CID→SID→source, CID→PMID). Backlog item "PubChem SID counts"; **needs approval**.
2. **External spectral libraries** (MassBank CC BY, MoNA CC BY 4.0, GNPS CC0) as extra class-1
   references and for analog propagation. **Needs approval.**
3. **Phase 5 fusion** (LightGBM) over library cosine, analog vote, model score, prior, ppm, and a
   MetFrag-lite fragment-explanation score; slot gating on lib_max.
4. **Forward-model rerank within formula** (ICEBERG/GLACIER, MIT) of the top ~50. Phase 6.
   **Needs approval.**
5. Mass prior centred at −1.5 ppm with a soft penalty: cheap, we already measured the +1.9 ppm
   physical median.
