# AGENTS.md — Enveda CASMI 2026 (Kaggle)

Guide for coding agents working on our entry to
[Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra).
Read this file fully before starting any task. Work phase by phase; do not start a phase before the
previous phase's exit criteria are met unless the task explicitly says so.

---

## 1. The problem in one paragraph

Given one or more LC-MS/MS spectra of an unknown molecule (same `molecule_id`, different collision
energies and/or adducts), output up to **25 SMILES ranked best-first**. Scoring is **MRR@25**,
where a guess counts as correct if its **InChIKey14** (first block, after RDKit tautomer
canonicalisation, RDKit **2026.03.3**) matches the answer. Stereochemistry and tautomers don't
matter; only 2D connectivity does. Test molecules fall into three hidden classes:

| Class | Meaning | Main route |
|---|---|---|
| 1 | Has public reference spectra | Spectral similarity against the library |
| 2 | In PubChem/COCONUT, no public spectra | Candidate retrieval by mass, then ranking |
| 3 | Not in PubChem | De novo or analog generation, then ranking |

Test set: ~1,500 spectra / ~400 molecules, all Bruker timsTOF, 10 adducts, mass 157–1,159 Da,
natural-product-like chemistry.

## 2. Hard constraints (never violate)

- **Runtime:** the inference notebook takes ≤ 9 h (CPU or GPU) and has **no internet**. Everything
  it needs (weights, candidate DB, wheels) must be attached as a Kaggle Dataset or Model.
- **Output:** `submission.csv` in the format of `sample_submission.csv`.
- **Data security:** the competition data is CC BY-NC 4.0 and for registered participants only.
  Never commit it, upload it anywhere public, or copy it to shared locations. `data/` is gitignored.
- **External data/models:** only freely and publicly available ones (PubChem, COCONUT, GNPS,
  MassIVE/GeMS, DreaMS, MIST, matchms …). Prefer permissive licenses, because winning code must be
  released under MIT. Don't add SIRIUS/CSI:FingerID to the final pipeline without explicit approval
  (licensing).
- **Metric parity:** every evaluation uses our reimplementation of the official metric
  (`casmi/metric.py`), pinned to RDKit 2026.03.3 and checked against the official metric notebook.
- **Inference hardware:** assume P100 / T4 (16 GB, no bf16). Inference must run in fp16 or fp32.

## 3. Repository layout

```
casmi-2026/
  AGENTS.md            this file
  EXPERIMENTS.md       append-only experiment log (date, phase, change, val scores per class)
  pyproject.toml       pinned deps; mirror Kaggle image versions
  data/                (gitignored) raw competition data + external downloads
  artifacts/           (gitignored) built DBs, embeddings, checkpoints
  casmi/
    io.py              parquet loading, spectrum preprocessing
    chem.py            adduct table, neutral mass, formula utils, InChIKey14
    metric.py          MRR@25, identical to the official metric
    splits.py          validation splits simulating classes 1/2/3
    candidates/        spectral-library search, DB retrieval, analog generation
    models/            encoders, contrastive ranker, (optional) forward model
    pipeline.py        end-to-end: test.parquet → submission.csv
  scripts/             build_db.py, train_*.py, evaluate.py, package_kaggle.py
  kaggle/
    inference.ipynb    thin notebook: attaches artifacts, calls casmi.pipeline
```

## 4. Phases

Dates are targets. Entry and team-merger deadline: **7 Dec 2026**. Final submission: **14 Dec 2026**
(confirm on the Timeline tab).

### Status and course corrections (2026-11-15)

Phases 0–3 are done (first LB score 14 Nov, learned ranker submitted 15 Nov, a week early).
Public LB 0.239 vs a median of 0.433 and a top of 0.549. **Milestone: reach the LB median by
30 Nov.** What the first four submissions changed about the plan below:

- **Two splits, two jobs.** The *model* term is judged on `nplib_holdout` (003: flat on
  np_holdout, +0.3 nplib c2, +0.058 LB). The *prior* term is judged on `np_holdout` (004:
  prior weight 0.1 → 0.05 was +0.016 on nplib, −0.045 on np_holdout, **−0.016 on the LB**). The
  hidden test's class-2 compounds are documented structures, so the documentation prior stays
  at weight ≥ 0.1 and gets richer (depositor flags, substance and synonym counts), and no change
  ships unless it holds on both splits. Report `c2h` (doc-poor) subsets separately.
  **Leak rule (006, 15 Nov):** our validation structures come from public spectral libraries, so
  any feature that encodes "has public spectra" (PubChem spectral-depositor flags, external-library
  membership) identifies the held-out truth under c2/c3 (92–97 % of np truths carry the flag vs
  3 % of the DB). The evaluator masks those flags for held-out structures; a +0.05 validation gain
  from the unmasked flag was −0.003 on the LB. Such features belong to class-1 matching, never
  to the class-2 prior.
- **Instrument match and chemistry match pull apart.** Every timsTOF training spectrum is
  `enveda-180` (drug-like); all `enveda-np-examples` structures sit in the validation splits.
  "Upweight timsTOF" therefore means "upweight drug-like chemistry". Fine-tuning on `np_tune`
  is allowed as long as `np_holdout` stays untouched and is reported as such.
- **The biggest known lever is a documentation prior, not a bigger model.** Public notebooks at
  0.48 gain more from PubChem depositor metadata (spectral-library depositor flag, PMID counts)
  and from external spectral libraries than from any ranker change. These are **approved**
  (2026-11-15): PubChem bulk metadata (public domain), MassBank (CC BY), MoNA (CC BY 4.0),
  GNPS (CC0). Rebuild from the primary sources; copy nothing from other competitors' notebooks.
- **Class 3 and forward-model reranking are demoted** until the fusion layer exists: class 3 is
  near zero everywhere and a small share of the test; ICEBERG-style reranking gave the public
  notebooks +0.006.
- Candidate windows are **±10 ppm** (Phase 2 said ±5), and timsTOF precursors sit at about
  +1.9 ppm, so windows should be centred, not symmetric about the stated mass.
- Tooling: evaluation of torch models runs single-worker (forked workers deadlock); remote jobs
  pull checkpoints continuously and decide from poll output, never from exit status.

### Phase 0 — Setup (14–16 Nov)
- Accept the rules and form the team (≤ 5, all registered) before anyone submits much (merger cap).
- Download the data via the Kaggle CLI into `data/`.
- Build the dev environment from the Kaggle GPU Docker image; pin RDKit 2026.03.3.
- Implement `chem.py`: an adduct → neutral-mass function for the 10 test adducts.
- Implement `metric.py`.

**Exit:** (a) neutral masses computed from `precursor_mz` + `adduct` reproduce train
`precursor_error_ppm` within rounding on a random 10k sample; (b) `metric.py` gives the same scores
as the official notebook on synthetic submissions.

Reference adduct offsets (verify against the train data; don't trust blindly):
`[M+H]+ +1.007276`, `[M+NH4]+ +18.033823`, `[M+Na]+ +22.989218`, `[M+K]+ +38.963158`,
`[M-H2O+H]+ −17.003289`, `[M-2H2O+H]+ −35.013854`, `[M-H]- −1.007276`,
`[M-H2O-H]- −19.017841`, `[M+CH2O2-H]- +44.998203`, `[M+Cl]- +34.969402`
(ion m/z = M + offset, z = 1).

### Phase 1 — Data understanding & validation harness (15–19 Nov)
- EDA per `ingest_lib`: instruments, collision-energy units, peak counts, `precursor_error_ppm`
  distribution (it signals label quality), adduct coverage.
- Define preprocessing (intensity floor, peaks > precursor + 2 Da removed, top-N peaks, sqrt
  intensity) as config, not hard-coded.
- `splits.py`: **split by InChIKey14, never by spectrum**, because compounds recur across libraries.
  Build a validation set from `enveda-np-examples` (timsTOF, same pipeline as test) plus a held-out
  set of natural-product-like structures, and score each under three simulated conditions:
  - *sim-class-1:* other spectra of the structure stay in the reference library;
  - *sim-class-2:* all spectra of the structure are removed from library and training, but the
    structure stays in the candidate DB;
  - *sim-class-3:* also removed from the candidate DB.
- `evaluate.py` reports MRR@25 per simulated class and a blended score (equal weights by default).

**Exit:** `evaluate.py` runs end-to-end on a trivial predictor, and leakage checks pass (no
validation InChIKey14 appears in any training split).

### Phase 2 — Candidate database (17–24 Nov, in parallel with Phase 3)
- Download PubChem (CID, SMILES) and COCONUT. Standardise with RDKit, compute InChIKey14, monoisotopic
  mass and formula, plus a `source` flag (coconut / pubchem / both) and an NP-likeness score.
- Filter to mass 140–1,200 Da and plausible elements (C, H, N, O, P, S, halogens); deduplicate by
  InChIKey14.
- Store as mass-sorted Parquet/Arrow with a binary-search lookup `query(mass, ppm) → candidates`.
- Add every training structure to the DB as well (a class-1 safety net).

**Exit:** for the validation structures, recall of the correct InChIKey14 within ±5 ppm is
≈100 % for sim-class-1/2. Report the candidate-count distribution (median, p95). The DB fits within
Kaggle dataset limits, and a lookup takes < 50 ms.

### Phase 3 — Baseline & first submission (18–23 Nov)
- Candidate sources: (a) spectral nearest neighbours from train (cosine / modified cosine via
  matchms or our own vectorised implementation); (b) DB candidates in the mass window.
- Ranking: spectral similarity for library hits, then DB candidates ordered by NP-likeness /
  COCONUT-first. Aggregate across a molecule's spectra (max or mean of scores per candidate).
- Package everything (`scripts/package_kaggle.py`) and submit through `kaggle/inference.ipynb`.

**Exit:** a successful Kaggle submission with a recorded leaderboard score, and inference time
measured with ≥ 3× headroom. **This proves the plumbing works and is mandatory before Phase 4.**

### Phase 4 — Learned ranker (22 Nov – 5 Dec) ← main work
- Spectrum encoder: transformer over peaks (m/z with Fourier features, sqrt-intensity), conditioned
  on adduct, ionisation mode, collision energy (`collision_energy_ev`), precursor mass and
  instrument family. Try initialising from DreaMS weights.
- Molecule encoder: Morgan / multi-fingerprint MLP first; a GNN only if time allows.
- Objective: contrastive (InfoNCE) with **hard negatives = isomers from the candidate DB with the
  same formula or mass**; optionally an auxiliary spectrum → fingerprint loss (MIST-style).
- Domain adaptation: the timsTOF training data is all drug-like `enveda-180` (see the 15 Nov
  status note), so weight it for the instrument, not the chemistry; fine-tune on `np_tune` and
  NP-like library structures, and judge on `nplib_holdout` first.
- Per-molecule aggregation across multiple spectra (score fusion, or set-attention over spectra).
- Score library hits and DB candidates **with the same model** so their scores are comparable.

**Exit:** beats Phase 3 on sim-class-2 MRR@25 by a clear margin without hurting sim-class-1, and
inference fits the budget on T4/P100.

### Phase 5 — Fusion & calibration (1–8 Dec)
- Learn a small reranker (e.g. GBDT/logistic) on validation: features = model score, spectral
  cosine, analog vote, mass error ppm (centred on the timsTOF bias), NP-likeness, source flags,
  formula explained-intensity share, and **documentation depth** (PMID count, PubChem depositor
  count, spectral-library depositor flag). Train on `np_tune` + `nplib`-style structures; never
  on `np_holdout`.
- Documentation prior: build `artifacts/db/cid_meta.parquet` from PubChem bulk files
  (CID→SID→source, CID→PMID) and flag structures deposited by MassBank / MoNA / GNPS / HMDB.
- External libraries: ingest MassBank, MoNA and GNPS spectra into the library index (class 1
  coverage) and the training set (NP-like chemistry), with a `source` column for weighting.
- Decide slot allocation across the 25 positions: when the top library hit is confident, put it
  first; otherwise interleave sources by calibrated probability.

**Exit:** the blended validation score improves, and the leaderboard does not regress.

### Phase 6 — Optional extensions (3–10 Dec, only if Phases 3–5 are solid and the LB median is reached)
- Forward-model reranking of the top-k (ICEBERG/MassFormer-style structure → spectrum).
- Class-3 analog generation: enumerate common biotransformations (±CH2, +O, ±hexose/pentose,
  ±H2O, acetylation, …) of the top candidates, filter by exact neutral mass, then rank with the
  Phase 4 model.
- Formula prediction (MIST-CF-like) as a candidate filter or ranking feature.

**Exit:** each extension is kept only if it improves the blended validation score and stays within
time.

### Phase 7 — Freeze & final selection (10–14 Dec)
- **Select the 2 finals manually** (never leave it to Kaggle's auto-selection: submission 012 is a
  public-notebook reproduction and must not be picked).
- Code freeze on 12 Dec. Pick 2 final submissions: (1) best blended validation score, (2) a robust
  alternative (e.g. no optional extensions).
- Re-run both notebooks from clean artifacts. Confirm runtime < 6 h.
- Write the solution summary (architecture, preprocessing, losses, hyper-parameters, data sources,
  training compute). Keep training code reproducible: winners must deliver it under MIT.

## 5. Working rules for agents

- **One phase or task per PR/branch.** Each one must update `EXPERIMENTS.md` with per-class val scores.
- **Leaderboard ≠ validation.** Only 5 submissions a day, and the public LB is a small subset.
  Decide based on our validation; use the LB as a sanity check.
- **Never tune on `enveda-np-examples` and report it as validation** in the same experiment. Keep
  a clean holdout.
- **Determinism:** fix seeds, log config hashes, save the exact preprocessing config with each
  checkpoint.
- **Time budget:** every pipeline change reports inference time per molecule. Budget: ≤ 30 s/molecule
  on T4.
- **Canonicalisation:** all comparisons go through `chem.inchikey14()` (RDKit 2026.03.3, tautomer
  canonicalisation as in the official metric). Never compare raw SMILES strings.
- **Ask before** adding a new external dataset or model (check license and public availability),
  or changing the validation splits.
