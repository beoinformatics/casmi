# CASMI 2026 — molecule identification from MS/MS spectra

Solo entry (Kaggle team *emsy*) to
[Enveda CASMI 2026 – Molecule ID From Mass Spectra](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra),
14 Nov – 14 Dec 2026. Given the tandem mass spectra of an unknown small molecule, output up to
25 candidate structures ranked best first; the score is mean reciprocal rank at 25 (MRR@25) on
2D connectivity (InChIKey first block, tautomers and stereo ignored). The hidden test set is
about 400 natural-product-like molecules measured on a Bruker timsTOF with 10 adducts.

![Learned Physics ranking a query: the true structure's synthetic spectrum (blue) against the measured one, next to the runner-up (orange)](meta/presentations/images/mspredictionexample_w259ep9.png)

## Result

| Submission | What it is | Public LB (31 % of test, MRR@25, higher is better) |
|---|---|---|
| 001, 14 Nov | first baseline: cosine library search + mass window ordered by NP-likeness | 0.175 |
| 038p2, 13 Dec | **own pipeline, final** (everything below, all MIT-clean) | **0.397** |
| 031g, 2 Dec | fork of a public 0.514 notebook with two in-house overlays, final | 0.515 |

For scale: the public leaderboard median was 0.433 and the top 0.549 on 15 Nov. The standard
error of a public score is about 0.035, so differences below 0.05 between submissions are noise.
The private leaderboard (the other 69 %) decides the final rank and is not yet published.

The two finals are deliberately different. The own pipeline is the portfolio piece: every model
was designed, trained and evaluated here, from primary data sources, under an MIT-compatible
licence. The fork is a reproduction of another entrant's public notebook with our Dcut candidate
channel and negative-mode GLACIER scoring added; it is on the leaderboard for rank, not for
method, and none of the credit for its base is ours. Every one of the 90-odd submissions has a
page in [meta/submissions](meta/submissions/README.md) with the prediction written before
submitting and the result after.

## The own pipeline (submission 038p2)

Entry point: `casmi/pipeline.py`, called by the thin notebook `kaggle/inference.ipynb` with
all artifacts attached as Kaggle datasets (no internet, 9 h on a P100/T4). About 30 s per
molecule.

1. **Spectral library search.** Every training spectrum (2.5 M, bad labels removed) plus
   MassBank and GNPS reference spectra, rebuilt from the primary sources. Cosine similarity on
   preprocessed peaks; a confident hit takes rank 1 (class 1 of the competition's three hidden
   classes: molecules with public spectra).
2. **Candidate retrieval by mass.** A curated pool of 638 k natural-product-like structures
   (training structures, COCONUT, and the PubChem compounds deposited by natural-product and
   metabolite databases) queried at ±10 ppm around the neutral mass, with the timsTOF's
   +1.9 ppm bias accounted for. The remaining 90 M PubChem structures form a second tier that
   is ranked by the same model and admitted to fixed slots (ranks 4, 8, 12, 16, 20) or
   promoted to rank 1 when its leader is clearly ahead.
3. **Ranking inside the mass window: the peak–fragment model (Dcut).** Each candidate is
   fragmented in silico (bond cuts to depth 2); a GNN produces a state per fragment, enriched
   with pooled states of the cut sites and the neutral loss; peaks and fragments are matched by
   mass across seven hydrogen-shift channels, and fragments attend to the peaks. Trained
   contrastively with hard negatives drawn from the same mass windows the pipeline sees at
   inference (`casmi/models/peakatom.py`). A second model of the same family (Dphys) is fused
   by z-scored sum.
4. **Rescoring the top 64 with three spectrum-fidelity models.**
   - *Learned Physics* (`casmi/models/fragapp.py`): a forward model that predicts the
     candidate's spectrum as breakdown curves over collision energy, a shared intensity
     budget, a hydrogen-shift comb and isotope peaks; the score is the log-likelihood of the
     observed intensities. An adduct-aware variant handles Na⁺, K⁺ and Cl⁻ spectra.
   - *Formula-word model* (`casmi/models/formulaword.py`): the spectrum as a short list of ion
     formulas, the candidate scored on how well it "captions" itself with heavy-atom
     compositions drawn from its own formula.
   - *Tally / SheetNet* (`casmi/models/sheetnet.py`): a transformer over peak tokens whose
     attention is biased by pairwise mass differences, scoring the molecule written in the same
     mass units (its bond-cut pieces and one-cut containments, the "answer sheet").
5. **Priors.** A within-formula source-organism prior (COCONUT organisms mapped to NCBI
   Taxonomy; plant sources weighted highest) and a small documentation prior from PubChem
   literature and substance counts (weight 0.1).
6. **Assembly.** Slot allocation across the 25 positions, fallbacks so no molecule ever gets
   an empty list, and a time guard that switches the rescorers off if the projected runtime
   passes 8.5 h.

## Validation harness

- `casmi/metric.py` reimplements the official metric and is checked against the organisers'
  notebook (`tests/test_metric_parity.py`). All identity comparisons go through
  `casmi.chem.inchikey14()` with RDKit 2026.03.3, because the training data's own InChIKey
  column disagrees with the metric's canonicalisation for about 1 % of structures.
- `casmi/splits.py` splits by structure, never by spectrum, and simulates the three hidden
  classes: other spectra of the structure kept in the library (class 1), all removed but the
  structure kept in the candidate DB (class 2), removed from the DB as well (class 3).
  Two holdouts with different jobs: `nplib_holdout` (natural-product chemistry from
  non-timsTOF libraries) judges model changes, `np_holdout` (timsTOF natural products) judges
  priors; nothing ships unless it holds on both.
- Validation gains transferred to the leaderboard at a third to a half of their size, so from
  late November every submission page carries a shrunk prediction, and a leaderboard-calibrated
  evaluation set (`np-h`) weights validation queries to past public scores.
- `EXPERIMENTS.md` and `EXPERIMENTS-g2.md` are the append-only logs (about 4,500 lines);
  `meta/decisions.md` records every change of direction with its evidence and what would
  reverse it.

## What did not work

Recorded in full in the logs; the short list: learned rerankers and fusion layers trained on
validation (they learned the validation libraries, not the test), cross-polarity library
matching, analog generation for class 3, depth-3 fragments, a learned library-trust model,
ICEBERG reranking on top of Dcut, and six random joint perturbations of the fusion weights,
all of which scored at or below the final configuration. The documentation prior was neutral
on the leaderboard in three separate readings.

## Repository layout

```
casmi/              package: chem, io, metric, splits, pipeline, candidates/, models/
scripts/            build_*.py (DB, library, fingerprints, sheets), train_*.py, evaluate.py,
                    package_kaggle.py, build_fork.py
kaggle/             inference.ipynb, the thin notebook that calls casmi.pipeline
tests/              36 test files; data-dependent ones skip without data/
meta/               decisions.md, submissions/ (one page per submission), plans, reviews
EXPERIMENTS*.md     experiment logs
AGENTS.md           the working rules and phase plan the project was run by
```

`data/` (competition data, CC BY-NC 4.0) and `artifacts/` (databases, checkpoints) are not in
the repository.

## Reproducing

```bash
pip install -e '.[dev]'                 # RDKit pinned to 2026.3.3
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw
python scripts/build_ik14.py            # metric-consistent InChIKey14 for every train structure
python scripts/make_splits.py           # validation splits
python scripts/build_library.py         # spectral library index
python scripts/build_db.py              # candidate database (PubChem + COCONUT downloads)
python scripts/evaluate.py --predictor mass_popularity   # MRR@25 per split and class
python -m casmi.pipeline --test data/raw/test.parquet --artifacts artifacts --out submission.csv
```

Model training scripts (`scripts/train_*.py`) ran on rented single GPUs (RunPod, RTX 4090 /
RTX PRO 4500 class) and Kaggle's free GPU; the whole competition used roughly $100 of paid
compute. Checkpoints are saved every epoch with their preprocessing config hash.

## External data and licences

PubChem (public domain), COCONUT, MassBank (CC BY), GNPS (CC0), NCBI Taxonomy (public
domain). The code is MIT. The fork-track submission additionally depends on the public
notebook it was built from and on the ICEBERG and GLACIER packages, under their own licences;
nothing from it is part of the own pipeline.
