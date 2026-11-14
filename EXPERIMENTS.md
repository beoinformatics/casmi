# EXPERIMENTS.md (append-only)

Each entry records the date, phase, change, validation MRR@25 per simulated class (once the
harness exists), and inference time per molecule.

---

## 2026-11-14 · Phase 0 · setup, chem.py, metric.py

No model yet, so there are no validation scores.

**Exit (a): adduct masses, `scripts/check_adducts.py --n 10000 --seed 0` → PASS**
- Reproduced within rounding on 99.88% of 9,395 clean, non-formate rows. Clean means stored
  |ppm| ≤ 100. About 2% of rows are bad labels where the precursor doesn't fit the structure.
- The dataset's `precursor_error_ppm` convention is |obs − (M + adduct atoms)| / theo × 1e6. It
  **ignores the electron mass**, which adds a ≈ +1.5 ppm bias. `enveda-np-examples` is the
  exception: it stores the signed, electron-correct value.
- `[M+CH2O2-H]-` stored ppm (~2,000) is wrong in the dataset, off by one H. Our offset is checked
  physically instead: median(obs − M) = 44.998208 vs our 44.998203.
- All ten AGENTS.md offsets equal the values we derive from RDKit element masses ± electron, to
  within 5e-6 Da.
- **Finding for Phase 2:** the electron-correct signed error has a median of **+1.87 ppm** for
  `enveda-180` and +1.31 ppm for `enveda-np-examples`, the timsTOF data like the test set.
  p95 |ppm| is ≈ 3.5. The candidate mass window should be centred or asymmetric to account for
  this.

**Exit (b): metric parity, `pytest tests/test_metric_parity.py` → PASS**
- Official metric: `metric/casmi-mean-reciprocal-rank` (Kaggle). It is pulled to
  `data/external/official_metric/` and not vendored.
- Identical scores on 3 synthetic submissions × 200 molecules: rank 1/2/10/25, absent, invalid
  SMILES slots, whitespace, duplicates, empties, missing molecules, and random / kekulé /
  stereo-stripped spellings. Per-molecule reciprocal ranks match on 60 molecules,
  `inchikey14` matches on 400 train structures, and the error cases match.
- Important metric detail: stereo is stripped *before* tautomer canonicalisation. Train's
  `inchikey14` column disagrees with the metric's IK14 for **1.05%** of structures, so always
  recompute it with `chem.inchikey14`.

**Environment:** RDKit 2026.03.3 · pandas 3.1.1 · numpy 2.5.4 · pyarrow 26.0.1 · Python 3.12.
The Kaggle image doesn't ship RDKit. The official metric installs it from the public dataset
`metric/rdkit-2026-3-3-wheel`, and our inference notebook can attach the same dataset.

---

## 2026-11-14 · Phase 1 · validation splits + harness (trivial predictor)

Splits (config hash `ba17375dc8`, seed 0, keyed by metric IK14 from `artifacts/train_ik14.parquet`):
np_tune 125 / np_holdout 125 (`enveda-np-examples`), e180_holdout 1,000 (random `enveda-180`,
instrument match), nplib_holdout 1,000 (NP-score ≥ 0.45 from mona/riken/msdial/spectraverse/
gnps/massbank, no timsTOF spectra; chemistry match). Leakage checks pass. 45,822 junk rows are
excluded from library and training.

**Finding:** `enveda-180` is drug-like or synthetic. Its median NP-score is −1.49, against +1.42
for np-examples, and only 0.1% of its structures pass the np-examples p25 threshold. The largest
timsTOF source is therefore chemically off-distribution for the test set, so don't blindly
upweight it in Phase 4.

Predictor `mass_popularity`: candidates are train structures within ±10 ppm of the median
neutral mass, ranked by the number of library spectra. This is a trivial baseline, and the
candidate DB is a stand-in (train structures) until Phase 2.

| split | n | c1 (n with refs) | c2 | c3 | blend |
|---|---:|---:|---:|---:|---:|
| np_tune | 125 | 0.827 (125) | 0.131 | 0.000 | 0.320 |
| np_holdout | 125 | 0.851 (125) | 0.181 | 0.000 | 0.344 |
| e180_holdout | 1000 | 0.023 (453) | 0.016 | 0.000 | 0.013 |
| nplib_holdout | 1000 | 0.492 (346) | 0.219 | 0.000 | 0.237 |

The c3 score of 0 is expected, because the predictor can't generate structures. **Caveat:** the
np-examples structures are heavily measured, with about 220 reference spectra each, so a
popularity prior alone reaches 0.85 on np c1. The np c1 number overstates what we'd get on real
class-1 test molecules, so judge class 1 on nplib or e180 too. Timing: 0.4–3 ms per query for
prediction. A full run takes about 8.5 min, mostly loading (220 s) and metric canonicalisation.

**Preprocessing (`casmi/io.py`, `PreprocessConfig()` hash `7cd4feccc2`):** relative intensity
≥ 0.001, drop peaks > precursor + 2 Da, keep the top 150, sqrt, then max-normalise. These are
untuned defaults. On test spectra this leaves a median of 52 peaks (p5 13, none empty) and takes
0.04 ms per spectrum.
