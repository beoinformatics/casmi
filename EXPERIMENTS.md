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

---

## 2026-11-14 · Phase 2 · candidate DB

**Sources:**
- PubChem (Extras, 13 Nov 2026), restricted to the **2.59M CIDs with ≥ 1 literature
  reference** (`CID-PMID.gz`).
- COCONUT CSV, Nov 2026 (CC0).
- All train structures.

**Filters:** mass 140–1,200 Da; elements C H N O P S F Cl Br I with ≥ 1 C; no formula charge;
no multi-component SMILES; no isotope layer. Deduplicated by *standard* InChIKey14.

**Result:** `artifacts/db/candidates.parquet` holds **2,840,311 structures (90 MB)**, sorted
by mass. PubChem contributes 2.27M, COCONUT 451k (341k of them not in the PubChem subset), and
train 276k (232k train-only). The build takes about 6 min and peaks at 2.4 GB RAM. Full
PubChem (114M in the mass range) would have needed a 3-way join that ran out of memory twice,
and the user decided not to index all of it.

**Exit check, `scripts/check_db.py`.** Recall of the true IK14 in the window; it's trivially
high because train structures are in the DB.

| split | ±5 ppm | ±10 ppm | median / p95 candidates at ±10 ppm |
|---|---:|---:|---:|
| np_tune | 0.976 | 1.000 | 203 / 707 |
| np_holdout | 0.976 | 1.000 | 197 / 647 |
| e180_holdout | 1.000 | 1.000 | 404 / 925 |
| nplib_holdout | 0.859 | 0.897 | 66 / 620 |

Lookup takes 0.2 ms median and 0.5 ms p95. **Use ±10 ppm:** ±5 misses 2.4% of np queries. The
nplib misses are mostly bad-label queries (see BACKLOG).

**Realistic class-2 coverage, external sources only (PubChem subset ∪ COCONUT, excluding
train):** np_tune 96.2%, np_holdout 94.8%, nplib 52.7%, e180 2.4%. A larger PubChem tier
(≥ 2 synonyms) is in the backlog.

**Phase 3 (a): spectral library search (`library_cosine`)**, a quick check on np_tune only.
- Index: all 2.54M train spectra preprocessed with `PreprocessConfig` `7cd4feccc2`, 112M
  peaks, 0.9 GB.
- Method: structure-mass window ±10 ppm, greedy cosine with tol 0.01 Da, same ionisation mode
  only, mean over query spectra of the per-structure max.
- Result on np_tune: **c1 0.927** (vs 0.827 for mass_popularity), c2 0.131 (unchanged, as
  expected). Speed is 156 ms per query (c1) and 76 ms (c2).

---

## 2026-11-14 · Phase 3 · baseline ranker + pipeline

**Ranker** (`casmi/candidates/baseline.py`, `BaselineConfig`: ppm 10, tol 0.01, hit_threshold
0.7, preprocessing `7cd4feccc2`):
1. Library structures with score ≥ 0.7. The score is the mean over query spectra of the best
   same-mode greedy cosine.
2. DB window candidates ranked by `in_coconut`, then `n_pmid`, then `n_cids`.
3. Metric-IK14 duplicates removed.

The threshold was tuned on np_tune only (c1/c2 blend):

| thr | 0.3 | 0.5 | 0.6 | **0.7** | 0.8 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| c1 | 0.931 | 0.927 | 0.927 | 0.913 | 0.876 | 0.809 |
| c2 | 0.410 | 0.591 | 0.679 | 0.698 | 0.747 | 0.777 |

0.6–0.8 are within noise. 0.7 was chosen to protect c1.

**Validation (`evaluate.py --predictor baseline`):**

| split | c1 (n) | c2 | c3 | blend | mass_popularity blend |
|---|---:|---:|---:|---:|---:|
| np_tune | 0.913 (125) | 0.698 | 0.005 | 0.538 | 0.320 |
| **np_holdout** | **0.865** (125) | **0.719** | 0.005 | **0.530** | 0.344 |
| e180_holdout | 0.134 (453) | 0.001 | 0.000 | 0.045 | 0.013 |
| nplib_holdout | 0.714 (346) | 0.195 | 0.003 | 0.304 | 0.237 |

- Timing: 282 / 98 / 93 ms per query (c1 / c2 / c3).
- c3 is ≈ 0 by construction: there's no generation step yet.
- The nplib c2 score is *lower* than mass_popularity (0.219). The COCONUT/literature prior
  fits np-examples (well-known NPs) but not the nplib structures. The prior also flatters np
  c2, so treat that number as optimistic.

**Pipeline (`python -m casmi.pipeline`) on the local test.parquet:** 400 molecules in 61 s
(0.15 s per molecule), 69 s in total including a 7 s artifact load. The output format is valid
and the IDs match the sample submission. Guesses per molecule: min 5, median 25.

**Packaging (`scripts/package_kaggle.py`):** a 1.03 GB private dataset (library 0.9 GB, DB
90 MB, code) plus the notebook `kaggle/inference.ipynb`. RDKit is installed offline from
`metric/rdkit-2026-3-3-wheel`. Not uploaded yet.

**First submission (001), 2026-11-14: public LB 0.175**, about rank 4,274 of 5,272. The
Kaggle run took 109 s. The local `test.parquet` turned out to be a copy of `enveda-180` train
spectra (100% exact twins), so local test runs can't measure accuracy. The gap between LB 0.175
and the np_holdout blend of 0.530 shows the validation is optimistic.

---

## 2026-11-14 · Phase 3b · full-PubChem candidate DB (after LB 0.175)

`scripts/build_db_full.py` builds `artifacts/db_full/candidates.parquet`: **90,241,210
structures, 2.84 GB**. That's PubChem 90.2M ∪ COCONUT 451k ∪ train 274k; 586 duplicate IK14s
at mass-bin edges are harmless.
- **Method:** stream-filter to parquet, join by CID range, then dedup per mass bin (40 bins). A
  single-pass DuckDB dedup ran out of memory.
- **Build:** about 6 min for the dedup stage, plus about 10 min for stream and join.
- **Lookup:** 3 ms median.
- **External coverage** (PubChem ∪ COCONUT): np_holdout 97.8%, nplib 80.2%, e180 96.1%.
  The literature-only DB gave 94.8% / 52.7% / 2.4%.
- **Candidates per query at ±10 ppm:** median 5,227 (np_holdout), 1,477 (nplib), 10,546
  (e180).

Validation with the baseline ranker (c1 / c2):

| split | lexi | doc |
|---|---|---|
| np_holdout | 0.865 / 0.714 | 0.867 / 0.711 |
| nplib | 0.720 / 0.183 | 0.712 / 0.176 |

Validation c2 can't show coverage gains, because the truth is always in the DB via train; it
only shows the dilution of about 1 point. The hidden-test effect is measured by submission 002.

**Submission 002 (full DB, otherwise as 001): public LB 0.181** (001: 0.175), which is within
noise. More candidates alone don't help with a popularity prior.

---

## 2026-11-14 · Phase 3c/4 · analog ranker speed-up, hard validation, first GPU model

Split hash ba17375dc8, preprocessing 7cd4feccc2. Hard conditions (approved 2026-11-14):
c1s = class 1 with ≤ 2 reference spectra, c2h = class 2 scored on doc-poor structures only
(in PubChem/COCONUT, n_pmid 0). `scripts/evaluate.py` now has `--workers` (forked after
`prepare()`, so the loaded artifacts are shared) and a progress line every 250 queries.

**Analog index** (`casmi/candidates/analog.py`): the fragment / neutral-loss matrices are now
CSC (an inverted index), so a query only reads the bins of its own peaks. nplib queries went from
5.9 s to **0.42 s** (0.56 s with the fallback windows). `CombinedConfig.fallback_ppm = (50, 500)`
fills the 25 slots when the ±10 ppm window is short (previously 0–8 guesses for a third of nplib
queries). Unchanged np_tune scores: c1 0.923, c2 0.744 (baseline 0.913 / 0.698).

**Baseline under the hard conditions** (`artifacts/eval/baseline_hard.json`, 5 workers,
85–99 ms/query):

| split | c1 | c1s | c2 | c2h (n) | c3 | blend_hard |
|---|---|---|---|---|---|---|
| np_tune | 0.913 | 0.777 | 0.698 | – (0) | 0.005 | 0.391 |
| nplib | 0.714 | 0.464 | 0.195 | 0.098 (458) | 0.003 | 0.188 |
| e180 | 0.134 | 0.086 | 0.001 | 0.000 (937) | 0.000 | 0.029 |

Sparse references cost 14–25 points on c1; doc-poor structures halve nplib c2. The combined
(analog) ranker could not be run on the 1,000-query splits here: the container has about 6 GB of
usable RAM (the Docker VM is shared), and the run was OOM-killed twice.

**First GPU model** (`artifacts/models/gpu1`, `scripts/runpod_train.py`, RTX 3090 community pod
at $0.22/h): EncoderConfig defaults (d_model 256, 4 layers; 6.7M params), batch 256, 16 hard
negatives from the ±10 ppm DB window, lr 3e-4 cosine over 40k steps, fp16 autocast. Training
inputs are the sampler's bit-packed fingerprints unpacked on the GPU; 8 forked batch workers
(`casmi.models.data.BatchStream`), 23.8 ms/step. The run was cut at **25,000 steps** by an
orchestration bug (ssh hang; fixed), checkpoint salvaged. Holdout top-1 vs 16 hard negatives 0.86;
train loss 0.32 vs holdout 0.66 at the end, so mild overfitting is starting.

`learned` predictor (library hits ≥ 0.7 first, then the DB window by model cosine):

| split | cond | baseline | learned pw=0 | learned pw=0.2 | learned pw=0.5 |
|---|---|---|---|---|---|
| np_tune | c1 | 0.913 | 0.772 | | |
| np_tune | c2 | 0.698 | 0.327 | **0.749** | **0.751** |
| nplib | c1s | 0.464 | **0.514** | | |
| nplib | c2 | 0.195 | **0.484** | | |
| nplib | c2h | 0.098 | **0.524** | | |

The model alone loses to the popularity prior on well-documented np_tune compounds, but it is
2.5× the baseline on nplib c2 and 5× on doc-poor nplib c2h, the regime closest to the hidden test.
Adding 0.2 × prior recovers np_tune. DB ranking costs 34–60 ms/query on CPU. No leakage: the
training index uses only split-0 rows (`scripts/build_train_data.py`).

Cost so far on RunPod: about $0.20 (probe + 2 aborted attempts + the 33-min run).

**gpu2 run (2026-11-15, RTX 4090 secure, $0.89/h):** the full 40k-step schedule finished in 24 min
(35.6 ms/step; sampler-bound with 8 workers) with holdout top-1 0.856 / loss 0.636, i.e. no better
than gpu1 at 25k. The checkpoint was **lost**: the poll loop's `pgrep -f` matched its own ssh shell,
so the script waited for the 3 h cap, and the salvage then refused because the deadline had passed.
Cost $2.67. Fixed (pid file, "done in" detection, salvage grace period). Lesson: the 25k→40k tail
of the cosine schedule adds nothing; the next run should change the recipe, not repeat it.

**gpu1 with prior_weight 0.2** (2026-11-15):

| split | c1 | c1s | c2 | c2h (n) |
|---|---|---|---|---|
| np_holdout | 0.890 (baseline 0.865) | 0.784 | **0.763** (0.718) | – (1) |
| nplib | 0.754 (0.714) | 0.570 (0.464) | 0.429 (pw 0: 0.484) | 0.371 (pw 0: **0.524**) |

The prior helps well-documented compounds (np_holdout c2 +4.5) and hurts doc-poor ones (nplib
c2h −15): the two regimes want different weights, and the LB history (001: 0.175 vs val 0.53)
says the hidden test is closer to the doc-poor one.

**prior_weight sweep, gpu1** (np_tune c2 is the tuning signal; nplib shown for the regime trade-off):

| prior_weight | np_tune c2 | nplib c2 | nplib c2h |
|---|---|---|---|
| 0 | 0.327 | 0.484 | 0.524 |
| 0.05 | 0.643 | 0.492 | 0.477 |
| 0.1 | 0.716 | | |
| 0.2 | 0.749 | 0.429 | 0.371 |
| 0.5 | 0.751 | | |

Chosen for submission 003: **0.1** (model `models/gpu1`, literature DB). The prior should break
near-ties, not override the model: the LB history says the hidden test behaves like the doc-poor
regime.

**Next-recipe prep (2026-11-15, no GPU run yet):** `train_contrastive.py` gained `--wd`, `--dropout`,
`--e180-weight`, `--peak-dropout` (sampler augmentation: each peak dropped with prob p, base peak
kept so max-normalisation is unchanged; off for holdout batches), and `runpod_train.py` passes
`--train-args` through. CPU smoke test (`--tiny`, 64 hard negatives, peak dropout 0.1, dropout
0.2, wd 0.05) runs. Finding: **every timsTOF spectrum in the training index is enveda-180**
(817k of 2.04M; all 250 np-examples structures are in the validation splits), so "upweight
timsTOF" and "downweight drug-like enveda-180" are the same knob (`e180_weight`, 0.5 in gpu1).
Planned gpu3: `--n-hard 64 --lr 2e-4 --wd 0.05 --dropout 0.2 --peak-dropout 0.1`, 40k steps,
16 workers, community cloud.

**Submission 003 (2026-11-15):** learned ranker gpu1, prior_weight 0.1, 2.84M literature DB →
**public LB 0.239** (002: 0.181). Notebook 178 s, 0.39 s/molecule. Validation had this config flat on
np_holdout (blend 0.534 vs 0.530) but 2.5× the baseline on nplib c2 (0.49 vs 0.20): the LB followed
nplib. See meta/submissions/003-learned-ranker.md.

**Formula-level constraints (2026-11-15, `casmi/formula.py`, `scripts/formula_check.py`):** exact
sub-formula decomposition per fragment peak (heteroatom enumeration + closed-form C/H solve;
protonated/radical/adduct-cation ion types; 15 or 10 ppm with a 2–3 mDa floor), score = explained
share of intensity, mean over ≤8 spectra. Sim-class-2 view, ±10 ppm DB window, distinct formulas
ranked by the score (`artifacts/eval/formula_check.json`):

| | np_tune (125) | nplib (300) |
|---|---:|---:|
| distinct formulas / window (median) | 7 | 6 |
| window share already carrying the true formula | 57 % | 51 % |
| true formula top-1 (raw 10 ppm) | 23 % | 36 % |
| MRR over formulas: raw 10 ppm / random | 0.40 / 0.23 | 0.52 / 0.31 |
| decoy-normalised (−0.4 Da shifted spectrum) | 0.40 | 0.52 |

Verdict: a real but weak signal. Candidates in a 10 ppm window are near-isobaric, so their formulas
differ by small swaps (CH4↔O, N2↔CO, …) and almost every fragment stays explainable under all of
them; the true formula explains 85 % of intensity vs 90 % for the best wrong one, and decoy
normalisation does not change the ranking. Not usable as a hard filter (would drop the truth in
two thirds of windows). Keep as a cheap fusion feature (2.5 ms/formula) and for class-3 formula
scoring; MS1 isotope patterns, which SIRIUS relies on, are not in the data.

**gpu3 (2026-11-15, RTX 3090 secure, 31 min, ~$0.26):** `--n-hard 64 --lr 2e-4 --wd 0.05
--dropout 0.2 --peak-dropout 0.1`, 40k × 256, e180_weight 0.5. Train loss 0.716, holdout loss 0.944,
holdout top-1 vs 64 hard negatives 0.778 (gpu1 on the same 64-negative holdout: 0.740). Two earlier
attempts lost their checkpoints to the poll exit-status bug in `runpod_train.py` (fixed 4628e4c).
Evaluation (`artifacts/eval/learned_gpu3_*.json`), gpu1 at the same prior weight in parentheses:

| split | pw | c1 | c1s | c2 | c2h | c3 | blend |
|---|---:|---:|---:|---:|---:|---:|---:|
| np_holdout | 0.1 | 0.870 (0.869) | 0.729 (0.736) | 0.707 (0.710) | – | 0.026 (0.023) | 0.534 (0.534) |
| nplib_holdout | 0.1 | 0.756 (0.754*) | 0.584 (0.570*) | 0.482 (0.476) | 0.450 (0.440) | 0.004 | 0.414 |
| nplib_holdout | 0.05 | | | **0.498** (0.492) | **0.486** (0.477) | | |

\* gpu1 c1/c1s at pw 0.2. Verdict: the 4× harder negatives and regularisation give a small,
consistent gain on nplib (+0.006 c2, +0.010 c2h at both prior weights) and nothing on np_holdout;
the +0.04 on the 64-negative holdout proxy mostly measures isomer separation the prior already
handles. Within noise for 1,000 queries (SE ≈ 0.015), but the direction matches the LB-relevant
regime. Lower prior weight is better on nplib for both models (0.05 > 0.1 > 0.2); 003 used 0.1.
Also fixed: `evaluate.py --workers > 1` deadlocks once torch is loaded (forked OpenMP pool); it
now falls back to one worker.

**gpu3 at prior weight 0.05 on np_holdout (2026-11-15):** c1 0.828 / c1s 0.639 / c2 0.617 / c3 0.023,
blend **0.489** (pw 0.1: 0.534). The prior weight splits the validation sets: np_tune/np_holdout
(documented compounds) want pw ≥ 0.2 (np_tune gpu1 c2: 0.643 / 0.715 / 0.749 / 0.751 at 0.05 /
0.1 / 0.2 / 0.5), nplib wants 0.05. Submission 004 (gpu3, pw 0.05) is deliberately the nplib end
of that trade-off, as a regime test against 003 (pw 0.1). Whatever the LB says, the fix is a
fusion feature conditioned on documentation depth rather than one global weight.

**Submission 004 (2026-11-15):** gpu3, prior_weight 0.05, literature DB → **public LB 0.223**
(003: 0.239). The regime test came out on the np_holdout side: the hidden test rewards the
documentation prior (np_holdout predicted −0.045 blend for this change, nplib predicted +0.016; the
LB moved −0.016). The test's class-2 compounds are documented structures. Prior weight returns to
≥ 0.1; documentation depth becomes a richer prior (PubChem depositor flags, n_sid, n_syn via
`scripts/build_cid_meta.py`, attached to the DB as `cid_meta.parquet`). See
meta/submissions/004-gpu3-pw005.md.

**gpu3 at prior weight 0.2 (2026-11-15, `artifacts/eval/learned_gpu3_pw02.json`):** np_holdout
c1 0.883 / c1s 0.779 / c2 0.758 / c3 0.024, blend **0.555**; nplib c1 0.751 / c1s 0.563 /
c2 0.430 / c2h 0.364 / c3 0.006, blend 0.395. Same trade-off as gpu1 (np_holdout c2 at pw
0.05/0.1/0.2: 0.617/0.707/0.758; nplib c2: 0.498/0.482/0.430). Prior-weight sweeps end here; the
fusion reranker replaces the global weight.

**In-silico fragmentation separates isomers (2026-11-15, `casmi/fragment.py`,
`scripts/fragment_check.py`, `artifacts/eval/fragment_check.json`):** MetFrag-style fragmenter
(bridge cleavages + same-ring bond pairs to depth 2, ±2 H rearrangement, adduct ion shifts,
15 ppm / 3 mDa). Sim-class-2 view, candidates restricted to the true structure's *isomers* in the
±10 ppm window (≤ 30 sampled decoys), ≤ 4 query spectra:

| | np_tune (125) | nplib (124) |
|---|---:|---:|
| isomers in window (median) | 104 | 26 |
| random MRR / top-1 | 0.064 | 0.108 |
| explained share: MRR / top-1 | 0.327 / 0.144 | 0.406 / 0.218 |
| depth-weighted share: MRR / top-1 | **0.394 / 0.232** | **0.479 / 0.298** |
| explained share, true vs decoy mean | 0.63 vs 0.53 | 0.53 vs 0.44 |

4–6× random within a formula, which neither the mass window nor the formula score can do. Cost
~100 ms per candidate (depth 2, 30 heavy atoms), so it is applied to the top-20 by model score as
fusion features (`frag_share`, `frag_share_w`, `frag_n_frac`). Next: complementary-pair feature
(two peaks explained as the two sides of one cleavage) and a GNN fragment-propensity model trained
on pairwise peak-area ratios (user's design, 2026-11-15).

**Fragment-propensity models, small dev set (2026-11-15).** Corpus: training structures with
≤ 15 heavy atoms, [M+H]+ / [M−H]− spectra, ≤ 6 per structure (`scripts/assign_fragments.py
--max-heavy 15`): 7,368 structures, 30k spectra, 440k peak→fragment assignments (15 per spectrum;
62 s to build). Intensity by cleavage depth: 0 → 12.5 %, 1 → 51 %, 2 → 37 %; depth-1 assignments
unambiguous 80 %, depth-2 30 %. Easy regime = depth ≤ 1, unambiguous, [f±H] ions.
- *Pairwise readout GNN* (`casmi/models/propensity.py`, log-ratio of two marked fragments,
  antisymmetric): holdout pair-ordering accuracy **0.768** after 10 epochs (CPU, 20 s/epoch) vs
  0.654 for "heavier fragment wins". The intact ion is usually *smaller* than its fragments
  (lower-depth-wins is right 29 % of the time).
- *Bond-cleavage forward model* (`casmi/models/cleavage.py`, per-bond breakage + charge side,
  event softmax = predicted single-cleavage spectrum; user's design): holdout cosine 0.32 →
  **0.80** by epoch 9, top-1 event 0.56, **94.6 %** of observed intensity on the model's top-5
  events (CPU, 12–15 s/epoch; run cut at epoch 9 for memory). This is the line to pursue; the
  decisive test is isomer ranking (`scripts/cleavage_rank_check.py`), running on RunPod with a
  30-epoch, hidden-256 model (`scripts/dev_small.py`).

**Cleavage model v1 (bridge cuts only) on RunPod A5000, 30 epochs, hidden 256 (2026-11-15,
`artifacts/models/dev_small`, 25 min incl. 13 min upload, ~$0.12):** holdout cosine 0.807, top-1
event 0.59, top-5 intensity 0.944 (plateau from epoch 14). **Isomer ranking check**
(`scripts/cleavage_rank_check.py`, ≤ 15 heavy atoms, [M±H], isomers of the true formula in the
±10 ppm window, ≤ 30 decoys): np_tune 15 queries, nplib 60; random MRR 0.063 / 0.054;
forward-model cosine MRR **0.375 / 0.287** (top-1 0.13 / 0.15); static depth-weighted share
0.390 / 0.311 (top-1 0.20 / 0.18). Verdict: ~5× random, on par with but not above the static
fragmenter; the two reward different things (proportions vs coverage) → test the combination,
add the no-message-passing ablation, and bring in ring openings (v2, pod 2).

**Cleavage model v2 (+ ring-opening pairs) on RunPod A40, 30 epochs, hidden 256 (2026-11-15,
`artifacts/models/dev_small_v2`, ~$0.25):** holdout cosine 0.742 / top-5 0.83 in the larger event
space (30–50 events per molecule vs 3–17 for v1). **Isomer ranking** (same 75 queries as v1):
forward cosine MRR **0.439 / 0.297** (np_tune / nplib; v1 0.375 / 0.287; static share
0.390 / 0.311; random 0.063 / 0.054). Ring openings carry a third of the single-step intensity and
the model now uses them. Still unconditioned on collision energy (fed as unknown) → next.

**Cleavage v2 re-run + combined score (2026-11-15, pod 3, `artifacts/models/dev_small_v2b`):**
isomer ranking MRR (top-1), np_tune / nplib: random 0.063 / 0.054; static share 0.390 (0.20) /
0.311 (0.18); forward cosine **0.433 (0.27) / 0.321 (0.20)**; forward + static
**0.493 (0.33) / 0.350 (0.23)**. The forward model alone now beats the static fragmenter on both
splits and the combination beats both (complementary: proportions + expected-but-absent peaks vs
coverage). Physics note recorded in the design: a cleavage yields one charged fragment and one
invisible neutral; both halves appear only as a population effect, and the side head's
probability is what lets an expected-neutral half be absent at no cost. Next: CE conditioning
(fed as unknown so far), per-mass aggregation in the scorer (done, not yet measured), paired
charge-split term, no-message-passing ablation (running).

**No-message-passing ablation (pod 3, layers 0, same data/epochs):** holdout cosine 0.674 (full
GNN 0.736), top-5 0.767 (0.833) — graph context clearly helps *spectrum prediction*. Isomer
ranking, however: forward cosine MRR 0.500 / 0.324 (full 0.433 / 0.321), combo 0.490 / 0.334
(0.493 / 0.350): indistinguishable on 15 + 60 queries. Conclusion: the ranking test set is too
small to separate model variants; widen it (pack up to 30 heavy atoms, more splits) before
drawing architecture conclusions. Spectrum-prediction quality and isomer discrimination are
different objectives; the latter is what matters.

**Cleavage model v3, ≤ 30 heavy-atom regime (2026-11-15, RunPod A40, `artifacts/models/dev_v3`):**
corpus `fragments_small30`: 235,862 training structures (≤ 30 heavy atoms, [M±H]), 1.0M spectra,
32M assigned peaks (20 min on 8 pod cores). Trained on 300k sampled spectra, 8 epochs (~3 min/epoch,
3 variants sharing the GPU), hidden 256, ring-pair events, **collision-energy conditioned**
(row_ce): holdout cosine **0.767**, top-1 event 0.507, top-5 intensity 0.766. Same without CE:
0.722 / 0.456 / 0.738 → CE conditioning is worth +0.045 cosine. hidden-512 variant died (memory,
three loaders at once). Ops lessons: pods are 9 vCPU / 50 GB; a 16-worker corpus build with large
per-worker caches and three 32M-row loaders each took the pod down; rsync to network volumes needs
`--no-owner/--no-group`. Isomer ranking checks on the 1,516-query ≤ 30 pack and the rerank
calibration follow.

**Cleavage v3 isomer ranking on the ≤ 30 heavy-atom pack (2026-11-15, pod A40, 3 min once torch
threads were pinned; `artifacts/models/dev_v3/rank_check_v3.json`):** same-formula candidates from
the ±10 ppm window, ≤ 30 decoys, [M±H] spectra, ≤ 300 queries per split. MRR (top-1),
e180_holdout / np_tune / nplib_holdout: random 0.051 / 0.053 / 0.068; forward cosine
**0.863 (0.78) / 0.520 (0.35) / 0.438 (0.28)**; static share 0.802 (0.69) / 0.440 (0.27) /
0.407 (0.24); forward + static **0.912 (0.85) / 0.559 (0.40) / 0.498 (0.36)**. n = 299 / 88 / 258
queries with decoys (nplib: true structure in the window for 90 %). The forward model beats the
static fragmenter on every split and the sum beats both; np_tune is now 88 queries instead of 15,
so the ordering is no longer noise. e180 (drug-like, instrument match) is much easier than the
natural-product splits. Ops: twelve 48-thread torch processes on the pod's 7.65-core quota ran
1,000× slower than one (1,164 s/query); `OMP_NUM_THREADS=1` per process fixed it.

**Forward-model rerank calibration (2026-11-15, pod, `artifacts/models/dev_v3/learned_calib_*.json`):**
learned ranker gpu3, prior 0.1, ±10 ppm window, then `fwd_weight × fwd_cos + frag_weight ×
frag_share_w` added to the top-30 rows, only for candidates ≤ 30 heavy atoms and [M±H] spectra.
c2 MRR@25, 100 queries per split (np_tune / nplib_holdout): base **0.738 / 0.524**; fwd 0.15 +
frag 0.1 **0.747 / 0.556**; fwd 0.3 + frag 0.2 0.748 / 0.552; frag 0.2 alone 0.736 / 0.545.
The rerank helps on both decision splits (+0.01 np_tune, +0.03 nplib); the forward model adds
over the static fragmenter (+0.011 nplib); the two weight scales are equivalent within noise, so
005 ships the lighter 0.15 / 0.1 (best on nplib, the model decision split). Cost 1.3 s/query vs
0.6 s/query baseline on one pod core.

**v3_noce ranking check (same pack, 2026-11-15): invalid as a CE comparison.** Forward cosine MRR
0.097 / 0.133 / 0.400 (e180 / np_tune / nplib) vs v3's 0.863 / 0.520 / 0.438. The check feeds
the pack's real collision energies to a model trained with CE withheld (−1), which is out of
distribution; nplib spectra mostly have no CE, which is why only that split looks normal. The CE
question therefore rests on the holdout cosine alone (0.767 with CE vs 0.722 without); a fair
ranking comparison needs the scorer run with CE withheld. Lesson for the pipeline: the forward
model must see CE exactly as in training (eV / 100, −1 when unknown).

**Submission 005 (2026-11-15, notebook v7): public LB 0.243**, new best (003 0.239, 004 0.223).
gpu3 + prior 0.1 + forward-model rerank (cleavage GNN v3 0.15, static fragmenter 0.1) of the top
30, gated to ≤ 30 heavy atoms and [M±H] spectra. 2.4 s/molecule on Kaggle CPU (983 s total).
Validation predicted +0.01 / +0.03 (np_tune / nplib c2, 100 queries each); the LB moved +0.004
over 003 (gpu1) — same direction, smaller, consistent with the hidden test's class mix and larger
molecules. The forward-model line is confirmed as a live lever; next is widening its regime.

**Documentation prior: depositor flags and record counts (2026-11-15, local, `artifacts/eval/learned_prior_*.json`,
`learned_q2_hold_*.json`):** gpu3, prior weight 0.1, c2, np_tune (125) / nplib_holdout (300) /
np_holdout (125). Added terms are multiplied by the prior weight like COCONUT (weight 1) and
log PMIDs (0.2). Base **0.724 / 0.475 / 0.707**. Spectral-library depositor flag (MassBank, MoNA,
GNPS, NIST deposits; 3 % of the DB) at weight 1: **0.774 / 0.513 / 0.762** (+0.05 / +0.04 /
+0.055) — holds on all three splits, more than the GNN rerank (+0.01 / +0.03). Weight 2 on
np_holdout 0.763 (no further gain). NP-database depositor flag +1: 0.785 / 0.488 (buys np_tune at
nplib's expense). Spectral 3 + NP 1: 0.787 / 0.478. + log substance/synonym counts 0.2: 0.790 /
0.453. Counts alone 0.3: 0.766 / 0.418. Verdict: ship the spectral depositor flag at weight 1
only; the record counts and the NP flag reward fame beyond what the test rewards, as nplib shows.

**Per-spectrum aggregation (2026-11-15, local, gpu3 + prior 0.1 + spectral flag 1, c2):** the
ranker's per-spectrum candidate similarities were combined by a peak-count weighted mean instead
of the plain mean (`LearnedConfig.agg`; `aggregate()` also offers max, entropy weighting, soft
max and reciprocal-rank fusion). np_tune / nplib_holdout: mean **0.774 / 0.513**, peak-count
weighted 0.773 / 0.518 — within noise, not shipped. The max variant died (laptop RAM) and the
rest were cut; the remaining question is joint reasoning over a molecule's CE series, not the
combination rule.

**First-stage recall (2026-11-15, `artifacts/eval/learned_recall200.json`; gpu3 + prior 0.1 +
spectral flag, no rerank, output 200 deep, c2):** recall of the true structure at rank k.
np_tune (125): R@1 0.63, R@3 0.90, R@5 0.98, R@30 0.99, R@50 1.00. nplib_holdout (300): R@1 0.37,
R@3 0.60, R@5 0.70, R@10 0.82, R@30 0.88, R@200 0.91 (the truth is in the ±10 ppm window for 90 %,
so 0.91 is the ceiling). Reading: the contrastive stage has almost no false negatives at the
rerank depth of 30 (≈ 98 % of the in-window truths); the loss is the ordering within the top 10
(nplib R@1 0.37 vs R@10 0.82) — exactly the forward model's job — plus the 10 % of nplib
structures outside the window (DB coverage / mass), which no ranker can recover.

**Submission 006 (2026-11-15, notebook v10): public LB 0.240** (005 0.243 stays best). 005 +
spectral-library depositor flag (weight 1) + peak-count weighted aggregation. Validation had
promised +0.05 on all three splits; the LB moved −0.003. **Cause: a class-2 simulation leak.**
The flag `dep_spectral` is true for 97 % / 92 % / 59 % of the np_tune / np_holdout / nplib
validation truths (DB base rate 3 %), because the validation structures are taken from public
spectral libraries. c2 removes their spectra from our library but leaves the flag, which then
identifies the truth. In the hidden test a class-2 compound has *no* public spectra, so the flag
is false for the truth and can only lift decoys; class-1 compounds are already caught by cosine
when their spectra are in train. Rule from now on: under c2/c3 every feature derived from "has a
public spectrum" (dep_spectral, dep_mona, dep_massbank, dep_nist_ms) is masked for the held-out
structures; prior features must be judged with that mask. The same caution applies to external
spectral libraries: ingest them for class 1, but never let their *existence* flag score class 2.

**Spectral flag re-evaluated with the leak fix (2026-11-15, `learned_masked_*.json`):** with the
held-out structures' spectral-deposit flags masked under c2, gpu3 + prior 0.1: base 0.724 / 0.475
(np_tune / nplib, unchanged, as expected), + spectral flag weight 1 **0.614 / 0.382** (−0.11 /
−0.09). The flag now only lifts decoys, as it does for the hidden test's class-2 compounds. The
masked simulation overstates the damage (it turns the flag off for every truth, whereas on the LB
class-1 truths keep it and are mostly caught by the library anyway; LB −0.003), but the sign is
settled: weight 0.

## 2026-11-16 · Coverage: the full-PubChem DB under the learned ranker, honest class-2 condition

**Why the LB barely moved (0.239 → 0.243 over 003–006):** every change reordered candidates
inside a DB that, for test-like chemistry, often lacks the answer. In the 2.84M DB only 53 % of
the nplib truths are present through an external source (PubChem-with-literature or COCONUT);
47 % are there only as training structures, and hidden-test class-2 compounds are never in
train. c2 keeps the truth in the DB regardless, so validation never showed it. The 0.48 public
pipelines screen a 105.9M PubChem tier (plus LOTUS/ChEBI/LIPID MAPS/PubChemLite) and report 78 %
recall of the answer in their 25 slots; full PubChem gives 80 % on nplib (BACKLOG, 2026-11-14).

**New condition c2e** (`scripts/evaluate.py`): like c2, but a held-out structure stays in the
DB only if PubChem/COCONUT has it (the train safety net is removed). 807 / 2,250 validation
structures have an external source in the 2.84M DB, 2,024 / 2,250 in the 90.2M DB.

**Fingerprints for the 90.2M DB** (`scripts/build_fingerprints.py --chunked`,
`casmi.candidates.fpstore.ChunkedFP`): Morgan-2048 is 2 % dense, so one zstd chunk per DB row
group gives 4.41 GB instead of a 23 GB .npy (4.8×), 24 ms per 5k-row window. Built locally in
29 min on 6 cores (0.07 ms/structure; 14,376 unparsable SMILES, 0.016 %). The pipeline picks the
DB with cfg `"db": "db_full"`. Candidates per query at ±10 ppm: nplib median 54 → 1,030
(p90 500 → 11,218), np_tune 191 → 5,347 (p90 602 → 13,175).

**Learned ranker gpu3 + prior 0.1, no rerank, 300 nplib / 125 np_tune queries:**

| DB | np_tune c2 | np_tune c2e | nplib c2 | nplib c2e |
|---|---:|---:|---:|---:|
| 2.84M | 0.724 | 0.719 | 0.475 | **0.276** |
| 90.2M | 0.701 | 0.701 | 0.423 | **0.363** |

Reading: dilution by 20× more candidates costs 0.02 (np_tune) / 0.05 (nplib c2); coverage
returns +0.09 on the honest nplib number (+32 % relative). The ranker separates the truth from
thousands of undocumented isomers far better than the popularity prior did in 002 (which gained
only +0.006 on the LB from the same DB). The honest small-DB number (0.276) is also the first
validation figure in the LB's range (0.243), so c2e on nplib becomes the decision metric for
coverage and prior changes. Baseline (popularity) ranker for reference, 40 queries: nplib c2
0.217 → c2e 0.158.

**Shipped as submission 007** (005 config + `db_full`); the prior-weight sweep on the full DB
(0.2, 0.3, c2e) runs next, since the documentation prior should matter more in the big tier.

**Prior weight on the full DB (2026-11-16, gpu3, no rerank, c2e, 125 np_tune / 300 nplib):**

| prior_weight | np_tune c2e | nplib c2e |
|---:|---:|---:|
| 0.05 | 0.560 | 0.358 |
| **0.1** | 0.701 | **0.363** |
| 0.2 | 0.736 | 0.327 |
| 0.3 | 0.753 | 0.304 |

The same split the prior has always produced: np_tune (famous compounds) keeps rewarding
documentation, nplib peaks at 0.1 and loses 0.06 by 0.3. Under the "holds on both" rule 0.1
stays. Richer prior terms (NP-source flags, substance counts) need `cid_meta` for the 90M DB,
which doesn't exist yet (the 2.84M one is row-aligned to the small DB).

**007 on the LB: 0.225** (005: 0.243). The LB followed np_tune (−0.02), not nplib c2e (+0.09).
With 004 (prior weight 0.1 → 0.05: nplib +0.016, np_holdout −0.045, LB −0.016) this is the second
clean case where the two splits disagreed and the LB sided with the np split; the hidden test is
`enveda-np-examples`-like (documented, well-known natural products, where 87M extra undocumented
structures are decoys), not nplib-like (library structures whose answers the small DB lacks).
Recall from the stored ranks (nplib c2e, full DB): @1 0.253, @5 0.497, @25 0.707 — the ranker
does put 88 % of the reachable answers into the 25 slots, the loss is ordering inside them; on
np_tune recall@25 is 0.93 (small DB 0.97) and the full DB only adds decoys above the truth.
**Decision reversed:** the 2.84M DB stays the shipped candidate DB; the full DB and the c2e
condition remain as the honest coverage diagnostic. Candidate-tier changes are judged on
np_tune/np_holdout first, like prior changes, and nplib c2e is reported alongside.

## 2026-11-16 · External spectral libraries (class-1 route) and per-source library calibration

**Why:** after 007 (LB 0.225) every change since 003 sits inside the LB's noise band (five
submissions between 0.223 and 0.243). The organisers' class 1 is "has public reference
spectra", train already contains GNPS/MassBank/MoNA ingests, so class-1 test molecules must
have been removed from train while their spectra remain in the current public dumps. The 0.48
public pipelines match 751 test spectra directly that way. We had no such route.

**Per-source separability of the cosine search** (c1, 125 np_tune + 300 nplib queries, every
library spectrum in the ±10 ppm window scored against the query; `artifacts/eval/lib_source_diag.*`):
the true structure's best reference matches a timsTOF query at a median cosine of 0.88–0.90
whether it comes from gnps, mona, riken, pluskal_ms2 or massbank (Orbitrap/QTOF), 0.83 msdial,
0.79 drug_plus, 0.51 masaryk (low resolution). True ≥ 0.7 in 84–96 % of queries for the big
sources; but a *wrong* structure also scores ≥ 0.7 in 23–38 % of the windows, and hits are
ordered by raw cosine. Cross-instrument matching transfers; the weak point is false hits,
which only a calibrated hit probability (source, peak count, CE distance) fused with the model
score and documentation can resolve.

**Ingestion** (`scripts/build_external_library.py`): MassBank 2026.11 (CC BY, GitHub release,
144,692 records) and GNPS ALL_GNPS_NO_PROPOGATED (CC0, 2.2 GB) → `artifacts/library_ext_*`
in the train-library layout (largest fragment + uncharge, metric IK14, train preprocessing
config, adduct from the record when it fits the precursor within 0.02 Da else inferred).
MassBank: 121,719 MS2 spectra, 9,908 structures, **367 structures in the test mass range not
in train** (5,210 spectra). MoNA's bulk export needs an account (401 anonymous); deferred.
`SpectralLibrary(path, extra=[...])` concatenates indexes; `set_mask(..., exclude_extra_ik14)`
removes a held-out structure's public spectra under c2/c3 (otherwise the external library
leaks the answer). Pipeline cfg `"library_extra": ["library_ext_massbank", ...]`.

**New condition c1x** (hidden-test class 1): the structure's train spectra leave the library as
in c2, its external-library spectra stay; scored on structures that have such spectra.
Learned gpu3, prior 0.1, 2.84M DB, threshold 0.7:

| split (n with MassBank spectra) | c2 | c1x | recall@1 c2 → c1x |
|---|---:|---:|---:|
| np_tune (107 / 125) | 0.750 | **0.843** | 0.61 → 0.76 |
| nplib_holdout (52 / 300) | 0.534 | **0.855** | 0.42 → 0.81 |

The direct external hit is worth +0.09 / +0.32 on the structures it covers, the largest
validated effect since the learned ranker. Even with the spectrum present, a quarter of the
np_tune cases miss rank 1 (hit below 0.7, or a false hit above the truth) → threshold sweep
and per-source calibration next. How much of the hidden test it covers is unknown until
submitted (MassBank alone adds 367 structures; GNPS follows).

**Hit threshold with MassBank attached** (same setup, c1x / c2 on all 125 + 300 queries):
0.7 → np_tune 0.804 / 0.724, nplib 0.531 / 0.475; 0.6 → 0.807 / (c2 run OOM-killed next to the
GNPS build); 0.5 → 0.849 / **0.593**, 0.865 / **0.433**. Lowering the cutoff gains ≤ 0.01 on the
covered class-1 structures and loses 0.04–0.13 on class 2, because wrong train-library structures
at 0.5–0.7 displace the model's ranking. The cutoff stays at 0.7; the remaining class-1 misses
need a calibrated hit score (source, peak count, CE), not a lower bar.

**GNPS index** (`artifacts/library_ext_gnps`, 55 min on 3 workers: 92,019 distinct SMILES, the
tautomer canonicalisation dominates): 883,608 MS2 spectra, 66,262 structures, **1,030 in-range
structures not in train** (2,372 spectra; adducts resolved for 96 %). The first download was
truncated at 1.84 GB by the server; `curl -C -` completed it.

**MassBank + GNPS attached, c1x / c2** (gpu3, prior 0.1, 2.84M DB, threshold 0.7, 125 + 300
queries; `artifacts/eval/learnedext_both.json`):

| split | covered (has external spectra) | c2 covered | c1x covered | recall@1 c2 → c1x | c2 all (before → with libs) |
|---|---:|---:|---:|---:|---:|
| np_tune | 125 / 125 | 0.731 | **0.895** | 0.60 → 0.85 | 0.724 → 0.731 |
| nplib_holdout | 224 / 300 | 0.471 | **0.849** | 0.33 → 0.84 | 0.475 → 0.471 |

GNPS covers every np_tune structure and three quarters of nplib. The external hit is worth
+0.16 / +0.38 on covered structures; c2 is unchanged (the 3.5M-spectrum library does not add
false hits above 0.7 at a rate that matters: Δc2 within ±0.01). Query time 44 → 113 ms (c2),
300 → 765 ms (c1x). Shipped as **008** = 005 config + `library_extra` (dataset casmi26-libext).

**008 on the LB: 0.247** (005: 0.243). The class-1 route that gives +0.16 / +0.38 on covered
validation structures is worth +0.004 on the LB: inside noise, sixth submission in the
0.22–0.25 band. Two readings, both saying the external dumps are not where the gap is: (a) the
hidden-test molecules' spectra are not in current MassBank/GNPS beyond what train already
ingested; (b) "has public reference spectra" means spectra *in train* (our c1), which the
train-library search already serves. The validation ↔ LB mismatch is now the central problem:
nothing short of the learned ranker (003) has moved the LB, while validation has moved by 0.1–0.4.
Next: decompose the LB score with the notebook's own per-molecule diagnostics (library-hit count,
best cosine, window size, adduct, peak count) and one probe submission (predictions kept only
for molecules with a library hit) → class-1 share and per-class MRR on the hidden test.

**LB decomposition (2026-11-16, after 008).** Notebook v13 wrote per-molecule diagnostics, which
turned out to describe the public stand-in test (all 400 molecules cosine-1.0 enveda-180 hits):
Kaggle's hidden-test rerun is never visible, so the hidden test can only be probed through LB
scores. Pipeline cfg `"probe": "hits"` blanks every molecule without a library hit (dummy "C");
`"nohits"` the complement. Probe A = 008 + `probe: hits` (v14). Reading: score_A is the class-1
contribution to 0.247; with validation class-1 MRR 0.85–0.95 the hit share is ≈ score_A / 0.9;
the rest, 0.247 − score_A, is what the ranker earns on molecules without public spectra.

**Probe A: 0.091** (ref 58427290; 008's predictions kept only for molecules with a library hit
≥ 0.7, dummy elsewhere; the public LB is ~124 molecules, SE ≈ 0.03). Decomposition of 008's 0.247:
class-1 route (direct hits, train + MassBank + GNPS) = **0.091**; molecules without any hit =
**0.156**. With class-1 MRR 0.85–0.95 on validation, ~10–15 % of the public-LB molecules have a
public spectrum; on the other 85–90 % the ranker + prior earn ≈ 0.18 MRR, against np_tune c2
0.72, nplib c2 0.47, nplib c2e 0.28–0.36. 001/003 history (0.175 → 0.239, both including the
~0.09 hit part) puts the documentation prior alone at ≈ 0.10 on those molecules and the model at
≈ 0.18. If the 0.48 pipelines get the same ~0.1 from hits, they earn ≈ 0.4 on the no-hit
molecules: the whole gap is class-2 ranking on hidden-test chemistry, which none of our splits
reproduces (nplib c2e / c2h come closest). The hit share also says the external libraries could
never have moved the LB much (008 +0.004 is consistent).

## 2026-11-16 · Fusion reranker (Phase 5) trained; cleavage v4 and pod evaluations launched

**Fusion data** (`scripts/build_fusion_data.py` on a RunPod RTX 4090; the laptop OOMs at 5.6 GB):
np_tune + e180_holdout, conditions c1 / c1s / c2, 1,125 queries each → 1,413,648 candidate rows ×
35 features, answer in the window for every query (1.3 s/query, 77 min, ≈ $1.15). The silent
deaths of 2026-11-15 were memory pressure, not a native crash.

**Fusion model** (`scripts/train_fusion.py`, LightGBM lambdarank, 102 rounds, 21 s):
holdout-query MRR@25 c1 0.939 / c1s 0.938 / c2 0.951 (10 % of queries, dominated by e180:
drug-like, easy). Gain importances: `sim_gap` 0.72, `sim_rank` 0.10, `sim_max` 0.03, `sim_z`
0.03 (the contrastive score and its margin ≈ 0.89 in total), `log_n_pmid` 0.025, `lib_cos`
0.013, fragment features ≈ 0.02 together, the rest < 0.005 each. Reading: on np_tune/e180 the
ranker's own margin decides; documentation and fragmentation add little there. The honest test
is nplib (never seen by the fusion) under c2/c2e and np_holdout — running on a pod
(`artifacts/eval/*_pod_{base,fusion,fwd}.json`).

**Cleavage v4** (pod, `scripts/dev_v3.py --variants v4`): corpus ≤ 45 heavy atoms ([M±H],
depth 2, all library spectra of training structures), hidden 512 × 4 layers trained on the whole
corpus for 12 epochs with CE conditioning, isomer-ranking check on the new ≤ 45 pack
(`artifacts/packs/small45.parquet`: 1,777 queries, median 24 heavy atoms), then the pipeline
calibration (base / fwd 0.15 / fwd 0.3 / frag only) on np_tune + nplib under c2 and c2e.

**Pod evaluation, 300 nplib / 125 np_holdout queries (2026-11-16, RTX 4090 pod,
`artifacts/eval/learned_pod_{base,fwd}.json`):** gpu3 + prior 0.1 on the 2.84M DB.

| config | np_holdout c1 / c2 / c2e | nplib c1 / c2 / c2e |
|---|---|---|
| base | 0.870 / 0.707 / 0.699 | 0.712 / 0.474 / 0.274 |
| + cleavage_v3 rerank (0.15) + static fragmenter (0.1), ≤ 30 heavy, [M±H] | 0.874 / 0.715 / 0.707 | 0.715 / 0.490 / 0.280 |

The shipped forward rerank is worth +0.008 (np_holdout c2) / +0.016 (nplib c2) / +0.006 (nplib
c2e): real but small, limited by the ≤ 30 heavy-atom gate and v3's capacity — the case for v4.
The fusion evaluation failed on the pod (`lightgbm` was not a declared dependency); rerun pending.

**Cleavage v4 trained (2026-11-16, RTX 4090 pod, 56 min training; `artifacts/models/cleavage_v4`,
5.29M params):** ≤ 45 heavy-atom corpus (249,829 structures, 1.05M spectra, 900k train), hidden
512 × 4 layers, 12 epochs: holdout cosine **0.785** / top-1 event 0.533 / top-5 mass 0.778 (v3:
0.767 / 0.507 / 0.766 on the ≤ 30 corpus). Isomer ranking on the ≤ 45 pack
(`artifacts/pod_v4/dev_v4/rank_check_v4.json`, ≤ 30 decoys, 300 / 109 / 300 queries), MRR
(top-1) e180 / np_tune / nplib: random 0.045 / 0.057 / 0.089; forward cosine **0.862 (0.79) /
0.512 (0.34) / 0.522 (0.36)**; static share 0.802 / 0.409 / 0.428; forward + static **0.904 (0.85)
/ 0.576 (0.42) / 0.541 (0.38)**. The pack is harder than v3's (median 112 isomers on np_tune vs
the ≤ 30 pack) and v4 still matches v3 on e180/np_tune and beats it on nplib (0.522 vs 0.438).
Pipeline calibration, c2 / c2e MRR@25 on 200 queries per split (np_tune / nplib), gate widened
to ≤ 45 heavy atoms: base 0.724 / 0.516 and 0.719 / 0.295; fwd 0.15 + frag 0.1 **0.731 / 0.535**
and **0.727 / 0.308**; fwd 0.3 + frag 0.2 0.721 / 0.540 and 0.716 / 0.310; frag 0.2 alone
0.722 / 0.529 and 0.717 / 0.305. Verdict: v4 is a slightly better forward model, but the rerank
remains a +0.01 (np) / +0.02 (nplib) effect however the weights are set; it is not the lever.

**Fusion reranker: the first evaluation was two leaks (2026-11-16, pod,
`artifacts/pod_v4/eval/fusion_pod_fusion.json`, `leak_split.json`).** The model trained on
np_tune + e180 scored np_holdout c1/c2/c2e **0.883 / 0.875 / 0.867** (base 0.870 / 0.707 /
0.699) and nplib **0.701 / 0.684 / 0.299** (base 0.712 / 0.474 / 0.274). Splitting nplib by
whether the answer is documented (PubChem literature or COCONUT; 163 of 300 are, 137 are
train-only DB entries): c2 documented 0.500 → 0.558, **undocumented 0.442 → 0.834**; c1
documented 0.634 → **0.592**. Two causes, both in the training data:
(1) *undocumented = answer*: every validation answer is a train structure and 97.6 % of the e180
answers (1,000 of the 1,125 training queries) have no PMID and no COCONUT entry, against 22 % of
their window decoys — `log_n_pmid == 0 & in_coconut == 0` identifies the answer. Hidden-test
class-2 answers are documented by definition, so this rule promotes train-only decoys over the
truth; (2) *the spectral-depositor flag was unmasked*: `FusionFeaturizer.candidates()` applied
`exclude_std` but not `mask_spectral_std`, so under c2 the np_tune answers carried `dep_spectral`
0.976 vs 0.035 for decoys (the 006 leak rule, violated again; the pod evaluation had the same
hole, so the np_holdout +0.17 is not trustworthy either). Fixes: the featurizer now masks the
flags (`casmi/fusion.py`), the training parquet's c2 answer rows were masked
(`train_unmasked.parquet` keeps the original), and `scripts/train_fusion.py --documented-only`
drops queries with undocumented answers (147 of 1,125 remain: 123 np_tune + 24 e180);
`--folds K` gives out-of-fold scores instead of a 10 % holdout.

**Fusion v2 (`artifacts/models/fusion_doc`, documented-only, 5-fold, 15 leaves, 56 rounds, 8 s):**
out-of-fold MRR@25 c1 / c1s / c2 **0.890 / 0.872 / 0.882**; by split, np_tune 003-score
0.910 / 0.786 / 0.731 → fusion 0.900 / 0.879 / 0.891, e180 (24 queries) 0.665 → 0.839.
Importances: sim_gap 0.43, log_n_pmid 0.13, sim_z 0.08, log_n_syn 0.07, frag_share 0.045,
log_n_sid 0.045, frag_share_w 0.044, dep_np 0.027; dep_spectral 0.000 (masked). Caveat found
while checking: on documented np_tune windows the documentation counts alone rank the answer at
MRR 0.75 (log_n_pmid), 0.63 (n_sid), 0.60 (n_syn) — np_tune answers have a median of ~600 PMIDs
against 1 for decoys, so the +0.16 over the 003 score is mostly "trust documentation more", and
the LB class-2 level (≈ 0.18) says the hidden-test compounds are far less documented than
np_tune. `fusion_doc_nosid` (without n_sid / n_syn / n_cids): OOF c2 0.871. Honest judge: the
documented nplib subset and np_holdout, both running on a pod
(`artifacts/pod_fusion2/eval/*`), together with the v4 rerank on the same 300 queries.

**Leak-free fusion evaluated (2026-11-16, A100 pod without the volume, 2 GB of inputs uploaded in
81 s; `artifacts/pod_fusion2c/eval/fusion_pod_fusion_doc.json`):** `fusion_doc` (documented
answers only, flags masked), gpu3 + prior 0.1, 300 nplib / 125 np_holdout:
np_holdout c1 / c2 / c2e **0.886 / 0.827 / 0.819** (base 0.870 / 0.707 / 0.699);
nplib **0.551 / 0.453 / 0.239** (base 0.548 / 0.474 / 0.274). The gain on the np split is the
documentation prior weighted up (the OOF check showed the PMID count alone reaches 0.75 there);
on nplib the same weighting **loses 0.02 (c2) / 0.035 (c2e)**. Fails the "holds on both splits"
rule; not shipped. Lesson: a fusion trained on np_tune learns how documented np_tune compounds
are, and that does not transfer to doc-poor chemistry.

**Spectral-only fusion (`scripts/train_fusion.py --no-doc`, 22 features, all 1,125 queries, 5-fold
OOF):** c1 / c1s / c2 0.897 / 0.877 / 0.884 overall, but by split e180 0.92 / 0.93 / 0.94 vs
np_tune **0.70 / 0.49 / 0.41** (003 score 0.90 / 0.78 / 0.72; model alone ≈ 0.33 on np_tune c2).
Adding the documentation prior at ranking time (`casmi.fusion.with_prior`: z-scored booster
score + w · prior, `FusionConfig.prior_weight`) recovers np_tune c2 to 0.45 / 0.53 / 0.65 at
w = 0.1 / 0.3 / 0.6, still below 003's 0.72; `--balance-splits` (np_tune rows weighted ×8) changes
nothing (0.456 at w 0.1). Reading: the spectral features (sim_gap 0.74 of the gain) explain the
e180 answers but not np_tune's; on timsTOF NP spectra the model margin is weak and documentation
carries the split. Analog features are the next spectral signal to add (plan Step 1).

**Analog propagation (`meta/analog_plan.md`, approved 2026-11-16, all steps):** `AnalogIndex` now
records its library layout (`layout.json`), pads masks for external-library rows and takes
`exclude_ik14` (held-out structures' public spectra may not vote); `vote_features()` returns the
weighted Tanimoto, the Tanimoto to the best analog and the max over analogs. `FusionFeaturizer`
gained `an_vote`, `an_vote_rank`, `an_vote_gap`, `an_top1_tan`, `an_max_tan`, `q_an_max_sim`,
`q_an_n`, `q_an_shift` (zero without an index); the evaluator's `fusion` predictor,
`build_fusion_data.py` and `pipeline.build_ranker` take an `analog` dir (layout check against
the loaded library). `scripts/analog_diag.py` measures the ceiling (how similar the true
structure is to the analogs found; truth rank by model / prior / vote / model + w · vote). Pod job
`artifacts/pod_an1`: diagnostic + the 2026-11-14 `combined` ranker on 300 nplib / 125 np_holdout,
then the index over train + MassBank + GNPS and the fusion training data with analog features.

**Cleavage v4 rerank, same 300 nplib / 125 np_holdout queries (2026-11-16, A100 pod,
`artifacts/pod_fusion2c/eval/learned_pod_fwd4.json`):** gpu3 + prior 0.1 + v4 (fwd 0.15, frag 0.1,
≤ 45 heavy atoms, [M±H]): np_holdout c1 / c2 / c2e **0.880 / 0.727 / 0.719** (base 0.870 /
0.707 / 0.699; v3 0.874 / 0.715 / 0.707), nplib **0.577 / 0.511 / 0.291** (base 0.548 / 0.474 /
0.274; v3 0.559 / 0.490 / 0.280). On nplib by answer documentation (163 documented / 137
train-only): c2 documented 0.500 → 0.512 (v3) → **0.532 (v4)**, undocumented 0.442 → 0.463 →
0.486. Holds on both splits and on the test-like subset: **v4 replaces v3 in the next shipped
config** (`rerank_max_heavy` 45). Expected size: +0.02–0.04 on class-2 ranking, i.e. ≈ +0.02 on
the LB — not a submission on its own. `fusion_doc_nosid` (no n_sid / n_syn / n_cids): np_holdout
0.834 / 0.826, nplib 0.466 / 0.249 — still below base on nplib (documented c2 0.458 vs 0.500).

**Analog propagation, Step 0 ceiling diagnostic (2026-11-16, A100 pod, `artifacts/pod_an1/diag/`,
train-only index, proxy similarity, c2, 300 nplib / 125 np_holdout queries):** every query finds
the full 50 analogs (min proxy sim 0.3; median best proxy sim 0.88). Documented nplib answers
(163): an analog with Tanimoto ≥ 0.5 to the truth is among the 50 for **54 %** (≥ 0.7: 37 %), so
the ceiling passes the plan's 30 % gate — but the proxy does not rank them: the Tanimoto of the
*best-scoring* analog to the truth has median 0.19 and **corr(proxy sim, Tanimoto to truth) =
−0.10**. Truth MRR@25 in the window: model 0.442, model + 0.1 prior 0.518, vote alone 0.258,
prior alone 0.304, model + prior + 0.5 · vote **0.532** (+0.014). Where a ≥ 0.7 analog exists
(60 queries) the vote reaches 0.406 and the combo 0.598 vs 0.583; without one (75) the vote is
0.10. np_holdout (124 documented): model 0.295, prior alone **0.811**, model + prior 0.808, with
vote 0.814 — the np split is decided by documentation alone, which confirms it cannot judge
class-2 ranking. The 2026-11-14 `combined` ranker (vote + 0.1 prior, library hits first):
np_holdout 0.882 / 0.749 / 0.741, nplib 0.733 (c1_n 110) / **0.375 / 0.219** vs base 0.474 /
0.274 — the vote is not a ranker. Reading: the signal is there (half the queries have a close
relative in the library) and the proxy similarity (fragment / neutral-loss bins) is what loses
it; the exact modified cosine (Step 2) is the fix to test first, then the fusion learns how much
to trust `an_top1_tan` / `an_vote` from `q_an_max_sim`.

**Step 2, exact modified cosine (`analog_diag.py --exact 300`, same queries, run on the pod
alongside the build; `artifacts/pod_an1/diag_exact/`):** the 300 best proxy rows per query spectrum
re-scored with the modified cosine (shift = precursor difference). Documented nplib c2 (163):
vote alone **0.258 → 0.309**, model + prior + 1.0 · vote **0.518 → 0.557** (proxy: 0.525); where
a ≥ 0.7 relative exists (63) vote 0.484, combo 0.635 vs model + prior 0.588; without one (68)
unchanged (0.42). Best-analog Tanimoto to the truth median 0.19 → 0.23, corr(sim, Tanimoto)
−0.10 → +0.03: better, still weak — most top analogs are spectrally similar but structurally
unrelated, so the vote has to be learned (gated on `an_max_tan`-like evidence), not added.
np_holdout: 0.808 → 0.821 with the vote. Cost: 209 s for 425 queries (0.5 s/query) at 3 threads.
Decision: exact re-scoring on for every analog feature build from here; comparability weights
(`w_inst`, `ce_tau`) being swept next.

**Comparability weights (Step 2 sweep, pod, `artifacts/pod_an1/diag_{winst05,cetau20,w03_t40}`,
exact 300, index with CE / instrument family):** documented nplib c2 vote alone 0.309 → **0.357**
with w_inst 0.5 (0.355 with w_inst 0.3 + ce_tau 40; ce_tau 20 alone 0.310), but np_holdout vote
0.379 → **0.137** (0.229 / 0.409): the only timsTOF references are the drug-like e180 spectra, so
penalising other instruments removes the NP relatives exactly for timsTOF queries — the hidden
test's instrument. Combos unchanged (0.557 → 0.556 / 0.561 / 0.562). **Comparability weights stay
off**; the instrument-family match could become a fusion feature later, never a hard weight.

**Fusion variants on the pod query set (`artifacts/pod_an1/eval/`):** `fusion_mono` (all 1,125
queries, monotone documentation + library features): np_holdout 0.854 / 0.860 / 0.852, nplib
0.598 / 0.603 / 0.270 — the nplib c2 gain sits on undocumented answers (0.442 → 0.719; the
prior, which costs them 0.14 in the base, is down-weighted) while **documented answers stay at
0.504 (base 0.500) and documented c1 drops to 0.492 (base 0.634)**. `fusion_nodoc` + ranking-time
prior 0.3: np_holdout c2 0.518, nplib documented c2 0.470. Neither ships. Scoreboard on the
test-like subset (documented nplib c2, 163 queries): base 0.500, **v4 rerank 0.532**, fusion_doc
0.441, fusion_nosid 0.458, fusion_mono 0.504, nodoc + prior 0.470, old combined 0.403. Every
fusion trained on np_tune + e180 fails there: the training queries are either prior-decided
(np_tune) or drug-like and undocumented (e180). A fusion needs training windows that look like
documented NP-like class-2 queries.

**Fusion recipe change (2026-11-16, evening): test-like training windows.** `scripts/build_fusion_pool.py`
builds fusion rows from train structures in no validation split that look like hidden-test
class 2: documented (PubChem literature or COCONUT), NP-score ≥ the splits' threshold (0.45),
spectra from the non-timsTOF NP libraries, test adducts; under c2 their spectra leave the library
and their depositor flags are masked, under c1 the non-query spectra stay. Caveat: gpu3 trained
on these structures, so its similarity features are optimistic for the answer — the judge
(documented nplib, never seen by gpu3 or the fusion) will show whether the fusion over-trusts
them. New fusion feature `fwd_cos`: the cleavage model's cosine for the fragment-scored rows
([M±H] spectra, ≤ 45 heavy atoms; v4 is the one validated class-2 gain, +0.03 on documented
nplib). Pod job `artifacts/pod_an2`: analog index over train + external libraries → pool (800
structures, c2 + c1) and np_tune (c1 + c2) rows with exact analogs (300 re-scored rows),
analog-derived candidates and fwd_cos → `fusion_pool_mono` (monotone documentation) and
`fusion_pool_nodoc` (+ ranking-time prior 0.3) → evaluation on np_holdout + nplib with the
same featurizer settings.

**Analog features in the fusion training data (pod 1 result, 2026-11-16 19:45;
`artifacts/pod_an1/fusion/train.parquet`, np_tune + e180, c1 / c1s / c2, proxy similarity,
index over train + MassBank + GNPS, 2.1 s/query):** the strongest new feature is **`an_max_tan`**
— the candidate's maximum Tanimoto to any of the 50 spectral neighbours — answer median 0.62 vs
decoy 0.22 (np_tune c2), 0.58 vs 0.22 (e180 c2); the weighted vote itself separates far less
(0.17 vs 0.12). Retrained fusions, 5-fold OOF np_tune c2: documented-only **0.911** (0.891 without
analog features; 003 score 0.739), importances sim_gap 0.29, `an_max_tan` 0.22, log_n_pmid 0.15;
monotone-doc **0.862** (0.818 before), sim_gap 0.72, `an_max_tan` 0.05. `dep_spectral` on c2
answers is 0 (mask verified). Models `artifacts/models/fusion_an_{doc,mono}`; evaluated on pod 2
alongside the pool-trained variants. Pod 1 cost ≈ $5.6 (2.66 h A100) — CPU work; see the
compute note below.

**Compute (2026-11-16):** none of the evaluation / feature-build jobs use the GPU (models load on
CPU); the two A100 pods bought CPU time at $2.1/h. From here: Kaggle CPU notebooks (free, 4 cores,
30 GB, 12 h) or RunPod CPU pods with the volume for evaluations and builds; GPU pods only for
training. RunPod balance ≈ $6.5 at 19:20.

**Pool-trained fusion: the first validated class-2 gain (2026-11-16, pod 2 RTX PRO 4500,
`artifacts/pod_an2/`).** Training rows: 800 pool structures (documented, NP-like, non-timsTOF
train structures outside every split; 769 answers in the window) under c2 + c1, plus np_tune c1 +
c2, all with exact analogs (300 re-scored rows), analog-derived candidates and `fwd_cos` (v4);
451,505 rows, 894 queries, 43 min + 9 min to build. `fusion_pool_mono` (monotone documentation /
library features, 15 leaves, 182 rounds; importances sim_gap 0.56, sim_z 0.07, lib_cos 0.06,
log_n_pmid 0.05, sim_rank 0.04, frag_share 0.03, an_max_tan 0.017, fwd_cos 0.006). Evaluated
with the same featurizer settings on the 300 nplib / 125 np_holdout queries:

| | np_holdout c1 / c2 / c2e | nplib c1 / c2 / c2e (all 300) | documented nplib c1 / c2 / c2e (163) | undoc. nplib c2e (137) |
|---|---|---|---|---|
| base (gpu3 + prior 0.1) | 0.870 / 0.707 / 0.699 | 0.548 / 0.474 / 0.274 | 0.634 / 0.500 / 0.500 | 0.004 |
| + v4 rerank | 0.880 / 0.727 / 0.719 | 0.577 / 0.511 / 0.291 | 0.650 / 0.532 / 0.532 | 0.004 |
| fusion_an_doc (np_tune + e180, analog proxy features) | 0.908 / 0.908 / 0.900 | 0.672 / 0.523 / 0.283 | 0.690 / 0.523 / 0.519 | 0.001 |
| **fusion_pool_mono** | 0.858 / 0.844 / 0.836 | 0.858 / 0.600 / **0.408** | **0.868 / 0.626 / 0.617** | **0.159** |

Documented nplib c2 **0.500 → 0.626** (+0.126; v4 alone +0.032), c1 +0.23, np_holdout c2 +0.14
with c1 −0.012 (noise). The undocumented c2e column is the class-3 route: those answers are not
in the DB, and the analog-derived candidates recover them to MRR 0.159 (top-1 0.33 on the
undocumented set under c2e... recall@25 0.63 across all 300). Both plan gates met (≥ +0.05 on
documented nplib c2, no np_holdout loss) → **ships as 009** with v4, exact analogs, generation,
external libraries. Cost 2.9 s/query (c2) on 3 pod threads. What made the difference, in order:
training windows that look like the test (pool), analog features with exact similarity,
generated candidates, the forward model. Caveat: the pool answers were seen by gpu3, so the
fusion may over-trust `sim_*` on unseen chemistry — the nplib numbers above are the clean check
and say it still gains. `fusion_an_doc` (analogs, but np_tune + e180 training) confirms the
recipe matters: +0.02 on documented nplib against +0.126.

**Pod 2 remaining variants (2026-11-16 20:47; pod terminated 20:53, 2.0 h RTX PRO 4500 ≈ $1.4):**
`fusion_pool_nodoc` + ranking-time prior 0.3: np_holdout c2 / c2e 0.588 / 0.579, nplib 0.605 /
0.355 — the pool-trained spectral-only fusion keeps the class-3 gain but loses 0.26 on np_holdout
against `fusion_pool_mono`; documentation must be a learned (monotone) feature, not an add-on.
`fusion_an_mono` (np_tune + e180 training, proxy analog features): np_holdout c2 0.884, nplib
c2 0.656, c2e unfinished (pod ended) — without the documented split it cannot be read; the
earlier `fusion_mono` pattern (gain on undocumented answers only) makes it suspect.

## 2026-11-17 — submission 009 scored: 0.237 (008: 0.247)

Notebook v19 (v16–v18 died of memory growth: `FragmentScorer`'s default 50k-table cache, +100 MB
per molecule; fixed by a shared 256-entry cache, memory flat at 3.9 GB, 63 min for 400 molecules
at 9.25 s/molecule on 4 CPU cores). **Public LB 0.237 vs 0.247 for 008**, −0.010, inside the
≈ 0.035 noise but far from the validated +0.114 on documented nplib c2 (0.512 → 0.626) and the
+0.14 on np_holdout c2. The validation → LB transfer failed for the fusion exactly where the
2026-11-16 caveat said it could: the pool answers are structures gpu3 trained on, so `sim_gap` /
`sim_z` (importance 0.63) are optimistic for the answer in every training window, and the
fusion learned to trust them more than the hidden test allows. The documented-nplib judge did
not catch this because nplib structures are library compounds too: close analogs exist in the
libraries for most of them (54 % have a Tanimoto ≥ 0.5 neighbour), which the hidden test's
documented-but-unmeasured compounds need not have. What the point does not tell: whether the
class-3 route (generated candidates) or the analog features helped or hurt on their own; a
probe (009 with generation off, or analog features zeroed) would need another LB slot each.

## 2026-11-17 · Is the ranker a memoriser? MRR vs similarity of the answer to training chemistry

`scripts/novelty_analysis.py`: for the 300 nplib / 125 np_holdout evaluation queries, the max
Tanimoto (Morgan2/2048) of the answer to any split-0 training structure, and documented-only c2
MRR per bin (documented = PubChem literature or COCONUT; the undocumented answers are in the DB
only through train, so their c2 numbers are not test-like). **Validation chemistry is familiar:**
221/300 nplib answers (102/163 documented) and 90/125 np_holdout answers have a training
structure with Tanimoto ≥ 0.70.

| documented nplib c2, n = 21 / 40 / 56 / 46 | < 0.55 | 0.55–0.70 | 0.70–0.85 | ≥ 0.85 | all |
|---|---|---|---|---|---|
| learned gpu3 + prior 0.1 (003-style) | 0.28 | 0.51 | 0.53 | 0.58 | 0.50 |
| learned + v4 rerank | 0.30 | 0.57 | 0.53 | 0.60 | 0.53 |
| combined (analog vote + prior, no model) | 0.36 | 0.35 | 0.41 | 0.46 | 0.40 |
| fusion_an_doc (np_tune + e180) | 0.33 | 0.50 | 0.57 | 0.58 | 0.52 |
| **fusion_pool_mono (009)** | 0.35 | 0.60 | 0.64 | 0.76 | 0.63 |

Every model-based ranker scores novel answers (no training relative above 0.55) at 0.28–0.35
and near-duplicates of training structures at 0.58–0.76; the 009 fusion's +0.13 over the learned
ranker is +0.07 on novel answers and +0.18 on near-duplicates. The hidden test's no-hit molecules
earn ≈ 0.17 (EXPERIMENTS 2026-11-16, probe A) — the level of our novel bin, not of the familiar
bins that make up 87 % of the documented validation set. Reading: the contrastive model (and the
fusion trained on its scores) recognises chemistry it has seen relatives of; on new scaffolds it
is little better than the analog vote. The analog vote itself is flat across bins (it does not
use the model). Consequence for judging: report documented nplib c2 **on the < 0.70 bins**
(61 queries, SE ≈ 0.06) as the test-like subset; the ≥ 0.85 bin is where validation gains come
from and where the LB does not follow. Stand-in check the same night: the v19 submission scores
1.000 on the 364 stand-in molecules with a recoverable truth, so decoding/encoding and the
library route are correct; the inference/validation parity run (scripts/parity_test.py) is the
remaining bug check for the class-2 route.

**Islands of redundancy (2026-11-17, user's hypothesis, quantified):** within train, 39 % of the
271,945 structures have another training structure at Tanimoto ≥ 0.70 (10 % at ≥ 0.85); the
validation answers have one at **74 %** (nplib) / 72 % (np_holdout) — the splits were drawn from
the dense regions. Murcko scaffolds: 125k distinct among 272k training structures, 30 % of
structures in families of ≥ 10; the exact scaffold of a validation answer occurs in train for
85 % of np_tune / np_holdout / nplib answers (e180: 66 %), and 65 % of nplib answers belong to a
train scaffold family of ≥ 10 members. Training (`casmi/models/data.py`): one random spectrum per
structure, uniform over structures (e180-only ×0.5) — spectrum redundancy is neutralised,
structural redundancy is not (dense families supply positives in proportion to their size);
hard negatives are random DB isomers from the ±10 ppm window, not the structural near-relatives;
the 1 % monitoring holdout is a random structure split (its top-1 0.86 is inflated the same way
as validation). gpu3 cost 31 min / $0.26 on a 3090, so a redesigned training run is cheap.

**Inference/validation parity (2026-11-17 04:38, `scripts/parity_test.py`, Kaggle CPU kernel
`casmi26-parity`):** the Kaggle pipeline (`casmi.pipeline.run`, 009 cfg, `holdout_ik14` = the
evaluator's c2 masking) on the 425 evaluation queries written in test.parquet format, scored
with `casmi.metric` against the answers: **np_holdout 0.844 vs evaluator 0.844; nplib 0.601 vs
0.600.** The pipeline does exactly what the evaluator does — decoding, preprocessing, CE and
instrument plumbing, adducts, candidate DB, model, fusion, analogs, generation and the
submission encoding are all bug-free with respect to validation (the stand-in check gave 1.000
for the library route the same night). The validation → LB gap is therefore a property of the
data, not the code: see the novelty / redundancy analysis above. 5.6 s/molecule, 5.2 GB peak.

## 2026-11-17 · Family-aware contrastive training (gpu4_fam, gpu5_famneg)

Protein-style family holdout for the *model* (the library and analog index keep the families, as
the test does): `scripts/build_struct_meta.py` → `artifacts/train/struct_meta.parquet` (per
training structure: max Tanimoto to any validation answer, Murcko scaffold, family size);
`SamplerConfig` gains `struct_meta`, `exclude_val_sim`, `family_power`, `near_neg_frac`,
`holdout_by_family` (`casmi/models/data.py`, flags in `scripts/train_contrastive.py`). Both runs:
gpu3 recipe (`--n-hard 64 --lr 2e-4 --wd 0.05 --dropout 0.2 --peak-dropout 0.1`, 40k × 256),
`--exclude-val-sim 0.7` (11,722 structures = 4.4 % excluded; 252,186 train, 2,486 scaffold-family
holdout), RTX PRO 4500 at $0.72/h, 15 min each (22 ms/step), ≈ $0.20 each.

- **gpu4_fam**: exclusion only. Train loss 0.648, holdout loss 1.30, holdout top-1 vs 64 hard
  negatives **0.716** (gpu3 on its random holdout: 0.778).
- **gpu5_famneg**: exclusion + `--family-power 0.5` (positive weight = scaffold-family size^-0.5)
  + `--near-neg-frac 0.5` (32 of 64 negatives = the mass window's most similar structures;
  first-batch Tanimoto(neg, pos) mean 0.173 / max 0.415 vs 0.138 / 0.332 random). Holdout top-1
  0.588 — not comparable (its holdout negatives are the hard ones too).

Evaluation (Kaggle CPU, `casmi26-fam-eval`): learned ranker, prior 0.1 and 0.0, np_holdout +
nplib (300), c2 / c2e / c1, then `novelty_analysis.py` by similarity bin. Decision metric:
documented nplib c2 on the < 0.70 bins (61 queries) and the whole documented set (163, now
honest for these two models).

**Results (Kaggle CPU `casmi26-family-eval`, 05:41; learned ranker, 300 nplib / 125 np_holdout):**

| | np_holdout c1 / c2 / c2e | nplib c1 / c2 / c2e | nplib c2, prior 0 |
|---|---|---|---|
| gpu3 (random holdout; validation families in training) | 0.870 / 0.707 / 0.699 | 0.712 / 0.474 / 0.274 | 0.493 |
| **gpu4_fam** (families within 0.70 of a validation answer excluded) | 0.855 / 0.672 / 0.664 | 0.659 / **0.367** / 0.220 | 0.367 |
| gpu5_famneg (+ scaffold weighting, near-relative negatives) | 0.852 / 0.677 / 0.669 | 0.655 / 0.352 / 0.214 | 0.376 |

Documented nplib c2 by max Tanimoto of the answer to the model's training structures
(n = 21 / 40 / 56 / 46):

| | < 0.55 | 0.55–0.70 | 0.70–0.85 | ≥ 0.85 | all 163 |
|---|---|---|---|---|---|
| gpu3 | 0.28 | 0.51 | 0.53 | 0.57 | 0.50 |
| gpu4_fam | 0.26 | 0.45 | 0.45 | **0.37** | **0.40** |
| gpu5_famneg | 0.26 | 0.46 | 0.41 | 0.38 | 0.39 |
| gpu3 / gpu4_fam / gpu5_famneg, prior 0 | 0.24 / 0.27 / 0.24 | 0.33 / 0.28 / 0.30 | 0.47 / 0.39 / 0.37 | 0.52 / 0.31 / 0.31 | 0.42 / 0.33 / 0.32 |

Reading: (1) **a fifth of the documented-nplib score was family recall** — removing the
validation answers' relatives from training takes the ≥ 0.85 bin from 0.57 to 0.37 and the whole
documented set from 0.50 to 0.40 (prior 0: 0.42 → 0.33); the novel bin is unchanged (0.28 →
0.26), as it should be. The curve is now flat-ish (0.26–0.45): that is what the contrastive
model really does on chemistry it has not seen relatives of. (2) **Scaffold-family weighting
and look-alike negatives did not help** (0.39 vs 0.40; prior 0: 0.32 vs 0.33) at this training
budget — the sampling was not the limit. (3) The honest model level (0.33 without prior, 0.40
with) is still 2× the hidden-test no-hit estimate (≈ 0.17); the rest is the hidden set's
novelty / documentation distribution and DB recall (46 % of NP-like library compounds are not in
the 2.84M DB). Judge from now on: documented nplib c2 with the family holdout in training
(gpu4_fam-style models) — 0.40 is the number to beat; np_holdout c2 stays prior-dominated.

## 2026-11-17 · Idea 1 ceiling: a spectral network over the validation queries is mostly noise

`scripts/network_ceiling.py` on the 1,000 nplib structures (one spectrum each, pairwise modified
cosine with shift = mass difference, same ion mode, |Δ| ≤ 200 Da): 23,619 pairs ≥ 0.2. Queries
whose best neighbour's answer is a structural relative (Tanimoto ≥ 0.6): 33 % at cos ≥ 0.3 but
only **15 % of the documented queries** (12 % at cos ≥ 0.5, 5 % at 0.7); with a biotransformation
or isomer mass shift 11 / 6 / 3 %. **73 % of the pairs with cos ≥ 0.5 connect unrelated
structures** (Tanimoto < 0.3). On this bed, joint reasoning over the sample could touch ≤ 12 % of
the documented queries through edges that are wrong 3 times out of 4 — a ceiling of a few
hundredths at best. The hidden test may be richer in families, but it cannot be validated here;
idea 1 is demoted behind ideas 2 and 3 and ICEBERG/GLACIER (meta/ideas_plan.md).

**Idea 3 applicability (2026-11-17):** molecules with ≥ 2 distinct collision energies — stand-in
test 81 % (≥ 3: 35 %), np_holdout 58 %, np_tune 62 %, nplib 19 % (library spectra are mostly one
energy per structure); ≥ 2 adducts: test 27 %, np_holdout 68 %, nplib 38 %. The energy features
(`casmi/energy.py`) therefore matter for the test more than nplib can show; judge on np_holdout
and the multi-energy nplib subset. Fusion rebuild for the honest judge: model gpu6_fam_pool
(`struct_meta_pool.parquet`: 13,607 structures within 0.70 of a validation answer *or* a pool
structure excluded), pool (800 × c2/c1) + np_tune features built on Kaggle CPU, fusions
`fusion_fam_ce` / `fusion_fam_noce` (features with / without ce_*), evaluated on nplib /
np_holdout c2 / c2e with gpu6 — the same run re-judges analog propagation and generation on the
honest judge.

## 2026-11-17 · Idea 2 (diversity-aware slots) fails its gate

`casmi/candidates/slots.py` (maximal marginal relevance over the DB window, λ in SD units), learned
ranker gpu4_fam + prior 0.1, Kaggle CPU (`casmi26-div-eval`):

| λ | np_tune c2 | np_holdout c2 | nplib c2 / c2e | documented nplib c2 (163) | novel bin (< 0.55) |
|---|---|---|---|---|---|
| 0 | 0.697 | 0.672 | 0.367 / 0.220 | 0.402 | 0.261 |
| 0.25 | – | – | – | 0.401 | 0.261 |
| 0.5 | – | – | 0.362 / 0.218 | 0.398 | 0.252 |
| 1.0 | 0.694 | 0.668 | 0.359 / 0.215 | 0.394 | 0.242 |
| 2.0 | 0.690 | 0.659 | 0.348 / 0.207 | 0.380 | 0.238 |

Monotone loss with λ on every split and bin: the answer, when not first, is not hiding behind a
cluster of isomers of the top hypothesis; the score order among similar structures carries
information that the penalty throws away. Idea dropped (cfg `diversity` stays 0; code kept).

## 2026-11-17 · Track 4 step 1: the "who keeps the charge" model learns what the rules cannot

Labels (`scripts/build_proton_labels.py`, Kaggle CPU, 11 min): 400,000 family-honest training
spectra (structures within 0.70 of a validation / pool answer excluded) → **1,423,775 labelled
depth-1 cleavages** from 376,426 spectra (82 % positive mode); 77 % with exactly one side
observed, 23 % both. Rule baselines on the decisive rows: heavier side keeps the charge 0.49,
nitrogen side 0.42 (positive) / 0.53 (negative), basic-amine side 0.38 — the textbook rules are
coin flips on drug-like CID data (aryl / benzylic cations are common).
Model (`casmi/models/proton.py`, antisymmetric pairwise MLP over Morgan-1024 fingerprints of the
two fragments + mode / bond order / log CE; `scripts/train_proton.py`, 6 epochs, 10 min CPU),
holdout = whole Murcko scaffold families of the parent molecules (106,625 decisive rows):
**accuracy 0.93** (0.54 untrained, 0.91 after one epoch). The charge side is predictable from
local fragment chemistry across scaffolds. Model: `artifacts/models/proton_v1`.
Next: weight the fragment explainer's peak assignments by P(side keeps charge) (depth-1 cuts),
new feature `frag_charge`; first gate on the learned ranker's rerank (frag_weight 0.1) with and
without the model, then the fusion.

## 2026-11-17 · Track 4 step 2: cleavage-probability model (cleave_v1)

Labels (`build_proton_labels.py --all`, Kaggle CPU 13 min): **3,971,273 depth-1 cleavages** of
376k family-honest spectra, observed (a depth-1 ion ≥ 1 % of base peak) for 36 %; by bond order
single 40 % / double 17 % / triple 3 %; by collision energy 35–42 % at 20–40 eV, 13 % at 70 eV,
≈ 6 % ≥ 100 eV (depth-1 ions fragment further — the energy dependence idea 3 needs).
Model (`casmi.models.proton.CleavageProbModel`, symmetric pairwise MLP, same inputs as the proton
model; `scripts/train_cleave_prob.py`, 4 epochs, RTX PRO 4500, 7 min, ≈ $0.12), holdout = whole
scaffold families (383,585 cleavages): **AUC 0.895** for observed-vs-not (BCE 0.390 vs 0.655 for
the base rate), intensity MSE 0.67 on log1p(100·I); the "bond to a heteroatom" rule: 0.36.
Both factors of the factorised forward model now exist (proton_v1: which side keeps the charge,
0.93; cleave_v1: whether and how strongly a cleavage shows at this energy, AUC 0.90). Next: their
product as a depth-1 forward spectrum per candidate (`casmi/models/ffm.py`, feature `ffm_cos`),
judged on the candidate bench next to v4's `fwd_cos`.

**Proton gate (2026-11-17 10:01, Kaggle `casmi26-proton-gate`):** learned ranker gpu6 + prior
0.1 + v4 rerank (fwd 0.15, frag 0.1), 425 queries, c2 / c2e, with vs without the proton model
weighting the fragment explainer: documented nplib c2 **0.436 vs 0.438**, novel bin 0.270 vs 0.290
(n = 21), np_holdout 0.685 both — no measurable effect at this weight; the charge rule is right
(0.93) but, folded into frag_share_w at weight 0.1, not decisive. Side result: the v4 + fragment
rerank itself adds +0.034 on documented nplib (0.402 → 0.436) for the honest model. Decisive test
pending on the candidate bench (frag_charge, ffm_cos / ffm_share as separate features).

**Additive proton model = a learned basicity scale (2026-11-17 10:38):** logit = f(A) − f(B) with
one per-fragment network f (`ProtonAdditiveModel`, `train_proton.py --additive`, same labels and
scaffold-family holdout): **0.923** vs 0.927 for the full pairwise model. Charge retention is an
absolute per-fragment property to within the noise — the kinetic method at the scale of 1.4M
competitive dissociations. Consequence: basicity is computed once per fragment and any pathway
(depth 2, sequential) is decided by comparing numbers; P(A) = sigmoid(f(A) − f(B)) is the
two-state Boltzmann split with a learned temperature (CE enters f). Model:
`artifacts/models/proton_additive`. Next: compare f with xTB proton affinities on a sample; make
bond lability additive too; depth-2 simulator.

## 2026-11-17 · Candidate bench (no fusion): fragment features on the honest ranker's top-30

`scripts/bench_feature.py` on `artifacts/bench/cands.parquet` (gpu6 + prior 0.1, c2, 425 queries,
answer within the top 30 for 89 %). Documented nplib (163): base MRR@30 0.426; re-sorted by
z(score) + w·z(feature):

| feature | pairwise acc (answer > decoy, 242 windows) | best w | MRR@30 | novel bin (< 0.70; base 0.398) |
|---|---|---|---|---|
| frag_share_w | 0.714 | 0.25 | 0.456 | 0.436 |
| frag_share | 0.667 | 0.25 | 0.444 | 0.418 |
| frag_comp | 0.655 | 0.5 | **0.471** | 0.434 |

np_holdout is flat (0.802 → 0.803–0.808; prior-dominated). The plain explainer is worth +0.03 to
+0.045 on documented nplib when given its own weight; the complementary-pair feature is the best
of the three. Physics features (frag_charge, frag_share_p, ffm_cos, ffm_share, ce_*) on the same
bench: running.

**Physics features on the bench (2026-11-17 11:46; same windows, base 0.426 / novel 0.398):**

| feature | pairwise acc | best w | MRR@30 | novel bin | note |
|---|---|---|---|---|---|
| frag_charge (mean P side keeps charge) | 0.550 | – | ≤ 0.425 | ≤ 0.391 | alone: no signal, hurts with weight |
| frag_share_p (proton-weighted share) | 0.726 | 0.5 | 0.451 | 0.428 | ≈ plain frag_share_w (0.456 / 0.436) |
| **ffm_cos** (factorised forward, cosine) | **0.728** | 0.5 | 0.441 | **0.439** | highest pairwise accuracy of all |
| **ffm_share** (factorised forward, explained share) | 0.671 | 0.5 | **0.473** | 0.436 | ties frag_comp as best single feature |
| ce_order | 0.636 (81 windows) | – | 0.428 | 0.400 | few multi-energy queries in nplib |
| ce_low_share | 0.694 (91 windows) | – | 0.430 | 0.400 | idem |

Reading: the factorised forward model (proton × cleavage, depth 1, zero scaffold memory) is as
good a ranking feature as the best hand-made fragment feature and the best pairwise discriminator
on the bench; charge plausibility on its own does not discriminate (the explainer already picks
the plausible side for true and false candidates alike); the energy features cannot be judged on
nplib (19 % multi-energy) — their bed is np_holdout, which the prior dominates. Combinations: see
below. Laptop bench runs die of memory at ~250 queries and resume from checkpoints (18 parts).

**Combinations on the bench (same 163 documented nplib windows, weights picked in-sample so
slightly optimistic; base 0.426 / novel 0.398):** frag_comp 0.5 → 0.471; ffm_share 0.5 → 0.473;
frag_comp 0.5 + ffm_share 0.5 → **0.504** / novel 0.455; frag_share_w 0.25 + frag_comp 0.5 +
ffm_share 0.5 → **0.516 / novel 0.468**; all three plain fragment features → 0.486 / 0.440; all
three physics features → 0.481 / 0.428. The factorised forward model adds ≈ +0.03 on top of the
plain explainer (0.486 → 0.516) and the gain carries to the novel bin (+0.07 over base). These
are top-30 re-sorts of the honest ranker with no fusion and no retraining; the fusion's job is
only to learn these weights (and the whole-window application can also lift recall@30, 0.89).

**v4 forward cosine on the bench and combinations (Kaggle copy reproduces the laptop numbers to
±0.01):** `fwd_cos` (cleavage v4, trained with the validation families in its data) pairwise
0.774, MRR@30 0.498 at w 0.5, novel 0.470 — the strongest single feature. Combinations
(documented nplib, base 0.426 / novel 0.398): fwd 0.5 + frag_comp 0.5 → 0.516 / 0.468;
fwd 0.5 + frag_comp 0.5 + ffm_share 0.5 → 0.530 / 0.455; **fwd 0.5 + frag_share_w 0.25 +
frag_comp 0.5 + ffm_share 0.5 → 0.537 / 0.475**. Split-half check of the weight optimism (fit
the 4 weights on half the windows, test on the other half): +0.093 and +0.119 over base on the
test halves — the gain is real. The factorised forward model adds ≈ +0.02 on top of v4 and the
fragment features; v4's own novel-bin number is partly family recall (it saw the relatives).
Next: `ffm_*` into the fusion featurizer / pipeline, honest fusion with these features, then the
whole-window application.

**Collision-energy transfer and the parametric lability model (2026-11-17 12:03, RTX PRO 4500,
13 min, ≈ $0.16):** all cleavages at 40 ± 5 eV (1.46M rows, 37 % of the labels) held out of
training. Free `CleavageProbModel`: in-distribution AUC 0.887, **CE-transfer AUC 0.895** — the
model interpolates in energy without an explicit temperature. Parametric `LabilityModel`
(barrier E0 = e(A) + e(B) per bond, β(CE)·(μ(CE) − E0)): AUC 0.856 / CE transfer 0.869, intensity
MSE 0.76 vs 0.71 — the strict additive-barrier form costs ≈ 0.03 AUC. Bond lability is therefore
not a pure per-bond scale the way basicity is a per-fragment one: interactions between the two
halves matter (charge-directed cleavage: the barrier depends on where the proton sits). Next
variant: couple the barrier to the basicities, E0 = e(A) + e(B) + κ·g(f(A) − f(B)), which keeps
the energy transport while admitting the charge-direction effect. Models:
`artifacts/models/cleave_ce40/{free,param}`.

**Depth-2 simulator on the bench (2026-11-17 13:30; `ffm.predict(depth=2)`: the charged half of the
8 strongest depth-1 cleavages fragments again, decay 0.5):** ffm2_cos pairwise 0.732 (depth 1:
0.728), MRR@30 0.455 (0.441), novel 0.441 (0.439); ffm2_share 0.467 (0.473). Depth 2 adds a little
to the cosine and nothing to the explained share at this fixed decay; secondary ions come out
≈ 10× weaker than primaries, which is probably too weak at ≥ 40 eV — the decay should depend on
the energy (the parametric lability work). Kept as an option (depth 1 stays the default: faster).

**Coupled lability model (2026-11-17, two Kaggle CPU runs):** barrier = e(A) + e(B) + c(basicity
difference, sum) with the additive proton model frozen. Both runs failed to train the
observed/not head (AUC 0.66 then 0.74, BCE ≈ log 2) while the intensity head trained normally;
bounding the coupling inputs and initialising the temperature factor near 1 did not fix it. Not a
chemistry result — an optimisation problem in the shared (μ − E0) term; parked (the free
`cleave_v1`, AUC 0.90, stays the production cleavage factor). Revisit with separate scales for the
two heads or by fitting the coupling as a residual on top of the frozen free model.

## 2026-11-17 · Honest fusion rebuild (fusion_v2): 0.436 → 0.552 on the honest judge; gate passed, 010 shipping

Pod `s1b6o1m44jiywd` (RTX PRO 4500, 1 h 57 min ≈ $1.40; `scripts/pod_pipeline.py`, 3 pool shards +
np_tune in parallel, 2 trainings, 4 evaluation shards, `merge_evals.py`). Features with gpu6
(validation and pool families excluded from the model), all 47 features incl. `frag_charge`,
`frag_share_p`, `ffm_cos`, `ffm_share`, `ce_*`; `fusion_v2` (all) and `fusion_v2_nophys` (40 features,
no physics). Same 425 queries as everything today:

| ranker (gpu6) | nplib c2 (300) | documented nplib c2 (163) | documented novel < 0.70 (61) | documented top-5 | nplib c2e | np_holdout c2 / c2e |
|---|---|---|---|---|---|---|
| learned + prior 0.1 | 0.369 | 0.404 | – | – | 0.221 | 0.683 / 0.675 |
| learned + v4 rerank + frag | 0.392 | 0.436 | 0.415 | 0.66 | 0.238 | 0.685 / 0.677 |
| fusion_v2_nophys | 0.570 | 0.544 | 0.575 | 0.72 | 0.430 | 0.922 / 0.914 |
| **fusion_v2** | **0.570** | **0.552** | 0.551 | 0.72 | 0.421 | 0.918 / 0.910 |

Reading: the honest fusion lifts documented nplib c2 by +0.116 over the honest reranked model
(+0.148 over the model alone), with the novel bin moving as much as the rest (0.415 → 0.55–0.58:
the gain is not family recall). The physics features add +0.008 on the documented set inside the
fusion (ffm/charge vs the 40-feature ablation; the bench's +0.02 on top of fwd/frag shrinks when
the analog, prior and formula features are present) and are a wash on the novel bin (n = 21,
±0.1). np_holdout 0.92 is the documentation prior learned properly on np_tune (prior alone 0.81).
Gate (≥ 0.46 documented nplib c2, np_holdout ≥ 0.65) passed → **submission 010** = gpu6 +
fusion_v2 + physics + v4 + analogs + generation + external libraries, chain `ship010.sh`.

## 2026-11-18 · Substructure model (subform_v1): formula-annotated peaks -> bits, per-peak fragment supervision

Data (`scripts/build_subform_data.py`, local, 8 min; `prep_subform.py`): 717,856 family-honest
training spectra (no structure ≥ 0.70 Tanimoto to a validation / pool answer) of 252,787
structures; top-64 peaks below the precursor annotated with the true formula
(`casmi/annotate.py`); per-peak labels from depth-1 bridge cleavages of the true structure
(charged fragment + neutral piece, Morgan 1024 each). Coverage on 2,968 spectra
(`annot_coverage.py`): sub-formula explains 0.84 of intensity (decoy −0.4 Da: 0.01), depth-1
fragment 0.27; 2–4 sub-formulas fit a typical peak. Model (`casmi/models/subform.py`, 12.9M
params, 6 × 384 transformer over peak tokens + CLS): BCE on molecule Morgan2/2048 bits + BCE on
per-peak fragment bits. RTX 4090 community pod, 40k steps × 256, 20 min training, 27 min total
(≈ $0.40). Scaffold-family holdout (4,906 structures), true among ≤ 127 window isomers by bit
log-likelihood: MRR 0.17 (2k) → 0.77, top-1 0.685 (40k), still rising.

Gate (`evaluate.py --predictor learned`, gpu6_fam_pool + prior 0.1, c2, 425 queries; subform
score = within-window z of the mean log-likelihood, `subform_weight`):

| config | np_holdout c2 | nplib c2 | doc nplib <0.55 (21) | 0.55–0.70 | 0.70–0.85 | ≥0.85 | doc all (163) |
|---|---:|---:|---:|---:|---:|---:|---:|
| base (gpu6 + prior 0.1) | 0.683 | 0.370 | 0.252 | 0.454 | 0.445 | 0.384 | 0.405 |
| subform only (model 0) | 0.206 | 0.275 | 0.071 | 0.164 | 0.237 | 0.211 | 0.190 |
| base + subform 0.05 | 0.642 | 0.408 | 0.221 | 0.453 | 0.481 | 0.428 | 0.426 |
| base + subform 0.2 | 0.435 | 0.325 | 0.139 | 0.312 | 0.396 | 0.335 | 0.325 |

Reading: the gate fails. Alone the model is half the contrastive model on documented nplib
and worst on the novel bin (0.07); as a small additive term it helps the familiar bins
(+0.04) and not the novel one. The 0.77 holdout MRR does not carry to validation windows:
those hold up to thousands of candidates of several formulas, the holdout ≤ 127 and scored
under the true formula's annotation. Suspects, in order: cross-formula calibration (a wrong
formula's annotation still explains ~90 % of intensity, EXPERIMENTS 2026-11-15), the
size bias of a summed 2048-bit log-likelihood, and drug-like training chemistry.

**Diagnostics (2026-11-18, `windows_v1.parquet`, full scored c2 windows of the 425 queries; MRR@25
within the DB window only, no prior / library):** formula calibration costs the substructure
score ≈ 0.09 (log-likelihood, nplib: all window 0.355 → answer's formula only 0.443; np 0.182 →
0.282), the size bias is real (corr(log-lik, n_bits) = −0.64 per window; answer at the 33rd
bits percentile) and cosine / soft-Tanimoto scoring recovers part of it (0.399). But within the
answer's formula the model still trails gpu6 (0.443–0.466 vs 0.516), and the best mix
(z(gpu6) + 0.5 z(cosine)) adds only +0.02 (0.476 → 0.498; np 0.246 → 0.265). Verdict: not a
lever at this data scale; parked. The 0.77 training-holdout MRR was an artefact of true-formula
annotation and small candidate sets.

## 2026-11-19 · Model channel vs the reference FPNet (within-formula MRR)

`evaluate.py --predictor learned` (gpu6_fam_pool, prior 0.1, pool restricted to train ∪ COCONUT,
c2, `diag_windows`), truth rank by model score alone among window candidates of the truth's
formula:

| split | ours (gpu6_fam_pool) | reference FPNet f·z (their notes, sim10_s2, own np/nplib folds) |
|---|---|---|
| np_holdout (125) | 0.396 (median group 34) | 0.639 |
| nplib_holdout (299, truth in pool 273) | 0.549 (median group 16) | 0.739 |

Different query sets, so ±0.05 is not meaningful, but a 0.19–0.24 gap is: the model channel is
the bottleneck (pipeline c2: np 0.681, nplib 0.369). Decision: model work before any ranker work.

Calibration: gpu3 (relatives in training, like the reference's sid holdout) on the same runs:
within-formula np **0.463**, nplib **0.678** (pipeline c2 np 0.704 / nplib 0.474). Fair gap to
the reference: nplib −0.06 (different queries: ~noise), **np −0.18**: the deficit is on
multi-spectrum timsTOF molecules → meta/plan_set_model.md.

## 2026-11-19 · Set model (setfp_judge) and breakdown-curve agreement

**setfp_judge** (`casmi/models/setfp.py`, meta/plan_set_model.md): 17M params, d 384, 4 local +
2 joint layers, ≤ 6 spectra/molecule, emb + fingerprint (f·z) heads, gpu6 recipe and family
exclusion, 40k × 192, RTX PRO 4500 115 min (≈ $1.60 incl. 3 failed setups: apt hangs → tar
transfer). Holdout top-1 vs 64 hard negatives 0.833 emb / 0.777 f·z (gpu6 peak 0.68). Gate at
step 17k (within-formula MRR np / nplib): emb 0.398 / 0.530, f·z 0.396 / 0.541 vs gpu6 0.396 /
0.549 — no gain mid-training. Final gate: below.

**Breakdown-curve agreement** (`scripts/bench_ce_curve.py`): per candidate, concordance of
predicted (ffm = proton_v1 × cleave_v1, energy-conditioned) and observed intensity changes of
each matched depth-1 fragment across the energies of one adduct group. Same-formula windows of
the gpu6 diag run; defined for 37 np / 18 nplib queries. np: random 0.291, curve alone 0.376,
model 0.428, model + 0.25–0.5 × curve 0.430–0.432 (no gain; n = 37, SE ≈ 0.06). nplib (18): noise.
Signal exists but is redundant with the model score at this coverage.

**setfp_judge final gate** (within-formula np / nplib): emb **0.409 / 0.559**, f·z 0.400 / 0.555
vs gpu6 0.396 / 0.549 (+0.01, noise; target was +0.08 on np). Pipeline c2 (emb, prior 0.1): np
0.634 (gpu6 0.681), nplib 0.407 (0.369). Gate failed: joint reading of ≤ 6 spectra (390 tokens)
does not transfer to isomer discrimination. Next: merged-spectrum model (casmi/models/merged.py).

## 2026-11-19 — Merged-spectrum model (merged_judge): first real model-channel gain on np

All spectra of a molecule merged into one consensus peak list (≤ 96 ions; per ion: max/mean
intensity, share of spectra, m/z spread, energy of maximum, intensity–energy rank slope, polarity).
d256 × 4 layers (gpu6 size), set_k 9, family-excluded (struct_meta_pool, exclude_val_sim 0.7),
40k steps × 256, RunPod 80 min. Training check top-1 vs 64 hard negatives 0.78.

Within-formula MRR (model score alone, train ∪ COCONUT, c2):

| model | np_holdout (125) | nplib_holdout (273) |
|---|---|---|
| gpu6 | 0.396 | 0.549 |
| setfp | 0.409 | 0.559 |
| **merged** | **0.456** | **0.559** |
| reference FPNet | 0.639 | 0.739 |

Paired vs gpu6: np +0.060 (95 % CI +0.018…+0.105; 55 better / 33 worse), nplib +0.010
(−0.022…+0.043). Gate target np ≥ 0.48 not reached, but the gain is significant on np.
Pipeline c2 (prior 0.1, weights tuned for gpu6): np 0.657 (gpu6 0.681), nplib 0.395 (0.369):
the within-formula gain does not yet carry through the full ranking on np.

## 2026-11-19 — Merged model + fingerprint-bit head (mergedz_judge): no gain; prior sweep

Same setup as merged_judge plus the f·z head (2048 Morgan bits, BCE + ranking over the hard
negatives). Within-formula MRR np / nplib: emb 0.459 / 0.565, fz 0.427 / 0.543, sum 0.466 /
0.551 (merged 0.456 / 0.559, gpu6 0.396 / 0.549). The bit head alone is worse than the embedding
and adds nothing on top (the reference predicts 10,226 bits of several fingerprint types).

Prior-weight sweep, pipeline c2 (np / nplib): gpu6 0.1 .681/.369, 0.2 .728/.336, 0.3 .738/.304;
merged 0.1 .657/.395, 0.2 .714/.359, 0.3 .731/.315. Both models gain equally from the prior on
np, so the np pipeline score mostly measures the prior; model work is judged on within-formula
MRR from now on (user decision, meta/decisions.md).

## 2026-11-19 — Extra adducts (mergedz_alladd): no gain

mergedz + 356k spectra in other singly charged adducts (mostly dimers, monomer view: precursor
re-centred on [M+H]+ / [M-H]-, peaks above it dropped; +5.4k structures), own family-exclusion
filter (artifacts/train_alladd/struct_meta_pool.parquet). Within-formula MRR emb np 0.448,
nplib 0.559 (mergedz 0.459 / 0.565): no gain. Public labelled data is exhausted
(MassBank/GNPS +0.5 % structures); the simulated-COCONUT prototype is paused (decisions.md).

## 2026-11-19 — Frozen DreaMS + adapter (dreams_judge): weaker on timsTOF, best on negative mode

DreaMS ssl_model (own port, casmi/models/dreams.py) frozen; per spectrum [precursor token, mean
peak token] (2048) cached for the 2.04M training spectra (20 min on an RTX PRO 4500); adapter
d512 × 2 layers over a molecule's ≤ 9 spectra + conditioning, InfoNCE vs MolEncoder, 64 hard
negatives, family-excluded; 40k steps in 18 min. Run cost ~$0.50 (+ $4.70 lost to a stalled
upload on the first attempt; runpod_train now has rsync I/O timeouts).

Within-formula MRR np / nplib: dreams 0.368 / 0.556 (gpu6 0.396 / 0.549, mergedz emb
0.459 / 0.565). By query polarity (np / nplib):

| | pos only | neg only | both |
|---|---|---|---|
| mergedz | 0.438 / 0.567 | 0.488 / 0.617 | 0.473 / 0.505 |
| dreams | 0.379 / 0.541 | **0.524 / 0.641** | 0.340 / 0.504 |

Not the expected pattern: DreaMS (pretrained positive-mode only) is best on negative-only
queries and weakest on positive timsTOF (np) and two-polarity molecules. Ensembles: merged + dreams
np −0.034 (CI −0.068..−0.002), nplib +0.011 (n.s.); gpu6 + dreams nplib +0.027. Reading: the
gap is on timsTOF positive spectra (instrument domain; DreaMS's GeMS is mostly Orbitrap) and in
combining polarities (the adapter only sees per-spectrum summaries; merging peaks did better).

## 2026-11-20 — DreaMS partial fine-tuning (dreams_ft1, dreams_ft3): no gain over frozen

Warm start from dreams_judge; last k ∈ {1, 3} backbone layers + final LayerNorm trainable
(backbone lr 3e-5, adapter lr 5e-5), lower layers frozen and run without autograd; DreaMS inputs
built live from the augmented library spectra (int jitter 0.3); batch 128, 20k steps
(~77 / 100 min on an RTX PRO 4500). Cost ~$2.20 for both. Train loss fell well below the frozen
run (0.37 / 0.33 vs 0.42); the monitoring holdout stayed in the frozen run's noise band.

Within-formula MRR np / nplib: frozen 0.368 / 0.556; ft1 0.383 / 0.557; ft3 0.385 / 0.550
(mergedz emb 0.459 / 0.565). Paired vs frozen: ft1 np +0.015 (CI −0.010..+0.040), nplib +0.001;
ft3 np +0.017 (−0.015..+0.048), nplib −0.006; ft3 vs ft1 np +0.002, nplib −0.007. Rank
correlation with the frozen model 0.94–0.96. Reading: unfreezing more layers adds training fit,
not holdout quality; the DreaMS route stays ~0.07 np below the merged model.

## 2026-11-20 — Merged + DreaMS hybrid (merged_hybrid) vs control: no np gain

Each merged token gets the intensity-weighted mean of the frozen DreaMS states of its source
peaks (≤ 9; DreaMS run live on each spectrum's top-64 peaks, the merge's own peaks), projected
and added to the peak embedding; mean precursor-token state added to CLS. Projections
zero-initialised, warm start from mergedz_judge, 12k steps lr 1e-4 (0.29 s/step, 60 min).
Control: identical warm start and recipe without DreaMS (0.13 s/step). Merge output verified
identical to the previous code on 400 training molecules. Cost ~$1.

Within-formula MRR np / nplib: mergedz 0.459 / 0.565; control 0.456 / 0.572; hybrid
0.453 / 0.585. Hybrid vs control: np −0.003 (CI −0.032..+0.026), nplib +0.013
(−0.008..+0.035); vs mergedz nplib +0.021 (−0.002..+0.043). Inference 416 vs 219 ms/query.
Reading: continued training alone is flat (merged model converged); DreaMS features add at most
a small nplib gain and nothing on timsTOF np. Not adopted; DreaMS route closed for now.

## 2026-11-20 — Within-formula error analysis (mergedz_emb; scripts/analyze_isomers.py)

Fingerprint resolution is not the limit: on np no answer has a same-formula candidate with
identical Morgan-2/2048 bits (nplib 16 % of queries, ceiling MRR 0.933; Morgan-3/4096 + atom
pairs separate all of those twins). Misses are not near-duplicates either: Tanimoto(top wrong,
answer) < 0.5 in 69 % of np misses (nplib 56 %), 0.8–1 in 3.5 % (15 %); top wrong shares the
answer's Murcko scaffold in 14 % of np misses (nplib 46 %); 37 / 85 np misses rank > 10.
The hard core is nitrogen-free (CHO) molecules: np MRR 0.250 (62 queries, median 83
same-formula candidates) vs 0.666 with N (63, median 18); at equal pool size (11–40
candidates) 0.26 vs 0.70 (nplib 0.37 vs 0.50).

## 2026-11-20 — Classic fragment assignment baseline; QM smoke test

Greedy MetFrag-style assignment (casmi.fragment share_w, no learning) on the gate windows
(diag_frag): within-formula np / nplib — single cleavage 0.369 / 0.573, up to two cleavages
0.401 / 0.552 (mergedz two-tower 0.459 / 0.565). CHO-only np: classic 0.197, two-tower 0.250.
QM smoke (scripts/qm_smoke.py; GFN2-xTB single points on MMFF geometries via tblite built from
source; cleavage cost = hydrogenolysis energy of each depth-1 cut): 24 CHO np queries (≤ 24
heavy atoms), answer + 4 top two-tower rivals: plain assignment 0.556, xTB-weighted 0.563 for
every T (two-tower 0.285 on these rivals). No signal from neutral bond-strength energies;
charge-directed (protonated) energetics untested.

## 2026-11-20 — Peak-to-fragment cross-attention model v2 (peakatom_v2): np +0.085

Design meta/plan_peakatom.md. Merged-encoder peak states (warm start mergedz_judge) attend to the
candidate's single-cleavage fragments (GIN atom states pooled per fragment, ≤ 128) with an
attention bias from explicit peak / fragment-ion mass matches (7 H-shift channels, 10 ppm /
3 mDa); standalone score (v1, a zero-initialised correction to the two-tower score, was stopped
after 500 steps: on training molecules the two-tower model is already 94 % right, little
signal). Training: listwise CE over the positive + 15 hardest (by two-tower) of 23 window
negatives, plus the two-tower loss; 20k steps, batch 64, 90 min on an RTX PRO 4500 (~$1.10).
Holdout top-1 among 16 (last 21 checks): two-tower 0.872, peak-fragment 0.910. Ablation at
step 1.5k: mass matches off 0.875 → 0.500, intact-molecule token alone 0.266 (no shortcut).

Within-formula MRR np / nplib (same windows):

| | np | nplib | np CHO / N | nplib CHO / N |
|---|---|---|---|---|
| mergedz two-tower | 0.459 | 0.565 | 0.250 / 0.666 | 0.469 / 0.679 |
| classic assignment (2 cleavages) | 0.401 | 0.552 | 0.197 / 0.602 | 0.409 / 0.725 |
| peak-fragment alone | 0.544 | 0.598 | 0.291 / 0.793 | 0.485 / 0.733 |
| two-tower + peak-fragment / scale | 0.544 | **0.630** | 0.329 / 0.756 | 0.526 / 0.756 |

Paired vs mergedz: peak-fragment np +0.085 (CI +0.021..+0.147), nplib +0.033 (−0.012..+0.078);
combined np +0.085 (+0.047..+0.126), nplib +0.066 (+0.034..+0.098). Pipeline c2 (prior 0.1):
np 0.657, nplib 0.479 (merged_control 0.662 / 0.396). 815 ms/query on CPU (two-tower 219).
First model change since the merged model to clear both splits.

## 2026-11-20 — Peak-fragment scaling: bigger model (A) and more decoys (B): no gain over v2

Both warm-started from mergedz_judge, 3 h time-capped schedules, fixed holdout batches. A: 4 cross
layers + peak self-attention after each, 6 GIN layers (7.3M new params, 0.40 s/step). B: v2
architecture, 31 hardest of 47 window decoys per example (0.35 s/step). Both stopped early
(A ~17k, B 18k steps, before the cosine decay) when the shared 20 GB pod volume filled up
(partial molstore builds of runs C/D + an old dreams_cache; checkpoints saved there failed);
checkpoints intact, so these are undecayed models.

Within-formula MRR np / nplib (peak-fragment alone; combined with two-tower):
v2 0.544 / 0.598; 0.544 / 0.630 — A 0.537 / 0.608; 0.552 / 0.632 — B 0.535 / 0.608; 0.564 / 0.631.
Paired vs v2: every difference within ±0.02, all CIs include 0 (B combined np +0.020,
−0.015..+0.055). CHO-only np combined: v2 0.329, A 0.341, B 0.329. Reading: neither capacity
nor more decoys is the bottleneck at this scale (caveat: undecayed); the np gate (125 queries)
resolves ±0.04.

## 2026-11-20 — Assignment mechanisms: Sinkhorn (C) and reverse attention (D) on the v2 recipe

Same recipe as v2 (warm start mergedz_judge, 20k steps, 16 candidates, batch 64), fixed holdout
batches, precomputed graph store (casmi/models/molstore.py). C: Sinkhorn assignment (3 rounds per
cross layer, fragment capacity 2, unexplained unlimited; no new parameters). D: reverse
cross-attention per layer (fragments attend to peaks + an "absent" token, transposed mass bias)
and a score head that also reads the mean fragment state (+1.7M params). Training holdout lead
over two-tower (top-1 of 16): C +0.046, D +0.055 (v2 ~+0.04, other holdout batches).

Within-formula MRR (np / nplib; CHO-only np / nplib):

| | alone | combined | combined CHO |
|---|---|---|---|
| v2 | 0.544 / 0.598 | 0.544 / 0.630 | 0.329 / 0.526 |
| C Sinkhorn | 0.499 / 0.596 | 0.525 / 0.629 | 0.290 / 0.530 |
| D reverse | 0.565 / 0.620 | **0.565 / 0.650** | 0.354 / 0.543 |
| C+D z-ensemble | 0.579 / 0.628 | 0.553 / 0.638 | 0.339 / 0.532 |

Paired vs v2: C alone np −0.045 (CI −0.090..−0.002), combined −0.019 (n.s.); D +0.019..+0.022 on
all four (combined np +0.021, −0.011..+0.055; nplib +0.019, −0.003..+0.043), not significant
individually but consistent; C+D ensemble no better than D. C vs D overlap: rank correlation
0.93 / 0.88. Pipeline c2 (prior 0.1): D np 0.687 / nplib 0.481 (v2 0.657 / 0.479).
Reading: the Sinkhorn capacity hurts on timsTOF np (training holdout did not predict it);
fragments looking for their own ions (D) is the best variant so far. Submitted as 019 (D),
020 (C); 021 = E (D + Sinkhorn).

## 2026-11-20 · Training-free fragment-count model + bond-propensity table (plan_formula_density 1b/1c)

`scripts/count_model.py` (no training): fragments of <= 2 cleavages, one unit per fragment split
over H shifts (fixed prior) x isotope envelope; score = cosine(observed sqrt intensities, sqrt
predicted counts). `scripts/build_bond_table.py` -> `artifacts/cleave/bond_table.parquet`
(60k family-honest training spectra, 34 s): observed rate per bond key (L0/L1/L2 with backoff,
`casmi/bondtable.py`); aromatic C-C ring opening 4.9 %, aliphatic C-C ring 13 %, C-C bridge 29 %,
C-N bridge 52 %. `cos_bond`: fragment weight = prod over boundary bonds p_b (ring bond sqrt).
Within-formula gate (peakatom_D windows, 398 queries), MRR np / nplib:

| score | np | nplib | np CHO | nplib CHO |
|---|---|---|---|---|
| two-tower (sim_tt) | 0.447 | 0.559 | 0.248 | 0.457 |
| peak-fragment D (sim_pf) | 0.565 | 0.620 | 0.339 | 0.503 |
| D combined (sim) | 0.565 | 0.650 | 0.354 | 0.543 |
| presence/absence share | 0.361 | 0.564 | 0.184 | 0.460 |
| counts, uniform (cos) | 0.320 | 0.510 | 0.152 | 0.401 |
| counts, depth 1 only | 0.386 | 0.568 | 0.203 | 0.453 |
| **counts x bond table (cos_bond)** | **0.449** | **0.586** | 0.230 | 0.477 |
| cos_bond + survival factor | 0.370 | 0.517 | 0.155 | 0.386 |
| sim + cos_bond (z-sum) | 0.574 | 0.653 | 0.381 | 0.557 |

Uniform counting is worse than presence/absence (all ring openings at full weight); the bond
table lifts it by +0.13 / +0.08 to two-tower level (cos_bond − sim_tt: np +0.002 (−0.067..+0.067),
nplib +0.031 (−0.024..+0.088)) without any trained model. Added to D: +0.010 / +0.004, noise.
The survival factor (prod of 1 − p over internal bonds) hurts. Per bucket: the count model does
not win on low-margin (hard) queries (np low-margin tercile 0.244 vs D 0.460), so a difficulty
gate towards it has nothing to switch to yet; learned/physics top-1 agreement is a strong
confidence signal (MRR 0.90 when they agree vs 0.45).

## 2026-11-20 · Count model: CE barriers, CE-series trend, CE inference, survival (plan 1d)

Bond counts binned by energy per vibrational mode x = CE · m_N2/(m_N2 + M)/(3N − 6)
(`artifacts/cleave/bond_table_x.parquet`, 200k family-honest spectra): every bond type's
observed rate rises with x (C–N bridge 0.11 → 0.55 plateau, aromatic C–C ring 0.01 → 0.11).
`scripts/fit_bond_barriers.py`: P_obs = c + (s − c)(1 − exp(−A e^(−E/x))) per key, hierarchical
backoff; barriers C–O 3.8 < C–N 6.0 < C–C bridge 17 < aliphatic C–C ring 25 < aromatic C–N 36 <
aromatic C–C 45 < C–Cl 120 (meV/mode). Gate (398 queries, within formula, np / nplib):

| score | np | nplib |
|---|---|---|
| counts x pooled bond table (cos_bond, 200k table) | 0.455 | 0.594 |
| counts x barriers at the spectrum's CE (cos_barrier) | 0.458 | 0.590 |
| counts x barriers, CE hidden and inferred (cos_infer) | 0.456 | 0.588 |
| counts x barriers x survival (independent bonds) | 0.417 | 0.529 |
| D combined (sim) | 0.565 | 0.650 |
| sim + cos_barrier | 0.583 | 0.649 |
| sim + cos_infer | 0.595 | 0.652 |

- Energy rescaling per spectrum: no gain over the pooled table.
- CE inference (the top-5 candidates by pooled score vote on x per spectrum, all candidates
  scored at it): costs nothing vs the true CE; recovered x tracks the truth by bin (median x_hat
  2.8 / 6.9 / 12.8 / 17.3 / 23.2 for true 0–5 / 5–10 / 10–20 / 20–40 / > 40), compressed at the
  top (log corr 0.35, 878 np spectra). sim + cos_infer − sim: np +0.030 (−0.014 .. +0.076).
- CE-series trend score (per-peak correlation of observed vs predicted share across the CE
  series, 107 queries with >= 2 CEs): no gain (counts + trend np +0.018, nplib −0.044; on top
  of D negative). Without survival the predicted large-fragment share *rises* with CE (wrong
  direction); with survival (prod over internal bridge bonds of 1 − p, over same-ring bond pairs
  of 1 − p_i p_j) the direction is right but far too strong (independent bonds compound) and
  every score drops. Next: competing-channel kinetics instead of independent survival.
- Note: the overall-table rows for trend alone are inflated (all-NaN queries tie at rank 1);
  read trend only on the CE-series subset.

## 2026-11-20 · Count model: competing-channel survival, charge retention; physics pipeline

Same gate (398 queries, within formula, np / nplib; artifacts/cmp/count_comp.parquet):
counts x barriers 0.458 / 0.590; + competing-channel survival S = exp(−Σ internal k_b(γx)),
ring pairs sqrt(k_i k_j): γ 0.3 0.431 / 0.527, γ 0.5 0.397 / 0.499, γ 0.7 0.379 / 0.488 (worse the
more energy the fragment keeps; best = none); + charge retention (2 P(keeps charge), proton_v1)
0.447 / 0.582; survival 0.5 + charge 0.396 / 0.501. Barriers fitted on observed cleavages already
contain further breaking, so explicit survival double-counts it. Neither ships.
Physics pipeline: `casmi/physics.py` (PhysicsScorer, equal to the gate harness to 1e-9,
tests/test_physics.py), `casmi/candidates/physrank.py` (library hits, then the mass window:
<= 400 candidates by depth-1 physics score, top 40 re-scored at depth 2), pipeline cfg
`{"ranker": "physics", "bond_table": "cleave/bond_table_x.parquet"}`. 15 parity molecules:
4.4 s/molecule, 4.1 GB. ProtonScorer fingerprint cache was 200k x 1024 floats (0.8 GB per
process): now a parameter (5,000 in multi-process / pipeline use).

## 2026-11-20 · 022 physics-only on the LB; bond-stability GNN

- **022 (physics only, no learned ranker): public LB 0.256** (021 peak-fragment E 0.290, 016b
  fusion stack 0.259, 008 0.247). Kaggle runtime 4.15 s/molecule.
- **Bond-stability GNN** (`casmi/models/bondgnn.py`, `scripts/train_bond_gnn.py`, RunPod 33 min):
  per-bond barrier E_b and plateau s_b from a 4-layer GIN (189k params), Boltzmann form kept,
  ring opening q_i q_j. Data: 376k family-honest spectra, 228,825 molecules, 13.8M observations
  (`scripts/build_bond_events.py`), 10 % of structures held out. Held-out NLL per observation
  0.2715 vs 0.322 for the bond table + barriers refitted on the training molecules (−15.8 %;
  base rate 0.423). Within-formula gate: no ranking gain (physics np 0.454 vs 0.458, nplib 0.597
  vs 0.590; on top of D np −0.023, nplib +0.011, all CIs include 0). Better bond probabilities
  do not move the ranking; the scoring rule is the next suspect (likelihood score, running).

## 2026-11-20 · Count model: likelihood scoring rule (user's priority 4) — worse than cosine

Score = intensity-weighted log-likelihood of the observed peaks under the candidate's predicted
spectrum (predicted counts as a density over m/z, mixture with a flat background ε), so both
unexplained observed peaks and predicted-but-absent peaks cost. Gate (398 queries, within formula),
ε ∈ {0.05, 0.2, 0.5} × peak weights √I / I, table and GNN bond probabilities: every setting below
cosine; best ε = 0.5 (most background tolerance): table np 0.434–0.440 / nplib 0.557–0.566 vs
cosine 0.458 / 0.590 (ll_bar_e0.5_a0.5 − cos_barrier: np −0.024 (−0.057 .. +0.009), nplib −0.033
(−0.057 .. −0.009)); GNN ε 0.5 np 0.445 / nplib 0.582 vs 0.454 / 0.597. Reading: many observed
peaks are unexplained by every candidate (rearrangements, adduct ions, noise); under a likelihood
they dominate with near-equal penalties and drown the isomer differences. Kept as an option
(`_LL`), off by default. Next: ion variants for those peaks (adduct cations, rearrangement
losses, counted H-shift prior: scripts/build_variant_table.py -> artifacts/cleave/variants.json).

## 2026-11-20 · Count model: counted ion variants (H shift, adduct cations, losses) — flat

`scripts/build_variant_table.py` (100k family-honest spectra, all Na/K spectra included) ->
`artifacts/cleave/variants.json`: H-shift distribution per cut key (62 keys; positive mode peaks
at k = −1 0.33, negative at k = +1 0.33), Na+ cation share 0.29 / K+ 0.04, rearrangement losses
after an observed ion CO 0.235 / 2CO 0.076 / H2O 0.136 / CO+H2O 0.097 (chance at +0.05 Da
control 0.1–0.4 %), precursor losses CO 0.026 / H2O 0.050. Gate (398 queries, within formula):

| score | np | nplib | np CHO | nplib CHO |
|---|---|---|---|---|
| cos_barrier | 0.458 | 0.590 | 0.234 | 0.475 |
| + counted H prior | 0.456 | 0.595 | 0.243 | 0.487 |
| + adduct cations | 0.453 | 0.593 | 0.224 | 0.480 |
| + losses | 0.455 | 0.583 | 0.237 | 0.482 |
| all three | 0.459 | 0.595 | 0.220 | 0.489 |
| D + cos_barrier | 0.583 | 0.649 | 0.394 | 0.549 |
| D + all three | 0.573 | 0.668 | 0.392 | 0.563 |

All differences within ±0.02 with CIs across 0 (D + all three − D: np +0.008, nplib +0.019
(−0.015 .. +0.052)). Variants explain more peaks but for all candidates alike; within-formula
discrimination unchanged. The early CHO gain of losses (225 queries) did not hold.

## 2026-11-21 — Fragment caps: selection by physics weight (physics scorer, peak-fragment models)

- **Peak-fragment models (D, E, F, G, D2): 128 depth-1 fragments in enumeration (bond-index) order.**
  79 % of 40–80 heavy-atom molecules exceed 128. New option `PeakAtomConfig.frag_select` /
  `train_peakatom.py --frag-select`: intact molecule + ion-sized fragments by physics weight (product
  of barrier-table p_b over boundary bonds at the default energy). D's weights with the new selection
  at inference only (`peakatom_Dsel`, not retrained), within-formula vs D: alone np −0.043 (−0.081 ..
  −0.004), nplib −0.027 (−0.048 .. −0.006); combined np −0.014 (−0.035 .. +0.006), nplib −0.019
  (−0.037 .. −0.003). Full window c2: np 0.678 / nplib 0.467 (D 0.687 / 0.481). Off-distribution for
  a model trained on enumeration-order sets; D2 is being trained with the selection.
- **Physics scorer: 6,000 depth-2 fragments in enumeration order.** Runtime (8,429 gate candidates):
  capped candidates 1.1 % of candidates, 10 % of time (0.4 s median vs 0.035 s for <= 30 heavy atoms);
  the time is dominated by queries with many candidates, bounded by physics_top = 64 in the pipeline.
  `PhysicsScorer(frag_select=True)` / `count_model.py --frag-select` (pool 30,000, keep the top 6,000
  by weight): 0.5 % of candidates change, within-formula cos_vAll np −0.004 (−0.012 .. 0), nplib
  +0.001; 4 rank changes in 19 queries with a capped candidate. No effect; kept off.
- **Weight coverage** (300 largest test candidates, 99 with > 6,000 fragments, uncapped max 24,099):
  share of the ideal top-6,000 weight kept — enumeration order 0.901 median (min 0.641), 30k pool +
  weight selection 1.000. A bond-count enumeration order (bridge 1, ring opening 2; user idea) kept
  0.901 (min 0.630) at twice the time: p_b varies by orders of magnitude, so the number of broken bonds
  is a weak proxy. Not kept.

## 2026-11-21 — D2: physics cosine with learned per-fragment corrections (dropped)

- Run 5 (`--reverse --d2 --frag-select --w-fwd 0.5`, 20k steps, RunPod ~$1.35); cos ≤ 1 guard never fired.
- Held-out training metrics at 20k: cross CE 0.241 vs D 0.212, top-1 0.912 vs 0.922 (behind at every checkpoint).
- Within-formula gate (c2, 300 queries/split), paired vs D:
  - alone: np −0.028 (−0.081 .. +0.023), nplib −0.007 (−0.038 .. +0.023)
  - combined: np −0.036 (−0.066 .. −0.007), nplib −0.029 (−0.054 .. −0.007)
  - full window: np 0.694 / nplib 0.459 vs D 0.687 / 0.481.
- Verdict: the physics cosine as the model's score costs accuracy; the free per-fragment model (D) is better. Dropped; no GNN-barrier variant. Physics stays as a separate rescore term (023).
- Fix found on the way: `collate_mols(..., d2=True)` keeps edge fields when a batch has no parsable molecule (b198e51).

## 2026-11-21 — Dphys: D + physics-ranked fragments + physics log-weight input (not better)

- `--reverse --frag-select --frag-logw`, otherwise D (init mergedz_judge, 20k steps, seed); RunPod 2 h, ~$1.45. Checkpoint `artifacts/models/peakatom_Dphys` (run dir was peakatom_Dfs).
- Held-out training metrics: faster early (step 2k CE 0.299 vs D 0.337), level from ~4k; at 20k CE 0.218 vs 0.212, top-1 0.925 vs 0.922. Training CE lower throughout (0.201 vs 0.203 at the end).
- Within-formula gate (398 queries; physics = stored cos_vAll from count_var, joined per candidate, reproduces D + physics 0.573 / 0.668):

| | np | nplib | np CHO | nplib CHO |
|---|---|---|---|---|
| D alone (sim_pf) | 0.565 | 0.620 | 0.339 | 0.503 |
| D combined (sim) | 0.565 | 0.650 | 0.354 | 0.543 |
| D + physics (023) | 0.573 | 0.668 | | |
| Dphys alone | 0.529 | 0.631 | 0.331 | 0.540 |
| Dphys combined | 0.545 | 0.652 | 0.334 | 0.557 |
| Dphys + physics | 0.548 | 0.673 | | |

  Paired: Dphys + physics vs D + physics np −0.025 (−0.048 .. −0.005), nplib +0.005 (−0.010 .. +0.020); Dphys combined vs D combined np −0.020 (−0.049 .. +0.008), nplib +0.002. Full window np 0.679 / nplib 0.496 vs D 0.687 / 0.481.
- Verdict: does not hold on np_holdout; not shipped, 023 stays. The physics weight as an input speeds learning but does not change where D ends up; physics helps as the separate rescore. Selection and log-weight input were tested together (one run), so the np loss cannot be assigned to either.

## 2026-11-21 — Phantom ions: residual diagnosis and step 0 upper bounds (flat)

Plan: `meta/plan_phantom_ions.md`. Gate: 398 within-formula queries (125 np_holdout, 273 nplib_holdout).

- **Residual diagnosis** (`scripts/physics_residual.py`; truth + 3 strongest decoys; cosine = √M · √Q · ρ per spectrum; recomputed scores = stored cos_vAll):

| truth | np | nplib |
|---|---|---|
| M (observed intensity with a predicted ion) | 0.88 | 0.73 |
| Q (predicted weight on an observed peak) | 0.11 | 0.044 |
| ρ (pattern agreement on matched peaks) | 0.72 | 0.73 |
| weight on unobserved two-cut fragments | 0.40 | 0.54 |
| weight on single cuts, neither half seen | 0.25 | 0.28 |
| weight on single cuts, other half seen | 0.06 | 0.035 |

  Log-loss of the truth is mostly phantom ions (np 1.26 / nplib 1.93 vs missing fragments 0.02 / 0.07, wrong weights 0.31 / 0.29). Unmatched observed intensity: third cut 1 %, other sub-formula 4 / 11 %, not a sub-formula 7 / 15 %. Q falls with size (0.13 below 20 heavy atoms, 0.02 above 40). Truth and decoys have the same M, Q, ρ (gaps within ±0.03 log units).
- **H shifts** (true structures, 13k unambiguous matches): more alike within a spectrum than chance (entropy 1.32 vs 1.46), mostly per molecule (variance between molecules 1.16, within 0.34); two-cut pieces shift further down (positive mode: k = −3 0.35 vs one cut k = −1 0.25). The counted table keys only single cuts.
- **Step 0** (`scripts/hshift_bound.py`, `scripts/hshift_bound_report.py`; all 22,220 candidates), change vs today's physics, within-formula MRR:

| variant | np phys | np D+phys | np D+Dphys+phys | nplib phys | nplib D+phys | nplib D+Dphys+phys |
|---|---|---|---|---|---|---|
| base | 0.459 | 0.573 | 0.563 | 0.595 | 0.668 | 0.672 |
| H prior from the truth (oracle) | +0.025 | **+0.058** | **+0.043** | +0.015 | +0.008 | +0.010 |
| pooled depth prior (drops cut type) | −0.010 | +0.020 | +0.020 | −0.011 | **−0.026** | **−0.022** |
| two-cut weight × 0.3 | +0.008 | −0.006 | +0.004 | +0.005 | +0.001 | −0.001 |
| two-cut weight × 0.1 | −0.008 | +0.007 | +0.021 | +0.015 | +0.000 | −0.002 |
| two-cut fragments dropped | −0.024 | +0.001 | +0.007 | +0.012 | −0.009 | −0.014 |

  Bold: 95 % paired interval excludes 0. Base differs from stored cos_vAll in 7 queries (count_model skips spectra without in-range peaks; the shipped scorer counts them as 0).
- Verdict: flat. Upper bound for any shift prior < +0.01 on nplib combined; per-molecule headroom on np only. Steps 1 (depth-aware table) and 4 (per-query adaptation) dropped. Global rules move truth and decoys together; next: fragment-identity table (steps 2–3).
- **Side finding — the 024 gate number came from a different combination than 024 ships.** The ensemble gate (0.610 / 0.683) summed z(D) + z(Dphys) + z(physics) without re-standardising the model sum; D and Dphys correlate 0.97, so physics had about half weight. 024's `combine_scores` re-standardises, then adds physics at weight 1: gate-equivalent 0.563 / 0.672 (023: 0.573 / 0.668). Most of the gain is the physics weight: D + 0.5 physics 0.599 / 0.676 (vs 023 np +0.026, −0.003 .. +0.055); D + Dphys + 0.5 physics 0.610 / 0.680 (np +0.036, +0.006 .. +0.071). The weight was read off the holdout gate, not tuned on np_tune.

## 2026-11-21 — Physics cosine: harder phantom / unexplained-peak penalties (worse)

`scripts/phantom_gate.py`, 398 within-formula gate queries. Per spectrum cosine = √M · √Q · ρ;
pen_g = √M · Q^g · ρ (phantom ions: predicted weight on no observed peak), miss_d = M^d · √Q · ρ
(observed intensity the candidate cannot explain; user, 2026-11-21: enumeration is comprehensive,
so unexplained peaks should cost), both_g_d. Change vs today's cosine (g = d = 0.5):

| variant | np phys | np D+phys | np D+Dphys+phys | nplib phys | nplib D+phys | nplib D+Dphys+phys |
|---|---|---|---|---|---|---|
| pen_0.75 | −0.010 | **−0.040** | −0.017 | +0.001 | −0.000 | −0.001 |
| pen_1.0 | −0.024 | **−0.041** | −0.016 | −0.006 | −0.007 | −0.006 |
| pen_1.5 | **−0.028** | **−0.041** | −0.028 | −0.014 | **−0.022** | −0.023 |
| miss_1.0 | −0.002 | −0.012 | −0.005 | −0.009 | −0.006 | −0.005 |
| miss_1.5 | −0.006 | **−0.016** | −0.005 | **−0.015** | −0.012 | −0.012 |
| miss_2.0 | −0.008 | **−0.020** | −0.003 | **−0.020** | **−0.024** | **−0.019** |
| both_1.0_1.0 | −0.018 | **−0.039** | −0.020 | −0.006 | −0.012 | −0.007 |
| both_1.0_2.0 | −0.023 | **−0.032** | −0.012 | −0.018 | **−0.024** | −0.018 |

Bold: 95 % paired interval excludes 0. Every harder penalty loses; none gains anywhere. For the true
structure the physics model leaves 11 % (np) / 30 % (nplib) of observed intensity unexplained (mostly
non-sub-formula peaks: noise, contaminants), and the strongest decoy explains more than the truth in
46 % / 32 % of queries, so harsher penalties promote decoys as often as the truth. Verdict: today's
square-root cosine stays.

## 2026-11-21 — Peak-isomer sub-challenge and learned H-shift profiles in the physics scorer (flat)

- **Data:** `scripts/build_peak_clusters.py` → `artifacts/peakiso/clusters`: every clean peak (one piece of the molecule explains it; isotope-suspect peaks excluded) of 90,000 training structures with the intensities at its piece's H shifts −3..+3; 498,292 clusters, 164,456 pieces.
- **Model:** `casmi/models/peakprofile.py` (Morgan count fingerprint r2/512 of the piece + depth, polarity, energy group, size → MLP → softmax over 7 shifts), `scripts/peak_profile_model.py` (held-out early stopping). v3 = `artifacts/models/peakprofile_v3`: best epoch 7, held-out CE 1.023, test 1.025 (constant profile 1.720; v1 on 30k structures 1.12). On held-out pieces seen in training v3 0.845 vs a per-piece lookup 0.821 (floor of the observed profile's own entropy 0.28; lookup ≥ 0.75 even for pieces seen ≥ 20 times); unseen pieces 1.354.
- **Sub-challenge** (rank the same-formula pieces for a clean peak; open set, median 32 candidates, test structures disjoint): chance 0.197, frequency prior 0.319, v3 0.322 (+0.125 over chance, +0.123 .. +0.126), top-1 0.29; calibration error 0.015 without pseudocounts. The gated prior (log count for seen pieces, fitted offset for unseen) scores 0.447 but exploits the pool construction (unseen pool pieces come only from held-out structures; 68 % of them are a test truth vs 12 % of seen ones), not counted.
- **Physics integration:** `PhysicsScorer(profile=..., profile_mix=a)`: learned shares for fragments with an ion near an observed peak, counted table elsewhere; mix 0 = today's scorer (tested). Within-formula gate (`scripts/profile_gate.py`, 398 queries), change vs today's physics:

| profile v3 | np phys | np D+phys | np D+Dphys+phys | nplib phys | nplib D+phys | nplib D+Dphys+phys |
|---|---|---|---|---|---|---|
| share 1.0 | −0.008 | −0.016 | −0.003 | −0.002 | −0.008 | −0.007 |
| share 0.5 | −0.004 | −0.012 | −0.005 | +0.005 | −0.000 | −0.003 |

  In the shipped 024 combination (physics at half weight; base np 0.610 / nplib 0.680): share 1.0 np −0.012 (−0.045 .. +0.022), nplib +0.000; share 0.5 np −0.024 (−0.050 .. −0.000), nplib −0.004. All intervals but one span 0. The early +0.079 (nplib, 33 queries, v1) was noise.
- Verdict: flat. The profile identifies pieces among same-formula alternatives (+0.125 MRR) but the H-shift split does not move molecule ranking: matched-peak agreement (ρ) is not where truth and decoys differ (residual diagnosis). Not shipped; the option stays off by default. A graph encoder for unseen pieces is not pursued on this evidence.
- **Fragment collection** (`scripts/build_fragment_table.py`, all 224,441 training structures, 387k spectra; merged in key buckets → `artifacts/fragtable/fragments`, 5.1 GB): 84.6M piece identities, 14.6M loss keys, 466k cut-site keys. Training-side share of predicted weight on keys seen in ≥ 20 structures: identity 32–57 %, loss 38–63 %, cut site 95–98 %. Clean 3.3 % / 0.4 % (one / two cuts, positive), shared only 8–11 %, unobserved 85–95 %, chance 0.4–1.5 %. Not yet used for scoring (plan step 3c).
- **Graph encoder (PieceGNN, 2026-11-21):** `casmi/models/peakprofile.PieceGNN` (atoms: element, aromatic, H, degree, open valence = cut atoms, ring; bonds: type, ring; 4 message-passing layers, d 128; sum / mean / cut-atom pooling + context → 7 logits; 405k parameters), `scripts/peak_profile_gnn.py`, same split, best epoch 17 → `artifacts/models/peakprofile_gnn1`. Test cross-entropy GNN 0.915 vs v3 1.025 (seen pieces 0.804 vs 0.841, below the per-piece lookup 0.821; unseen 1.116 vs 1.357). Train / held-out stay close (0.84 / 0.91) where v3 diverged. Open-set sub-challenge (model only, 18,594 test peaks, median 32 candidates): GNN 0.325 vs v3 0.321 (+0.004, −0.001 .. +0.008); unseen pieces 0.380 vs 0.340, seen 0.298 vs 0.312. Better profiles, hardly better at telling same-formula pieces apart; not gated in the physics scorer (v3's gate was flat).

## 2026-11-21 — Per-fragment bond-weight correction from the fragment table (flat)

`scripts/build_fragment_correction.py` → `artifacts/models/fragcorr_v1` (13.4M keys with ≥ 3 spectra; O observed vs E expected under the bond model, E from a per polarity × depth curve of appearance rate vs weight share; prior strength a by method of moments, 0.5–2.8); `casmi/fragcorr.py`: correction shrunk cut site → loss → identity, (O + a·c_parent)/(E + a), 1 without data; `PhysicsScorer(fragcorr=..., fragcorr_beta=β)`. Gate `scripts/fragcorr_gate.py`, 398 queries; "any" = clean + shared − chance, "clean" = clean only:

| variant | np phys | np D+phys | np D+Dphys+phys | nplib phys | nplib D+phys | nplib D+Dphys+phys |
|---|---|---|---|---|---|---|
| any, β 0.5 | +0.023 | +0.019 | +0.025 | +0.016 | +0.002 | +0.003 |
| any, β 1 | +0.016 | +0.015 | +0.019 | +0.020 | +0.001 | −0.001 |
| clean, β 0.5 | −0.007 | −0.026 | −0.016 | −0.007 | −0.004 | −0.012 |
| clean, β 1 | −0.044 | −0.036 | −0.030 | **−0.034** | −0.014 | −0.016 |

Shipped 024 form (D + Dphys + 0.5 physics; base np 0.610 / nplib 0.680): any β 0.5 np +0.009 (−0.018 .. +0.038), nplib −0.007; clean β 0.5 nplib **−0.016**. Coverage of predicted weight (gate candidates; truth / decoys): identity 0.41 / 0.34 (np), 0.32 / 0.30 (nplib); loss 0.65 / 0.63, 0.49 / 0.59; cut site 0.97 / 0.98, 0.99 / 0.97. (The coverage columns also appear as "scores" in the report with large MRR: an artefact of ties — half the candidates have site coverage 1.0 and the report counts ties for the truth.)

Verdict: flat. The "any" correction leans positive for physics alone (+0.016 .. +0.023, intervals across 0) and vanishes in the shipped combination; clean-only counts hurt. Not shipped. Learned version (fragment appearance GNN) in training.

## 2026-11-21 — Down-weighting peaks that every candidate explains (worse)

`scripts/idf_gate.py`: per query and spectrum, share of the candidates with an ion at each observed peak; common_g weights observed intensities by (1 − share + 1/N)^g, idf by log((N+1)/(df+1)) + 1. Stopped at 375 of 398 queries (the last are the largest molecules, 4 GB per worker; user, 2026-11-21: the hidden test has no such molecules). Within-formula MRR (change; 95 % interval), physics alone / shipped 024 form:

| variant | np phys (108 q) | np shipped | nplib phys (267 q) | nplib shipped |
|---|---|---|---|---|
| today | 0.457 | 0.612 | 0.598 | 0.678 |
| common 0.5 | 0.442 (−0.015) | 0.600 (−0.012) | 0.582 (−0.016) | 0.669 (−0.009) |
| common 1 | 0.407 (**−0.050**) | 0.582 (−0.029) | 0.573 (−0.025) | 0.660 (−0.018) |
| common 2 | 0.382 (**−0.074**) | 0.553 (**−0.059**) | 0.527 (**−0.071**) | 0.636 (**−0.042**) |
| idf | 0.453 (**−0.004**) | 0.601 (**−0.011**) | 0.593 (−0.005) | 0.665 (**−0.013**) |

Monotone: the harder common peaks are down-weighted, the worse. Common peaks carry the consensus evidence against candidates that miss them (user's caveat, 2026-11-21). Not pursued; the "full weight for candidates that miss a common peak" variant is not tried.

## 2026-11-21 — Parent-aware fragment appearance model (strong signal)

User's design: a graph network over the whole molecule, the query fragment marked per atom, readout = probability the fragment is seen in a spectrum. Data: `scripts/build_fragment_events.py` → `artifacts/fragevents` (20,000 training structures, 34,667 spectra; every piece with y = 1 clean peak, 1/c seen only in shared peaks, 0 unobserved; negatives sampled 5 per positive, ≥ 30 per spectrum, re-weighted): 8.2M rows, 19,934 molecules. Model `casmi/models/fragapp.py` (message passing once per molecule; readout "groups" = pooled atom states over the fragment, its cut atoms, the atoms across the cut, the outside, the molecule + depth, polarity, energy, size). Batched trainer with a one-time cache: `scripts/train_fragapp_fast.py` (the per-molecule `train_fragapp.py` kept). Loss: weighted BCE with soft labels. Held out: 1,999 molecules (10 % by ik14 hash), 813,447 rows.

| predictor | weighted CE | within-spectrum AUC (clean positives vs unobserved) |
|---|---|---|
| constant rate | 0.0988 | 0.500 |
| bond model (logistic on bond-weight share, depth, polarity) | 0.0893 | 0.880 |
| piece-only network (fragcorr_gnn_b0; trained on all molecules, so optimistic) | 0.1258 (other target) | 0.872 |
| **parent-aware network, groups readout** | **0.0706** | **0.966** |

15 epochs (~1.6 min each on CPU, 6 threads), held-out CE still falling slowly (0.0798 → 0.0706). 1/5 of the data gave AUC 0.957. The learned "slot" readout (slot-aware message passing + attention pooling) was 6–8× slower and behind after 2 epochs (held-out 0.0807 vs 0.0773), stopped. Wrong-order pairs within a spectrum: 12 % (bond model) → 3.4 %. Not yet tested for isomer ranking (next: physics gate with these probabilities as fragment weights). Model: `artifacts/models/fragapp_groups`.

## 2026-11-21 — Removing globally common fragments (experimental; flat)

`scripts/common_gate.py`: the 54 pieces seen in ≥ 1 % of all training spectra (phenyl, benzyl, piperidine types; histogram: no piece is seen in more than 4.7 % of spectra, so the user's 50 % cut removes nothing) get zero predicted weight and their ion masses are dropped from every observed spectrum. 368 queries (30 skipped: candidates > 60 heavy atoms). Within-formula MRR, today → removed: np physics 0.448 → 0.425 (−0.023; −0.056 .. +0.010), np shipped 0.607 → 0.603 (−0.003); nplib physics 0.585 → 0.589 (+0.004), nplib shipped 0.670 → 0.670 (−0.000). Flat; kept as an experiment only.

## 2026-11-21 — Appearance network in the physics score: four ways, none helps

Network: `artifacts/models/fragapp_groups` (parent-aware, within-spectrum AUC 0.966 vs bond model 0.880). Within-formula MRR, change vs today's cosine (95 % interval); queries with candidates > 60 heavy atoms skipped (368 left: np 120, nplib 248).

| use of the network (gate script) | np phys | np shipped | nplib phys | nplib shipped |
|---|---|---|---|---|
| today's cosine | 0.448 | 0.607 | 0.585 | 0.670 |
| probability as fragment weight (`fragapp_gate`, app) | **−0.062** | **−0.042** | −0.027 | −0.003 |
| sqrt(bond weight × probability) (app_mix) | **−0.035** | **−0.033** | +0.010 | +0.001 |
| likelihood over the candidate's own pieces (`fraglik_gate`, ll; 115 queries, stopped) | **−0.286** | **−0.097** | **−0.298** | **−0.131** |
| likelihood per mass bucket, presence only, eps 0.01 (`bucketlik_gate`) | **−0.075** | **−0.048** | **−0.079** | −0.023 |
| cosine + 0.25 × bucket likelihood | −0.010 | **−0.017** | +0.007 | −0.003 |
| known-CE spectra only (np 120, nplib 69 queries; base nplib 0.471 / 0.578): intensity-share cross-entropy, noise 1 % | −0.044 | −0.025 | −0.027 | −0.005 |
| same, noise 5 % | **−0.053** | −0.031 | +0.001 | −0.010 |

The per-piece likelihood favours candidates whose pieces are all improbable (not comparable across candidates); the bucket likelihood fixes that but ignores intensities; the intensity-share version is the closest to the cosine but still not better. Verdict: the network predicts which fragments of a molecule appear (AUC 0.966) but, used in the physics score in any of these forms, does not rank the true isomer higher; revisiting the missing-peak penalty with calibrated probabilities (user, 2026-11-21) did not change the earlier verdict. Same pattern as the H-shift profile network.

## 2026-11-21 — How good are the synthetic spectra? Per-spectrum rank correlation (poor)

`scripts/spectrum_rankcorr.py` (user's metric): Spearman correlation between synthetic and observed spectrum per spectrum, over every mass where either has something (0 on the other side), 0.01 Da bins. True structure and strongest decoy of every gate query (≤ 60 heavy atoms; 2,823 spectra). Median (p10 .. p90):

| synthetic spectrum | np truth | np top decoy | nplib truth | nplib top decoy |
|---|---|---|---|---|
| every fragment, equal weight | 0.09 (−0.05 .. 0.24) | 0.11 | 0.01 (−0.14 .. 0.14) | 0.01 |
| bond weights (today) | 0.12 (−0.04 .. 0.26) | 0.13 | 0.02 (−0.13 .. 0.16) | 0.02 |
| bond weights + comb GNN | 0.13 (−0.04 .. 0.28) | 0.14 | 0.03 (−0.13 .. 0.19) | 0.03 |
| appearance GNN + comb GNN | 0.16 (−0.01 .. 0.31) | 0.16 | 0.04 (−0.12 .. 0.21) | 0.03 |

The synthetic spectra barely rank masses like the observed ones, and the decoy's synthetic spectrum matches the observed spectrum as well as the truth's. Each model step adds a few hundredths. Reference points for the cosine view: replicate spectra of one molecule 0.88, measured isomers 0.11, today's synthetic vs observed ~0.2 / 0.11.

## 2026-11-22 — Learned Physics (breakdown curve + comb network) as the physics score

**Names:** *Simple Physics* is the bond-weight physics score of submissions 022–024 (gate column `base`). *Learned Physics* is the synthetic spectrum of `CurveCombAppearance`, with gate column `curve`:
- per fragment, a breakdown curve over energy;
- a shared intensity budget (softmax plus an "other" slot);
- a comb head over the H shifts −3…+3;
- isotope peaks from the formula.

**Score:** the cosine of the square-rooted aligned spectra (±10 ppm), the same as Simple Physics. Only the synthetic spectrum changes.

**Training** (Kaggle GPU; warm start from the local v4 checkpoint; 33,642 multi-energy molecules, 12.8M rows; 3,400 held out by ik14). Losses are held-out cross-entropy, lower is better:

| run | epochs | curve CE | comb CE (constant 1.711) |
|---|---|---|---|
| speed test, `fragcurvecomb_speed` | 2 | **3.093** | **0.844** |
| long run, `fragcurvecomb_kg` | 11 (early stop), best 7 | 3.092 | 0.863 |

In the long run the comb head overfitted after epoch 3. The gates below use the speed-test model.

Energy behaviour on held-out fragments, higher is better: share change has the right direction 0.76–0.81; median rank correlation along energy 0.70.

**Gate** (`scripts/curve_gate.py`, report `scripts/report_gate_shipped.py`):
- 364 queries (np_holdout 120, nplib_holdout 244) and 22,220 candidates;
- candidates > 60 heavy atoms skipped;
- 31 min with 6 workers.

Fit per candidate, median over queries:

| similarity (0–1 unless noted) | better is | Simple Physics truth / decoys | Learned Physics truth / decoys |
|---|---|---|---|
| cosine of synthetic vs observed | higher, larger gap | 0.135 / 0.121 | **0.234 / 0.141** |
| Spearman of synthetic vs observed | higher | 0.054 / 0.047 | 0.015 / −0.025 |
| decoy's synthetic vs truth's synthetic (cosine) | lower: decoys look different | 0.840 | **0.644** (measured isomers: 0.1–0.24) |

Within-formula MRR (0–1, higher is better). Brackets give the change vs the Simple Physics row in the same column, with a 95 % paired-bootstrap interval. "Shipped" is 024's form, z(D) + z(Dphys) + W · z(physics).

| physics score | np phys | np shipped W 0.5 | nplib phys | nplib shipped W 0.5 |
|---|---|---|---|---|
| Simple Physics (= 024) | 0.448 | 0.607 | 0.594 | 0.677 |
| Learned Physics, cosine | **0.498** (+0.049; −0.006..+0.107) | 0.592 (−0.015; −0.056..+0.025) | **0.625** (+0.032; −0.007..+0.070) | 0.679 (+0.002) |
| Learned Physics, entropy similarity | 0.483 (+0.035) | 0.592 (−0.015) | 0.622 (+0.028) | 0.680 (+0.003) |
| Learned Physics, log-likelihood | 0.495 (+0.047; −0.013..+0.111) | 0.590 (−0.017) | **0.644 (+0.050; +0.008..+0.090)** | 0.683 (+0.007) |
| Simple Physics, entropy similarity | 0.446 (−0.003) | 0.589 (−0.018) | 0.598 (+0.004) | 0.680 (+0.003) |
| Simple Physics, log-likelihood | 0.435 (−0.014) | 0.607 (+0.000) | 0.567 (−0.027) | 0.662 (−0.014) |

**Physics weight W in the shipped form**, within-formula MRR (higher is better); brackets give the change vs 024 (Simple Physics, W 0.5: np 0.607, nplib 0.677):

| variant | np shipped W 1 | nplib shipped W 1 | np shipped W 2 | nplib shipped W 2 |
|---|---|---|---|---|
| Simple Physics | 0.557 (−0.050) | 0.664 (−0.013) | 0.520 (−0.087) | 0.632 (−0.045) |
| Learned Physics, cosine | 0.585 (−0.022) | 0.669 (−0.008) | 0.554 (−0.053) | 0.652 (−0.025) |
| Learned Physics, entropy | 0.587 (−0.020) | **0.689 (+0.012)** | – | – |
| Learned Physics, log-likelihood | 0.578 (−0.029) | **0.689 (+0.012)** | – | – |

**Similarity measures:**
- Entropy similarity (Li et al. 2021, `casmi/similarity.py`) gives nothing over the cosine.
- The log-likelihood Σ obs share · log max(pred share, 10⁻³) is the only clearly significant gain: Learned Physics alone, nplib, +0.050. It hurts Simple Physics, whose shares are not calibrated.

**Verdict:**
- Learned Physics is the first physics model that ranks isomers clearly better on its own (np +0.049, nplib +0.032 to +0.050).
- In the shipped form it is flat: the other terms already carry most of what it adds.
- At W 1 it beats 024 on nplib (0.689 vs 0.677), but np falls (0.578–0.587 vs 0.607).
- No submission candidate yet, since nothing holds on both splits.

**Next:** the full-data run.

## 2026-11-22 — Learned Physics, full multi-energy data (in progress)

**Data:** `build_fragment_events.py --multi-energy 3 --structures 0` gives 174,318 molecules and 831,545 spectra. Spectra per molecule: median 3, p95 9, max 33. 8.8 % of molecules have no clean peak.
- Negatives thinned to 0.2 and re-weighted: 62.9M cache rows.
- 156,779 train / 17,539 held out.
- Comb targets on 2.8 % of rows.

**New training options:**
- per-molecule loss weighting (`--mol-weight`), so molecules with many spectra don't dominate;
- best checkpoint kept per head;
- curriculum (user's idea): the first 2 epochs train only on molecules with ≥ 1 clean peak and ≤ 40 heavy atoms (141,484 of 156,779).

**Run:** RunPod RTX 3090, about 6 min per epoch, 15 epochs at most, patience 3.

Epoch 1, held-out cross-entropy (lower is better), on a different and larger held-out set than the table above:

| metric | value |
|---|---|
| curve CE | 3.162 |
| comb CE (constant 1.714) | 0.886 |

Energy direction 0.73–0.77; rank correlation median 0.50.

**Update 11:25 CET: first run final, energy dropout, gate.**

**First run:** 15 epochs, about 6.8 min each. The final held-out curve CE is 2.718 and the comb CE 0.718 (lower is better). Before epoch 1, 66 min went into loading the graphs: numpy 2.1's NpzFile lookup is quadratic in the member count. The new concatenated graph cache (`load_graphs`) loads them in 17 s.

**Gate, epoch 9:** the model collapses on nplib spectra without a collision energy. The full set has energy known for every row, so the "unknown" input was never trained:
- cosine, truth: 0.055 (last night's model 0.189);
- MRR: 0.449 (0.672).

**Continuation:** from epoch 15, learning rate 5e-4, `--energy-dropout 0.15` (each epoch, 15 % of training spectra are shown with energy unknown).

| | epoch 15 | epoch 16 |
|---|---|---|
| held-out curve CE, energy hidden (lower is better) | about 7.7 (local sample) | 2.940 |
| held-out curve CE, energy visible | 2.718 | 2.743 |

**Energy-order readouts:** the Spearman median is lattice-valued (3 points can only give ±0.5 or ±1), so the mean and the share of concordant energy pairs are now logged as well. Epoch 16: mean ρ 0.495; pairs concordant 0.704 (higher is better).

**Gate, epoch 16** (364 queries). Cosine, truth / median decoy (0–1, higher is better):

| queries | Simple Physics | last night's model | epoch 9 | epoch 16 |
|---|---|---|---|---|
| np (120) | 0.194 / 0.148 | 0.306 / 0.197 | 0.315 / 0.196 | **0.322 / 0.193** |
| nplib, energy known (67) | 0.108 / 0.068 | 0.192 / 0.077 | 0.174 / 0.071 | **0.222 / 0.083** |
| nplib, energy unknown (177) | 0.112 / 0.081 | 0.189 / 0.094 | 0.055 / 0.046 | **0.210 / 0.085** |

Decoys' synthetic spectrum vs the truth's synthetic spectrum (lower is better): 0.840 / 0.644 / 0.690 / **0.570**.

Within-formula MRR (0–1, higher is better). Brackets give the change vs Simple Physics at the same W, with 95 % paired-bootstrap intervals:

| variant | np phys | np shipped W 0.5 | np shipped W 1 | nplib phys | nplib shipped W 0.5 | nplib shipped W 1 |
|---|---|---|---|---|---|---|
| Simple Physics (024 = W 0.5) | 0.448 | 0.607 | 0.557 | 0.594 | 0.677 | 0.664 |
| epoch 16, cosine | 0.526 (+0.077; +0.023..+0.136) | 0.608 | 0.592 | 0.621 (+0.027) | 0.691 | 0.681 |
| epoch 16, entropy | 0.512 (+0.064) | 0.599 | 0.589 | 0.637 (+0.043; +0.003..+0.086) | 0.686 | 0.683 |
| **epoch 16, log-likelihood** | **0.535 (+0.086; +0.024..+0.150)** | 0.613 | **0.640 (+0.083; +0.025..+0.142)** | **0.654 (+0.060; +0.018..+0.102)** | 0.692 | **0.707 (+0.043; +0.010..+0.076)** |

**Verdict:**
- The first Learned Physics variant that beats 024 on both splits: likelihood scoring at W 1 gives np 0.640 vs 0.607 and nplib 0.707 vs 0.677.
- Caveat: W was chosen from {0.5, 1, 2} on these holdouts.
- Energy dropout also helped spectra with a known energy (nplib known: cosine 0.174 → 0.222).
- Submission candidate, pending the final continuation checkpoint and the runtime check.

## 2026-11-22 (afternoon) — Width 256, gallery by Learned Physics, adduct-aware model

**Width-128 continuation:** epochs 16–25, best at epoch 25.
- Held-out curve CE 2.702, comb CE 0.718 (lower is better).
- Gate, likelihood scoring, within-formula MRR (0–1, higher is better): np 0.533 physics alone / 0.628 at W 0.5 / 0.632 at W 1; nplib 0.672 / 0.695 / 0.719.

**Width 256** (3.18M parameters, from scratch, energy dropout 0.15, lr 1e-3): stopped at epoch 9 to free the pod for the adduct run.
- Held-out curve CE 2.702, comb CE 0.721.
- The training molecules, scored the same way, are now better than the held-out ones (gap +0.078 / +0.067). At epochs 2–3 the gap was 0, so the extra capacity is being used.

Gate, likelihood scoring (within-formula MRR, higher is better). Brackets give the change vs width 128 at epoch 25:

| | np phys | np W 0.5 | np W 1 | nplib phys | nplib W 0.5 | nplib W 1 |
|---|---|---|---|---|---|---|
| 024 (Simple Physics, W 0.5) | 0.448 | 0.607 | – | 0.594 | 0.677 | – |
| width 256, epoch 9 | **0.554** (+0.021) | 0.621 (−0.007) | **0.646** (+0.014) | **0.675** (+0.003) | **0.722** (+0.027) | **0.725** (+0.006) |

- At W 1 it beats 024 by +0.039 (np) and +0.048 (nplib).
- Truth cosine 0.271; decoys' synthetic vs the truth's synthetic 0.567 (lower is better).

**Gallery** (`viz_physics_failures.py --curve`, pages `build/viz/learned_physics_ranks_ep*.html`):
- candidates ranked by Learned Physics likelihood; the top 3, plus the true structure with its rank;
- one row per query spectrum (adduct, energy) and one column per candidate;
- each candidate's own library spectra, folded;
- bonds drawn in the theme's text colour.

**Adducts (user):** Learned Physics had no adduct input. Its training events also excluded Na/K spectra and contained dimers ([2M+Na]+ etc., not test adducts) as if they were monomers. About 12 % of the gate's query spectra are Na+/K+, predicted at wrong ion masses.

The fix:
- `casmi.fragtable.CARRIERS`: ion carriers per adduct; Na+/K+/Cl- fragments are either protonated (deprotonated) or keep the ion.
- New events for 47,077 Na/K/Cl spectra. Share of clean fragment intensity that keeps the ion: Na+ 0.47, K+ 0.17, Cl- 0.23.
- `CurveCombAdductAppearance`: adduct one-hot into both heads, plus a carrier head (share kept by the ion).
- Non-test adducts are dropped from training: 8.7 % of rows.
- Adduct table: `meta/presentations/test_adducts.csv`.

**Adduct run** (width 256, 15-epoch schedule; stopped at epoch 7 and continued with a fresh 23-epoch schedule):

| epoch | curve CE | comb CE | carrier BCE (constant 0.640) |
|---|---|---|---|
| 7 | 3.224 | 0.771 | – |
| 8 | 3.225 | 0.770 | 0.508 |

**Its curve CE is not comparable to earlier runs.** Dimer spectra are very easy (CE 0.885 vs 3.27 for [M+H]+, local sample) and were 17 % of the old held-out set.

Same spectra, local sample, curve CE (lower is better):

| model | [M+Na]+ | [M+K]+ | [M+Cl]- |
|---|---|---|---|
| plain width 256, epoch 9 | 3.30 | 2.57 | 3.25 |
| adduct model, epoch 1 | 3.27 | 2.31 | 2.77 |

Per-adduct CE is now logged every epoch.

## 2026-11-23 — Dcut: cut-site pools per fragment (alone: gain on both splits; shipped with Learned Physics: flat)

**Change:** `--cut-pools` (decision 2026-11-23). Each fragment state also gets the mean GNN state
of three role masks: `cut_in` (fragment atoms on a broken bond), `cut_out` (outside atoms bonded
to the fragment), `rest` (the neutral loss), projected through a zero-initialised Linear(3d → d).
Otherwise D's recipe exactly (init mergedz_judge, 20k steps, batch 64, `--reverse`, seed 0), so
the original D run is the control. Checkpoint `artifacts/models/peakatom_Dcut`, commit 5b387d5.
RunPod RTX 4090, 0.25 s/step, 94 min in total, ~$1.40.

**Training holdout** (same fixed batches as D; true structure vs its 15 hardest window decoys):
Dcut led at every check. Cross-entropy (lower is better), D / Dcut: step 4k 0.298 / 0.266,
10k 0.243 / 0.211, final 0.212 / **0.197**.

**Within-formula gate** (`build/gate_Dcut.sh`, 424 queries; MRR 0–1, higher is better; brackets
give the paired change vs D with a 95 % bootstrap interval):

| | np | nplib | np CHO | nplib CHO |
|---|---|---|---|---|
| D alone | 0.565 | 0.620 | 0.339 | 0.503 |
| D combined | 0.565 | 0.650 | 0.354 | 0.543 |
| Dcut alone | 0.566 (+0.001; −0.048..+0.049) | **0.663** (+0.042; +0.012..+0.074) | 0.356 | 0.566 |
| Dcut combined | **0.587** (+0.022; −0.002..+0.048) | **0.673** (+0.023; +0.002..+0.045) | 0.388 | 0.568 |

Pipeline c2 (prior 0.1): np 0.691 / nplib 0.508 (D 0.687 / 0.481, Dphys 0.679 / 0.496).

**Shipped form with Learned Physics** (width 256 epoch 9, likelihood, W 1; the 364 curve-gate
queries; brackets give the change vs z(D) + z(Dphys) + 1 · z(LP), 95 % paired bootstrap):

| ensemble | np | nplib |
|---|---|---|
| 024: D + Dphys + 0.5 Simple Physics | 0.607 (−0.039) | 0.677 (−0.048) |
| D + Dphys + 1 LP (reference) | 0.646 | 0.725 |
| Dcut + Dphys + 1 LP | 0.637 (−0.009; −0.026..+0.004) | 0.722 (−0.003) |
| Dcut + 1 LP | **0.656** (+0.009; −0.016..+0.034) | 0.723 (−0.002) |
| D + Dphys + Dcut + 1 LP | 0.638 (−0.008) | **0.727** (+0.002) |
| Dcut + Dphys + 0.5 LP | 0.626 (−0.020; −0.041..−0.002) | 0.730 (+0.005) |

**Reading:**
- Dcut is the best peak-fragment model so far and the first since D to improve nplib alone
  significantly (+0.042). Combined it gains on both splits (+0.022 np, +0.023 nplib), and the
  CHO-only queries gain most (np combined 0.354 → 0.388).
- Next to Learned Physics the gain disappears: every ensemble with Dcut is within ±0.01 of
  D + Dphys + LP. Learned Physics already carries what the cut sites add; both describe which
  bonds break.
- Dcut + LP alone (no Dphys) equals the three-model ensemble with one model fewer: a simpler
  shipped form, not a better one.
- Kept as the peak-fragment model of record. No submission on these numbers alone.

## 2026-11-23 (evening) — v6, depth-3 cuts, ICEBERG comparison, v7 ranking fine-tune (all rejected); fidelity vs MRR

Recorded on 2026-11-24 after the devcontainer crashed (probably out of memory) at about 23:10
CET while the v7 gate was running. Numbers come from the partial outputs on disk.

**v6** (w256 epoch 9 with its graph network and Fragment Intensity part frozen, plus a new Peak
Shape head with attention on the cut, blocked impossible H shifts, an instrument input and more
dropout; 8 epochs, RTX PRO 4500, ~$4.10). Held-out Peak Shape cross-entropy improved from 0.850
after epoch 1 to 0.769 at epoch 8 (lower is better). The gate was paused at 150 of 398 queries,
at the user's request. Within-formula MRR, Learned Physics alone (0–1, higher is better), at 114
queries: v6 0.634 vs w256 0.649 (−0.014; −0.046..+0.019). The truth's spectrum is reproduced
slightly *worse* on validation molecules: log-likelihood −5.421 vs −5.380 (higher is better). Not
better, so w256 stays.

**Depth-3 cuts** (`scripts/depth_coverage.py`, `scripts/depth3_rerank.py`). A third cutting step
explains more observed intensity: 0.518 → 0.611 of the intensity for the true structure (60
queries, ±3 H). The wrong isomers gain almost as much (0.490 → 0.583). Re-ranking the top 10
with Simple Physics at depth 3, the change vs depth 2 in MRR is −0.002 / −0.005 / +0.000 at
weights 0.5 / 1 / 2, all intervals across 0. Dropped; we keep one depth-2 model.

**ICEBERG comparison** (`scripts/iceberg_gate.py`; stopped at 120 of 291 queries, 87 of them
scored). Within-formula MRR: Learned Physics 0.555, ICEBERG 0.690, fused 0.678. On the molecules
ICEBERG never saw in training (n = 21): ours 0.629, ICEBERG 0.664 (+0.035; −0.06..+0.13), fused
0.730. ICEBERG's lead comes mostly from molecules in its training set (MassSpecGym).

**v7: w256 epoch 9 fine-tuned for isomer ranking** (`scripts/train_rank.py`, decoys from
`scripts/build_decoy_events.py`: 4 same-formula decoys from the candidate DB for each of 20k
training molecules, scored on the truth's spectra; loss = curve cross-entropy + comb
cross-entropy + 1 × ranking loss; 6 epochs, RTX 5090, ~45 min). The `train_fragapp_fast.py`
cache now has the molecule in its dedup key, because a decoy set scores several molecules on
one spectrum row.
- Training holdout (2,030 queries, truth vs 4 decoys; MRR, higher is better): 0.630 → 0.812 at
  epoch 5, with the truth first in 39 % → 67 % of queries. Curve cross-entropy got worse, 2.707 →
  3.034 (lower is better).
- Within-formula gate (296 of 364 queries; change vs w256 with 95 % bootstrap interval):

| | n | Learned Physics alone | shipped (D + Dphys + 1 LP) |
|---|---|---|---|
| all | 296 | 0.579 vs 0.627 (−0.048; −0.075..−0.021) | 0.666 vs 0.695 (−0.029; −0.050..−0.008) |
| np_holdout | 91 | −0.053 | −0.031 |
| nplib_holdout | 205 | −0.046 | −0.028 |
| decoys mostly training molecules | 132 | −0.037 (−0.078..+0.002) | −0.019 |
| decoys mostly COCONUT-only | 133 | −0.071 (−0.115..−0.029) | −0.046 |

- Reading: the ranking loss learned a shortcut. In training the truths are library molecules
  and the decoys are mostly COCONUT-only, and the loss is largest exactly where validation decoys
  are COCONUT-only. It also gave up spectrum fidelity, which is what carries over to new
  molecules. **Rejected.** This rules out a *free* ranking loss, not ranking under a fidelity
  constraint (user, 2026-11-24: v7 left the ridge; it doesn't show there is no ridge). Next
  candidate: ranking loss with held-out spectrum cross-entropy pinned near w256's, and decoys
  that are training molecules with their own measured spectra, so the decoys are anchored too.

**Fidelity vs MRR across checkpoints** (11 Learned Physics gate runs on the 136 queries they all
share; the truth's mean log-likelihood of its observed spectrum, higher is better; MRR alone,
higher is better):

| model | truth log-likelihood | MRR |
|---|---|---|
| full_snap | −6.006 | 0.446 |
| ep25_combprior | −5.622 | 0.583 |
| v7 | −5.478 | 0.568 |
| v6 | −5.402 | 0.613 |
| adduct ep9 | −5.375 | 0.595 |
| ep16 | −5.373 | 0.597 |
| w256 ep9 | −5.364 | 0.617 |
| v3 ep3 | −5.338 | 0.616 |
| ep25 (width 128) | −5.316 | 0.620 |
| v5 | −5.295 | 0.587 |
| v4s | −5.271 | 0.617 |

Spearman 0.73 across the 11 runs (`scripts/fidelity_vs_mrr.py`; 0.71 in the first count, which listed
some runs twice through their partial files). Fidelity predicts MRR well at the bad end (full_snap, combprior,
v7) but not among the good models: between −5.40 and −5.27 MRR is flat at 0.61–0.62, and v5 has
better fidelity with lower MRR. The truth's likelihood can also rise when predictions get
broader, which raises the decoys' likelihood too. Truth fidelity is a necessary condition, not
yet a selection metric among good models.

## 2026-11-24 — Where the ranking signal sits: log-likelihood gap by peak intensity band

`scripts/peak_bands.py`, on the w256 gate's stored peak pairs (326 queries). Per measured peak,
the contribution to the log-likelihood (measured share × log predicted share, floor 1e-3), split
by the peak's share of its spectrum's measured intensity. Gap = truth − best-scoring isomer
(higher favours the truth). Averages are per spectrum, then per query.

| band | peaks / spectrum | share of intensity | truth log-lik | gap | intensity at floor: truth / isomer |
|---|---|---|---|---|---|
| large > 10 % | 1.8 | 0.461 | −2.12 | **+0.108** | 0.149 / 0.172 |
| mid 1–10 % | 14.0 | 0.387 | −2.27 | +0.008 | 0.201 / 0.206 |
| small 0.1–1 % | 37.5 | 0.146 | −0.94 | +0.002 | 0.101 / 0.104 |
| noise < 0.1 % | 9.6 | 0.006 | −0.04 | 0.000 | 0.004 / 0.004 |

- Near-noise peaks carry almost no weight (−0.04 of −5.37) and no gap: there is nothing to
  trade there in this likelihood.
- The gap comes almost entirely from the ~2 largest peaks per spectrum (0.108 of 0.117). When
  the truth is not ranked first (173 queries) it loses there (−0.197): the isomer's fragments
  explain a big peak the truth's don't (intensity at floor 0.166 vs 0.142).
- np_holdout has no gap at all (−0.018 in total; large +0.010, mid −0.027); nplib +0.191.
- 45 % of the measured intensity sits at the floor for the truth (no predicted share ≥ 0.1 %),
  close to the depth-2 coverage check (0.518 explained). That term makes up about 3.1 of the
  5.37 nats, so fidelity is limited mostly by missing fragment ions, not by how intensity is
  shared among the predicted ones.

## 2026-11-24 — Depth 3 as a background density (null)

`scripts/depth3_background.py` (user idea: depth 3 only as an ensemble statement, never as
weighted fragments). Score per measured peak: max((1 − w) p_LP + w b, floor). p_LP is w256 at
depth 2 (stored gate pairs). b is the normalised density of the ion masses that the candidate's
depth-3-only fragments reach (one unit per fragment, H-shift prior, no physics; median 4,958
fragments per candidate), or the interval version (uniform over the depth-3 ions' m/z range).
Top 10 per query re-ranked, 364 gate queries, 12 min with 3 workers.

Within-formula MRR, Learned Physics alone (0–1, higher is better); change vs w = 0 at the same
floor, 95 % bootstrap:

| floor | w 0 (all / np / nplib) | best w, change | w 0.3, change |
|---|---|---|---|
| 1e-3 (today) | 0.623 / 0.551 / 0.658 | d 0.03: +0.001 (+0.000..+0.002) | −0.003 (−0.013..+0.008) |
| 1e-4 | 0.613 / 0.558 / 0.640 | d 0.01: +0.001 (−0.001..+0.003) | −0.004 (−0.017..+0.011) |
| 1e-5 | 0.606 / 0.555 / 0.632 | d 0.01: −0.001 (−0.007..+0.004) | −0.010 (−0.029..+0.007) |

The interval version matches the density version (all within ±0.002).

Why it is null: large peaks (> 10 % of the spectrum) without a depth-2 prediction carry 0.142
of the intensity for the truth and 0.159 for the best wrong isomer. Depth 3 covers about half of
it for both (0.071 vs 0.084), and the rest, unexplained even at depth 3, is the same for both
(0.071 vs 0.075). The peaks no cleavage explains are shared by all isomers of the formula
(rearrangement ions, H shifts beyond ±3, or ions outside the fragment model), so they cancel in
the ranking. Lower floors make the score harsher on these shared misses and slightly worse on
nplib. Depth 3 adds no ranking signal in either form. Next: identify what the shared unexplained
large peaks are.

## 2026-11-24 — Formula errors vs isomer errors in the full pipeline

Question: does the truth lose to candidates with another formula (where a formula-level
background could discriminate), or to its own isomers? Data: `artifacts/bench/cands.parquet`
(17 Nov pipeline, condition c2, ±10 ppm window, top 30 per query, 425 queries). The
pipeline is older than today's, but the candidate windows are the same.

- Median 2 formulas in the top 30 (np 2, nplib 3).
- Of the candidates ranked above the truth, 15 % have another formula (np 1 %, nplib 16 %).
  When the truth is not first, the top 1 has another formula in 17 % of cases.
- Upper bounds, MRR@30 (0–1, higher is better): today 0.518; with a perfect formula filter
  0.560 (np 0.802 → 0.806, nplib 0.399 → 0.458); with perfect isomer ranking 0.805 (np 0.972,
  nplib 0.735).

Reading: a perfect formula decision is worth at most +0.04 (nothing on np, +0.06 on nplib).
A formula-level background term would capture only part of that. Isomer ranking is worth +0.29
and stays the main lever. Formula-level background is closed for now.

## 2026-11-24 — The reduced problem: formula given, top-k peaks only

User framing: with the formula known, find the isomer that reproduces the largest 3 peaks (their
positions and relative sizes). `scripts/topk_peaks.py`, w256 stored peak pairs, 364 gate
queries, median 22 isomers; ties are broken at random (expected reciprocal rank).
Within-formula MRR (0–1, higher is better; random 0.292):

| peaks used | pos: all / np / nplib | rel: all / np / nplib |
|---|---|---|
| top 1 | 0.517 / 0.452 / 0.549 | 0.292 (= random, by construction) |
| top 2 | 0.566 / 0.504 / 0.596 | 0.317 / 0.236 / 0.357 |
| top 3 | **0.576** / 0.520 / 0.603 | 0.346 / 0.246 / 0.395 |
| top 5 | 0.593 / 0.524 / 0.626 | 0.403 / 0.335 / 0.436 |
| top 10 | 0.610 / 0.541 / 0.644 | 0.432 / 0.362 / 0.466 |
| all (today's score) | 0.619 / 0.551 / 0.653 | 0.500 / 0.456 / 0.522 |

`pos` = measured share × log predicted share of the whole spectrum, over the top k peaks
(rewards putting intensity at those positions); `rel` = predicted shares renormalised over the
top k (relative sizes only).

- The top 3 peaks carry 93 % of today's MRR (0.576 of 0.619; np 0.520 of 0.551). The reduction
  holds.
- Almost all of it is position: whether and how much the candidate predicts at those m/z. The
  relative sizes among the top 3, as w256 predicts them, are near random (0.346 vs 0.292). So
  either the size ratios carry little information or the model predicts them poorly.

## 2026-11-24 — Ceiling of the reduced problem: measured spectra in place of predictions

`scripts/topk_ceiling.py` (user question: the upper limit of top-k ranking within the formula
under perfect spectrum prediction). Each candidate's own measured library spectra (same polarity
and precursor) stand in for a perfect prediction. Only the query spectra themselves (exact
copies, 1,016) are removed from the truth's references; isomers keep all theirs. Equal tries:
each candidate's best match among R randomly drawn references (5 draws averaged). Picking the
reference with the closest collision energy failed: the energies are not comparable across
libraries (e.g. the truth's 0.897-cosine reference was never chosen). 140 gate queries where the
truth and at least one isomer have such spectra; median 6 candidates; random 0.418.

Within-formula MRR (0–1, higher is better), all / np / nplib:

| prediction | top 1 | top 3 | top 10 | all peaks | rel. sizes top 3 |
|---|---|---|---|---|---|
| measured, R = 1 | 0.812 | 0.835 | 0.831 | 0.817 | 0.424 |
| measured, R = 3 | 0.869 | 0.880 | 0.871 | 0.872 | 0.538 |
| measured, R = 10 | 0.894 | **0.927** / 0.919 / 0.941 | 0.910 | 0.900 | 0.698 |
| Learned Physics w256, all peaks | | | | **0.755** / 0.765 / 0.736 | |

- With realistic spectra, the top 3 peaks are enough: 0.927, as good as or better than the
  whole spectrum (0.900). Further peaks add instrument and energy noise rather than
  information.
- The relative sizes do carry information (0.698 for top 3 with measured spectra vs 0.346 with
  w256 predictions on the full gate). The model predicts them poorly.
- The gap to the ceiling on this subset: 0.755 → ~0.93. Caveats: well-studied isomers only,
  6 candidates instead of 22, and best-of-R rises with R (more references come closer to the
  query's own conditions).

**Positions right, sizes wrong** (same 140 queries, R = 10). The reference spectra keep their
peak positions while their intensities are corrupted. Within-formula MRR, all / np / nplib:

| reference sizes | top 1 | top 3 | all peaks |
|---|---|---|---|
| as measured | 0.894 | 0.927 / 0.919 / 0.941 | 0.900 |
| × log-normal σ 0.5 (typical factor 1.6) | 0.892 | 0.914 | 0.895 |
| × log-normal σ 1 (typical factor 2.7) | 0.892 | 0.899 / 0.875 / 0.941 | 0.891 |
| × log-normal σ 2 (typical factor 7) | 0.886 | 0.898 | 0.889 |
| shuffled among the reference's peaks | 0.837 | 0.835 | 0.838 |
| positions only (ion present ≥ 0.1 %, sizes ignored) | 0.712 | 0.793 | 0.852 |
| Learned Physics w256 | | | 0.755 |

- Size errors up to a factor of ~3 cost little (top 3: 0.927 → 0.899). Fully random sizes still
  give 0.835. Positions carry most of the signal, and sizes refine it.
- Learned Physics (0.755) is below even "positions right, sizes shuffled" (0.835). So the model
  also gets positions wrong: true fragments are missing or get almost no intensity (see the 45 %
  of measured intensity at the floor, peak-band analysis above).

## 2026-11-24 — Where attention sits (LP vs Dcut), and a shortcut check for Dcut

**Architecture facts** (checked in code and checkpoints, user question):

| model | atom states → fragment state | attention |
|---|---|---|
| Learned Physics (w256, shipped) | GIN, then mean pools over fragment, cut atoms, atoms across the cut, rest | none (modules: atom/bond embeddings, GIN, head, comb head) |
| Dcut | GIN, mean over the fragment + (Dcut) mean pools over cut_in / cut_out / rest | peaks → fragments (cross-attention) and fragments → peaks (`--reverse`) |
| v6 (not shipped) | as LP | over the cut atoms, in the Peak Shape (comb) head only |

Dcut's cut pools carry nearly the information LP had from the start, which fits Dcut's gain
vanishing next to LP (Dcut + LP = D + Dphys + LP). Atom attention in the *intensity* head was
untested before 24 Nov.

**Shortcut check** (as for v7: does a decoy-trained model rank library-like structures up?).
Within-formula MRR alone (0–1, higher is better), 326 gate queries:

| | D | Dcut | LP (w256) |
|---|---|---|---|
| all | 0.571 | 0.598 | 0.589 |
| np_holdout (115) | 0.541 | 0.565 | 0.535 |
| nplib_holdout (211) | 0.587 | 0.616 | 0.619 |
| decoys mostly training molecules (> 0.14) | 0.633 | 0.659 | 0.665 |
| decoys mostly COCONUT-only | 0.508 | 0.536 | 0.514 |

Dcut's gain over D is the same for both decoy types (+0.026 / +0.028): no shortcut signature.

## 2026-11-24 — Depth-2 fragment slots for the peak-fragment model

`scripts/frag_cap_coverage.py`, 250 training molecules (median 24 heavy atoms), the 4,083
fragment events that explain their spectra's top-3 rows.

- Fragments per molecule: depth ≤ 1 median 85 (p90 113); depth ≤ 2 median 825 (p90 1,353,
  max 12,295). Enumeration time (300 DB molecules): 1.5 ms at depth 1, 50 ms at depth 2.
- In the training events, the top-3 rows' intensity is 55 % depth 1, 45 % depth 2.

Share of top-3 intensity whose fragment survives the cap (higher is better):

| slots | by physics weight | enumeration order |
|---|---|---|
| today: depth 1, first 128 | | 0.52 |
| 128 | 0.74 | 0.60 |
| 256 | 0.84 | 0.74 |
| 512 | **0.95** | 0.92 |
| 1024 | 0.99 | 0.97 |

Choice: depth 2, 512 slots by physics weight. Test molecules are larger, so their counts will be
higher, but the weight order cuts the least probable fragments first.

## 2026-11-24 — Dcut: the top-peak term would be inactive

`scripts/dcut_unexplained.py`, trained Dcut, six holdout batches: 72 % of the true candidate's
top-3 peaks have a depth-1 fragment-ion match (±3 H, 10 ppm), and the last cross layer assigns
**0.5 %** of them to 'unexplained' (all peaks 0.8 %; 0.2 % at initialisation, since the attention
bias starts on mass matches). The assignment already does what the term would teach. So the
term (`--w-top`, implemented) is left off in the Dcut runs, and only the fragment set changes.

## 2026-11-24 — Four parallel runs: top-peak objective and atom attention (in progress)

User design (2026-11-24): both base models, with and without atom attention, on parallel pods
(same cost, less waiting). All at $0.72/h (RTX PRO 4500); estimated ~$9 in total.

| run | base | change | control | log |
|---|---|---|---|---|
| top3 | LP w256 ep9 | + top-peak term (`train_toppeak.py`) | w256 | `build/pod_top3.log` |
| top3att | LP w256 ep9 | + top-peak term + cut-atom attention in the intensity head (`int_att`, zero-init) | top3 | `build/pod_top3att.log` |
| Dcut-d2 | Dcut recipe | depth 2, physics-weight selection, 512 slots | Dcut | `build/peakatom_Dcut_d2.log` |
| Dcut-d2att | Dcut recipe | as Dcut-d2 + cut-atom attention for fragment states (`frag_att`, zero-init) | Dcut-d2 | `build/peakatom_Dcut_d2att.log` |

**Top-peak term** (LP): for each training spectrum's 3 largest rows of clean pieces,
q · softplus(β (log(q/3) − log p)) / β, β = 4: smooth, ~0 within a factor of 3 of the observed
share (the tolerance the ceiling test showed is harmless). Top-k selection and the piece-peak
assignment come from the data. Shared peaks (split equally among contenders in the events) are
left to the cross-entropy: 34 % of top-3 rows are clean pieces (2.26 M rows, 770 k clean).
Constraint: held-out curve cross-entropy ≤ start + 0.02; above it the term's weight halves. Best
checkpoint: highest hit rate within the constraint.

**Checks before launch:** int_att at init gives w256's outputs exactly (difference 0.0;
3.18 M → 4.30 M parameters); CPU smoke tests of both trainers, and the gate loader reads the new
checkpoints.

Held-out molecules (curve cross-entropy lower is better; top-3 hit rate = share of clean top-3
rows predicted at ≥ 1/3 of their observed share, higher is better):

| | curve CE | top-3 hit rate |
|---|---|---|
| w256 (start of top3 and top3att) | 2.788 | 0.657 |
| top3, epoch 1 | 2.740 | 0.713 |

(2.788 differs from the 2.707 in earlier logs: this trainer holds out molecules and filters by
spectrum quality; only the change counts.) Decision: within-formula gate vs w256 for the LP runs,
vs Dcut for the Dcut runs, both splits, and the decoy-type split.

## 2026-11-24 — Top-3 coverage: formula lattice vs fragment tables

`scripts/top3_coverage.py` (user question: fragments are "lego chemistry", blind to
rearrangements). For the true structure of 392 gate queries (1,511 spectra), the share of the
intensity of each spectrum's 3 largest peaks (0.53 of the spectrum) with any explanation; higher
means more covered:

| representation | all | np | nplib |
|---|---|---|---|
| any sub-formula of the precursor (`casmi/annotate.py`, 10 ppm) | **0.909** | 0.970 | 0.875 |
| chance control (peaks shifted +0.4 Da) | 0.009 | 0.001 | 0.013 |
| depth ≤ 2 fragment ions (±3 H, isotopes) | 0.774 | 0.852 | 0.730 |
| depth ≤ 1 fragment ions | 0.504 | 0.556 | 0.475 |
| Learned Physics w256 predicts ≥ 0.1 % of the spectrum there | 0.640 | 0.760 | 0.570 |

- Formulas reach 13 points more than depth-2 fragments (nplib 15): the lego ceiling, ions that
  no bond-cut piece with ±3 H explains.
- Learned Physics loses 13 points against its own fragment table: true fragments it gives almost
  no intensity (the target of the top-peak runs).
- Depth 1 (the Dcut table today) covers half. Depth 2 gets three quarters (Dcut-d2 runs).
- Formula coverage is identical across a formula's isomers: headroom, not a discriminator.
  Plan revised: `meta/plan_formula_density.md` (2026-11-24 section).

## 2026-11-24 (afternoon) — Gate-identical dev set, prior off, per-class runs, plausibility, DiffMS ranking

**Dev set** (`scripts/build_dev_set.py`, np_tune, same construction as the gate): 125 queries,
8,200 within-formula candidates, 583 timsTOF spectra. Within-formula MRR (0-1, higher is better),
equal-weight z-sums, no documentation prior:

| Combination | dev np_tune cls2 wf | gate np_holdout cls2 wf | gate nplib cls2 wf |
|---|---|---|---|
| D | 0.558 | 0.541 | 0.587 |
| Dcut | 0.581 | 0.565 | 0.616 |
| LP (w256) | 0.542 | 0.535 | 0.619 |
| FW v1 | 0.561 | 0.520 | 0.473 |
| FW v2 final | 0.635 | 0.521 | 0.462 |
| D + LP | 0.652 | 0.636 | 0.685 |
| Dcut + LP | 0.658 | 0.649 | 0.678 |
| D + LP + S | 0.684 | 0.642 | 0.677 |
| D + LP + FW + S | 0.674 | 0.640 | 0.667 |

Dev reproduces gate np within 0.02 for D, Dcut, LP and combinations (Dcut - D: +0.024 on both);
FW v2 is the outlier (dev +0.10 above gate np, ~2 SE). At ~120 queries a model difference has a
95 % interval of about +-0.065. The top combinations lie within 0.01 of each other; the core is a
peak-fragment model (D or Dcut) + LP.

**Documentation prior** (window MRR@25, model D, c2, all formulas): prior alone 0.801 / 0.828 /
0.266 (np_tune / np_holdout / nplib cls2); doc-neutral (truth's n_pmid = window median) 0.137 /
0.166 / 0.174 (LB prior alone 0.10, 001). D + 0.1 prior doc-neutral is 0.03-0.09 below D alone;
a tie band (prior decides within k sd of the best model score) is the better form but still
below D alone when doc-neutral. Decision: development without the prior (meta/decisions.md).

**Per-class pipeline, prior 0** (model D, MRR@25): cls1 0.820 / 0.794 / 0.795, cls2 0.509 /
0.515 / 0.510, cls3 0.016 / 0.015 / 0.001 (np_tune / np_holdout / nplib). In cls2, 17-29 % of
queries carry a wrong library hit >= 0.7 (MRR 0.22-0.32 there vs 0.55-0.63 without); best cosine
separates cls1 from cls2 with AUC 0.80-0.86, and under a 15-30 % cls1 mix the hit threshold is
flat between 0.6 and 0.8 (+-0.005 vs 0.7): no threshold lever.

**Structure plausibility S** (RDKit Contrib NP-likeness and SA score,
`scripts/structure_prior_scores.py`; S = log P(natural OR synthesizable), product of the two
implausibilities): D + 1.0 S gives +0.03 on np_tune / np_holdout cls2, -0.013 on nplib. Truths
are more NP-like than their windows on the np splits (64th percentile), not on nplib (49th);
SA carries no signal. As a hard filter in the DB it is useless (wrong DB candidates are as
plausible as the truths).

**DiffMS pilot** (40 queries x 100 samples, 2.2 h on a GPU): truth among the samples 3 of 20 seen,
1 of 20 unseen; formula-correct 19-33 % of samples. Hard filter P >= 0.7 (keeps 93 / 88 / 77 % of
validation truths) removes 40 % of wrong formula-correct samples and keeps all 4 true ones. Then
ranked by FW / LP / FW + LP (`scripts/diffms_rank_pilot.py`): the unseen hit (casmi0028) is
rank 1 of 32 by FW and FW + LP (LP 5, random 16.5); top-1 Tanimoto on unseen queries FW 0.285,
LP 0.247, mean 0.246. Four hits: an anecdote; the bottleneck is generation.

**Submissions 026a/b/c** (prior 0; meta/submissions/026*.md): ablation chain 025 -> 026a
(prior 0) -> 026c (+ FW); 026b = FW alone. Pipeline FW scorer parity with the gate: exact.

## 2026-11-24 (evening) — Soft-graph energy pre-check (inverse generation on a bond-order matrix)

Question: would a cut-cost fragment energy (peak with heavy subformula F = atom subset m with F's
element counts; cost mT L(B) m = bond order cut) guide a generator toward the truth?
`scripts/softgraph_energy_check.py`, DiffMS pilot: 35 queries, truth vs 610 formula-correct wrong
DiffMS samples, top 30 peaks, 10 ppm, same subformulas for all candidates; 275 s CPU.

| energy (lower = predicted truth) | AUC truth < decoy (higher better, 0.5 none) | truth rank (lower better; random 9.71) | truth ranked 1st | Spearman(energy, Tanimoto) over decoys (negative good) |
|---|---|---|---|---|
| E_disc (integer m, <= 2 cleavage steps, miss 6) | **0.785** (P >= 0.7 decoys: 0.742) | 4.63 | 43 % | -0.008 |
| E_relax (m in [0,1], convex QP) | 0.546 (P >= 0.7: 0.496) | 9.03 | 17 % | -0.059 |
| explained share alone | 0.719 | 5.50 | — | +0.027 |

Integrality gap on truths: median 3.0 (E_disc 3.48 vs E_relax 0.46): fractional memberships spread
over the graph and cut almost nothing, so the relaxed energy loses the signal. The integer
energy separates truth from DiffMS samples but is flat in Tanimoto among the wrong ones (no
slope toward the truth). Conclusion: usable as a sample filter / discrete local-search objective;
gradient guidance on a soft B needs a tighter relaxation (integrality penalty, fragment
connectivity) before it is worth a GPU run.

**DiffMS 50 vs 500 diffusion steps** (same 23 pilot queries, 30 samples each; `artifacts/diffms_fast_out`
vs the first 30 pilot samples): valid 74 % vs 86 %, formula-correct 23 % vs 27 %, truth found 4/23 vs
4/23, mean best Tanimoto 0.334 vs 0.355 (100 samples at 500 steps: 4/23, 0.393). **50 steps is usable.**
Wall time ~0.9 vs ~2.0 s per sample (includes fixed overhead, possibly different GPUs): about 2x, not
10x; time the sampling loop alone on a T4 before sizing the Kaggle budget.

## 2026-11-24 (night) — Class-3 prior from PubChem formula coverage

`scripts/class3_coverage_check.py`: 451,217 COCONUT structures vs full PubChem (artifacts/db_full,
90M); label = not in PubChem (4.0 %, the class-3 kind). Feature n_pc = PubChem structures with
the molecule's formula. P(not in PubChem): n_pc 0 -> 100 %, 1 -> 14 %, 2-4 -> 9.5 %, 5-19 -> 6.4 %,
20-99 -> 4.4 %, 100-999 -> 3.1 %, 1000+ -> 2.8 %. AUC (0.5 none, higher better): -log(1+n_pc)
0.640, coverage vs median of same heavy-atom count and DBE 0.648, size alone 0.590; within size
bins 0.55-0.61 below 60 heavy atoms, **0.829 at >= 60**. A real but moderate router feature
(strong for large molecules); needs the predicted formula at inference.

## 2026-11-25 (evening) — LB probes, ICEBERG on Python 3.13, RunPod volume

**LB (public, MRR@25, higher better; SE ≈ 0.035):** 026p (026k + library-hit threshold 0.85)
**0.346**, −0.015 vs 026k 0.361 (noise): threshold stays 0.7. Today: 026d 0.342, 026k 0.361,
026l 0.338, 026m 0.351, 026p 0.346; "more data" fine-tunes do not move the LB, the pool does.
Pending on 26 Nov slots: 026n (pool + PMID ≥ 5, 975,653 rows), 026q (+ FragHub library,
1,092,966 library spectra loaded), 026r (Dcut for D), 026o v3 (ICEBERG), 026s (Dcut-d2).

**026o v2 was a no-op:** Kaggle image moved to Python 3.13; the ICEBERG package's bundled RDKit
2025.03 wheel is cp312, pip failed, 0 lists re-ordered. Fixed with a cp313 wheel dataset
(`casmi26-icewheels`) + `pipeline._ice_wheels_for_python`; v3 pushed 21:18 CET. Ship guards must
check counts, not just log lines.

**RunPod shared volume (60 GB quota; `df` shows the cluster, not the quota):** 38 → 28 GB after
recompressing four stored `.npz` training caches in place (`scripts/npz_recompress.py`, streamed,
CRC-checked): fragevents_full rows 8.78 → 0.90 GB, graphs 0.60 → 0.04, decoyevents rows 2.41 →
0.24, graphs 0.22 → 0.02. Load test fine (20.4M rows in 8.8 s). `train_fragapp_fast.py` now writes
them with `savez_compressed`. Depth-2 molstore (20 GB) copied from the Dcut-d2 pod's /tmp to
`/workspace/molstore_d2_512` (21:08 CET) for `--molstore-from` on a retry; volume ~48 GB used.
`train_peakatom.py` still has no resume (a crash mid-training restarts from step 0).

**Dcut-d2 / Dcut-d2att retrain (batch 32), 21:57 CET check:** both training since ~21:08 CET on RTX
PRO 4500 (GPU 97–98 %, 26–28 of 32 GB), 0.52 / 0.54 s per step, 200 min cap → ~23k steps, done
~00:30 CET; checkpoints pulled every 1,000 steps (48 / 50 MB, non-empty). Held-out cross-entropy
(lower better) vs Dcut at the same step: d2 0.240 vs 0.258 (5k), d2att 0.200 vs 0.231 (6k);
holdout top-1 pf (higher better) 0.916 / 0.924 vs 0.914 / 0.913. Early and noisy, slightly ahead.
22:12 CET: d2 step 7k held-out cross-entropy 0.212 (Dcut 7k 0.233), d2att step 8k 0.204 (Dcut 8k 0.216); Dcut ended at 0.197 (20k).

## 2026-11-26 (night) — probes submitted, Dcut-d2 / d2att done

- 01:11–01:26 CET: 026q, 026o v3, 026n, 026r submitted (4 of today's 5 slots), scores pending.
- 026o v3: ICEBERG ran (wheel swap OK): 360/388 molecules, 347 lists re-ordered, 434 s GPU.
- Training done ~00:20–00:27 CET, pods terminated. Final held-out cross-entropy (lower better):
  Dcut-d2 0.180 (23,126 steps), Dcut-d2att 0.168 (22,351), Dcut 0.197 (20k). Held-out top-1 pf
  (higher better) 0.932 / 0.945 / 0.921.
- ~03:45 CET: 026s (Dcut-d2, casmi26-inference-lp, models dataset re-uploaded) and 026t
  (Dcut-d2att, casmi26-inference-pool2) shipped via `build/launch_026st.sh`; one takes today's
  last slot, the other waits for 27 Nov 01:00 CET.
- ~03:55 CET: order switched at the user's request: 026t (d2att) takes today's last slot, 026s waits (`build/gate_026s.sh` → `build/submit_after.sh`).
- ~04:05 CET: local within-formula gates for Dcut-d2 / Dcut-d2att started (`build/gate_peakatom_Dcut_d2*.sh`, same recipe as `build/gate_Dcut.sh`; pids build/gate_d2*.pid), to compare against Dcut's 0.566 / 0.663 alone (np / nplib).

**Within-formula gate, Dcut-d2att** (04:20 CET; `build/gate_peakatom_Dcut_d2att.sh`, same 425 queries as Dcut; within-formula MRR 0–1, higher better; paired diff vs Dcut with 95 % bootstrap interval): np 0.577 vs 0.587 (−0.010; −0.047..+0.027), nplib 0.667 vs 0.673 (−0.006; −0.029..+0.018); D 0.565 / 0.650. Pipeline c2 (prior 0.1): np 0.691 / nplib 0.505 (Dcut 0.691 / 0.508). The 15 % lower training-holdout cross-entropy does not show on the validation splits: d2att = Dcut within noise. Dcut-d2 gate still running.

**LB, 26 Nov 05:00 CET** (public MRR@25, higher better; SE ≈ 0.035; base 026k 0.361):
026o ICEBERG top 40 lam 1 **0.372** (+0.011), 026r Dcut for D **0.368** (+0.007), 026q FragHub
library 0.361 (±0), 026n pool + PMID ≥ 5 0.356 (−0.005). All within noise; ICEBERG and Dcut both
point up. ICEBERG's +0.011 is a ninth of the public stack's forward-model step (+0.097), at only
7 min of GPU: room in top_n and lam.
- ~05:10 CET: 026u (Dcut + ICEBERG top 100 lam 1, casmi26-inference-ice) and 026v (Dcut + ICEBERG top 40 lam 2, casmi26-inference-ice2) shipped via `build/launch_026uv.sh` for 27 Nov slots (026s Dcut-d2 is also queued for them).
- 05:08 CET: Dcut-d2 gate had died silently after loading (likely OOM beside the d2att gate); rerun alone.
- ~05:30 CET: second-engine study started (plan workstream 2): `scripts/analog_window_vote.py` adds the analog vote (analog_ext index, exact modified cosine 300, c2 masks as the evaluator) to the saved Dcut gate windows (`artifacts/cmp/peakatom_Dcut.parquet`, 424 queries) -> `build/vote_Dcut_gate.parquet`; `scripts/second_engine_eval.py` scores add-z / RRF / leader-at-rank-2 variants vs Dcut alone (pre-registered: add 0.5, lead2).

**Second engine: analog vote on saved windows (05:15–05:45 CET; `scripts/analog_window_vote.py`,
`scripts/second_engine_eval.py`; window MRR@25, higher better; paired change vs base, 95 % CI).**
Vote = sim⁴-weighted mean Tanimoto of each window candidate to the query's ≤ 50 analogs (index
`artifacts/analog_ext`, exact modified cosine on 300 rows, c2 masks as the evaluator); combined as
z(base) + w · z(vote) within the query. Pre-registered: add 0.5 and lead2.

| base (queries np / nplib) | base np | + vote 0.5 np | base nplib | + vote 0.5 nplib |
|---|---|---|---|---|
| Dcut alone (125 / 299) | 0.572 | **0.636** (+0.064; +0.014..+0.113) | 0.603 | **0.630** (+0.026; +0.002..+0.050) |
| shuffle control: analogs of the mass-neighbour query | 0.572 | 0.501 (−0.071) | 0.603 | 0.533 (−0.071) |
| full 026c stack `final` (101 / 99) | 0.656 | **0.708** (+0.052; +0.004..+0.101) | 0.619 | 0.643 (+0.024; −0.025..+0.073) |

Within-formula MRR moves the same way. RRF and the leader-at-rank-2 insertion do nothing (±0.01);
add 1.0 overshoots. The shuffle control rules out a library-likeness shortcut: the gain needs this
query's own analogs. 0.17 s/query. Next: vote as a third z-term in the top-64 rescore (LB probe).
- ~06:10 CET: vote built into the pipeline (`LearnedConfig.vote_weight`, `LearnedRanker.vote_rescore`, pipeline cfg `analog_vote`); smoke test 4 molecules: 18–21 of 25 positions change, rank 1 fixed, no extra time. 026w (026r + vote 0.5) shipped (`build/ship_026w.sh`, dataset casmi26-analog).
- 06:28–07:33 CET: kernels done for 026t (d2att, 25.9 s/mol), 026u, 026v and 026w (vote, 17.2 s/mol). 026u took the last 26 Nov slot (ref 58928626); 026t, 026v, 026w retry for 27 Nov; 026s waits for 026t. Dcut-d2 gate died again at ~04:12 (likely OOM next to the vote/smoke jobs); restarted alone 07:36 (pid 1354934).

**Within-formula gate, Dcut-d2 and Dcut-d2att vs Dcut** (08:37 CET; `build/gate_peakatom_Dcut_d2.sh`, same queries; within-formula MRR 0–1, higher better; paired diff vs Dcut, 95 % bootstrap):

| model | np alone (sim_pf) | nplib alone | np combined (sim) | nplib combined | pipeline c2 np / nplib (window MRR@25) |
|---|---|---|---|---|---|
| Dcut | 0.566 | 0.663 | 0.587 | 0.673 | 0.691 / 0.508 |
| Dcut-d2 | 0.582 (+0.016; −0.029..+0.064) | 0.674 (+0.012; −0.020..+0.043) | 0.565 (−0.022; −0.059..+0.014) | 0.681 (+0.008; −0.014..+0.031) | 0.699 / 0.516 |
| Dcut-d2att | 0.574 (+0.009; −0.042..+0.063) | 0.667 (+0.005; −0.028..+0.034) | 0.577 (−0.010; −0.046..+0.026) | 0.667 (−0.006; −0.030..+0.017) | 0.691 / 0.505 |

All within noise. Depth 2 nudges the model score alone up on both splits (d2 slightly more than d2att), but the combined score loses it on np. Lower held-out cross-entropy (0.180 / 0.168 vs 0.197) again does not transfer. LB verdict from 026s / 026t (27 Nov).

## 2026-11-26 (morning) — Analog-derived candidates in the learned pipeline (class 3)

- `casmi/candidates/learned.py`: `LearnedConfig.generate` / `gen_max_total`; `LearnedRanker.query_analogs` (shared by the vote and generation), `generated` (products of `casmi.candidates.generate` from the query's analogs join the window, index < 0, documentation 0, dedup against library hits and the window), `window_fp` (fingerprints of generated rows on the fly). Diag windows get a `gen` column. Pipeline cfg `generate: true` (needs `analog_vote`); evaluator `Learned` takes `analog_vote` / `analog_exact` and masks the index per condition like the library.
- `generate.py`: seven reverse transforms added (−C2H4, −O2, −coumaroyl, −galloyl, −glycolyl, −CH2O, −Cl); each checked on a test molecule (one product, exact delta).
- Smoke test (08:41 CET, 026w stack = Dcut + Dphys + LP + FW + vote 0.5, c3, 5 + 5 queries): generation added 0–45 candidates per window; in 5 of 10 queries the (DB-removed) answer was generated, window ranks 2, 5, 8, 17, 22. c3 MRR@25 np 0.000 / nplib 0.103 (vs ≈ 0 without generation). 16.7 s/query.
- 08:49 CET: full check started, 150 queries/split, c3 + c2, generation on (`build/gen_on.log`, pid in `build/gen_on.pid`); generation-off c2 control to follow.
- 08:55 CET: gen_on uses 6 GB RSS (2 GB left), so the generation-off c2 control (`build/gen_off_after.sh`, log `build/gen_off.log`) starts after it. ETA: gen_on ~11:45, gen_off ~13:15 CET.
- LB 026u (Dcut + ICEBERG top 100, λ 1) **0.371** vs 026r 0.368 (+0.003) and 026o (D base + ICEBERG top 40) 0.372. One rank-1 hit on the public LB is 0.008, so every 026 difference since 026k is ≤ 1–2 hits: Dcut − D +0.007, ICEBERG on D +0.011, ICEBERG on Dcut +0.003.

## 2026-11-26 — Plausibility prior: NP-like OR easy to make (user idea; spectrum-free check)

`scripts/plausibility_check.py`: 150 structures per split, each truth vs up to 300 same-formula decoys from the gate pool (DB rows in train or COCONUT); RDKit contrib NP-likeness (Ertl), SA score (as −SA, "easy"), and max of the two per-query z-scores. Within-formula MRR / AUC of the truth (higher better; AUC 0.5 = chance):

| split (n) | NP-likeness | easy (−SA) | max(z NP, z easy) |
|---|---|---|---|
| e180_holdout (143, drug-like) | 0.093 / 0.421 | 0.156 / **0.547** | 0.115 / 0.454 |
| np_holdout (115) | 0.213 / **0.645** | 0.160 / 0.567 | 0.191 / 0.637 |
| nplib_holdout (127) | 0.286 / 0.565 | 0.176 / 0.479 | 0.223 / 0.496 |

Each score helps only its own side (NP-likeness on np, ease on e180) and hurts or is neutral on the other; the max does not get both, it lands between. Reason: the pool is already train ∪ COCONUT, so the decoys are themselves NP-like or easy to make, and max(·) is high for most of them. Signal is weak (AUC ≤ 0.65; models reach within-formula MRR 0.57–0.67). Not pursued as a prior.
- 10:18 CET: 026x (026w + generation) shipped on casmi26-inference-ice for the 5th 27 Nov slot; generation-off c2 control dropped (user: validation unnecessarily thorough). gen_on run continues for the miss breakdown.
- 10:25 CET: gen_on c3 done (275 queries): **c3 MRR@25 np_holdout 0.220 / nplib_holdout 0.104** (≈ 0 without generation); c2 half running.

## 2026-11-26 — Dcut_np8: training negatives from the inference pool

Train/inference mismatch: inference windows come from db_np (638k, NP pool), training window negatives from the full DB (2.84M), of which ~22 % are db_np rows. `train_peakatom.py --neg-pool artifacts/db_np/candidates.parquet --neg-pool-bias B`: the n_sample negatives with graphs are drawn from the 64 window negatives with weight B for db_np rows (B = 8 → ~69 % pool rows); holdout batches stay uniform so held-out cross-entropy remains comparable with Dcut. Run `build/run_peakatom_Dcut_np8.sh` (Dcut recipe otherwise unchanged), pod yjm0liunv2v7ri, RTX PRO 4500, $0.72/h, started 10:26 CET, ~3 h.
- ~10:40 CET: the five per-probe submit loops (026s/t/v/w retries, 026x) replaced by one ordered queue `build/submit_queue.sh` (pid in build/submit_queue.pid): after 00:00 UTC submits 026x (if its guards pass), 026w, 026s, 026t, 026v, in order of expected LB score (user request).
- ~10:55 CET: **Dcut-d2att_np8** (user): fine-tune of Dcut-d2att with the same pool weighting (`--resume-weights` added to train_peakatom.py: full state dict after the base init), 8k steps, lr 2e-5 / 1e-4, warmup 200, depth-2 molstore copied from /workspace/molstore_d2_512; `build/run_peakatom_Dcut_d2att_np8.sh`, second pod, ≤ 3 h cap.

## 2026-11-26 — Public notebooks review 3 (`meta/public_notebooks_review_3.md`)

- The 0.509 "47.7M Virtual Natural Products" tier (ishankarnick/casmi26-vt0, CC BY-NC-SA) = the public pipeline's 45 one-step transforms applied to the whole 710k shared pool (DB-seeded generation, the user's 26 Nov idea), gated: last cell, only molecules with a confident library match / ext rank-1 change / negative mode; ≤ 8 inserts as a block from rank 3, ranks 1–2 locked, margin 1.0 (1.5 for rank 1). Public LB +0.004 on the 0.505 base (+0.001..+0.008 on older bases); 0.000 on molecules without a confident match → overlaps our analog-seeded generation (026x).
- E180X 1.1 +0.000 (tied twice); adduct-gated rank 1 unscored; 0.511–0.516 titles are unscored forks. Real public frontier ≈ 0.509.
- Probes for us: generated candidates as a gated block at ranks 3–10 (if 026x underperforms); in-house DB-seeded virtual tier (low priority, ≈ +0.004).
- 11:20 CET: **026y** (diagnostic, user: run on 27 Nov): pipeline `probe: "weak"|"strong"` (casmi/pipeline.py; strong = best library cosine ≥ 0.825 or any negative spectrum, counted and printed); 026r + probe weak pushed as casmi26-inference-probe v1. Queue rewritten: 026x, 026w, 026y, 026s, 026t on 27 Nov; 026v to 28 Nov. `build/stop_ship_026x.sh` stops 026x's own submit loop once its guards pass (no double submit).
- ~12:05 CET: gen_on c2 done: np 0.605 / nplib 0.498 (MRR@25, prior 0, full 026w stack + generation). Control simulated inside the same windows (generated rows removed / moved), MRR@25 higher better:

| placement | c2 np | c2 nplib | c3 np | c3 nplib |
|---|---|---|---|---|
| off | 0.607 | 0.584 | 0.000 | 0.000 |
| mixed into the window (026x) | 0.598 | **0.501** | 0.212 | 0.106 |
| best 8 as a block from rank 3 | 0.597 | 0.563 | 0.102 | 0.056 |
| block from rank 2 | 0.566 | 0.526 | 0.149 | 0.074 |

  Mixed generation loses 8 of 139 nplib c2 rank-1 hits to generated siblings (−0.083); break-even needs class 3 ≈ 0.3–0.8× class 2. Block from rank 3: −0.02 for half the class-3 gain. → `LearnedConfig.gen_block_start / gen_block_n`; **026x2** (block from rank 3) shipped on casmi26-inference-gen and takes 026x's 27 Nov slot; 026x and 026v move to 28 Nov. Also fixed: diversity fingerprints after the window re-sort (`window_fp(win)`, not the pre-sort array; diversity is 0 in all shipped cfgs).
- Pods: **Dcut-d2att_np8** done 11:53 CET (8k steps; held-out cross-entropy 0.160 vs parent 0.168, lower better, uniform holdout negatives), local gate started. **Dcut_np8** at step 14k: 0.200 vs Dcut 0.205 at 14k.
- 13:26 CET: 026x (mixed) kernel v5 COMPLETE (17.9 s/molecule), guards passed, own submit loop stopped (queue: 28 Nov). 026y kernel v1 COMPLETE (14.6 s/molecule); on the local stand-in test all 400 molecules are "strong" (cosine-1.0 enveda-180 copies), so the stratum split happens only in Kaggle's hidden-test rerun.
- 12:26 CET: **Dcut_np8** done (20k steps, 3.0 h, ≈ $2.2): held-out cross-entropy 0.195 vs Dcut 0.197. Local gate queued after d2att_np8's (`build/gate_np8_after.sh`).

**Within-formula gate, Dcut-d2att_np8** (13:50 CET; `build/gate_peakatom_Dcut_d2att_np8.sh`, same queries; within-formula MRR 0–1, higher better; paired diff, 95 % bootstrap):

| | np alone | nplib alone | np combined | nplib combined | pipeline c2 np / nplib |
|---|---|---|---|---|---|
| d2att_np8 | 0.566 | **0.690** | 0.577 | 0.677 | 0.693 / 0.511 |
| vs d2att | −0.008 (−0.040..+0.026) | **+0.023 (−0.000..+0.048)** | +0.000 | +0.010 (−0.006..+0.025) | d2att 0.691 / 0.505 |
| vs Dcut | +0.000 | +0.028 (−0.005..+0.058) | −0.010 | +0.003 | Dcut 0.691 / 0.508 |

Pool-weighted fine-tune: nplib model-alone +0.023 vs its parent (interval just touching 0), np flat; the best nplib model-alone score so far. LB slot on 28 Nov.
- ~14:00 CET: two fine-tune pods queued (`build/run_peakatom_Dcut_d2att_np8b.sh`: 12k more steps from d2att_np8; `build/run_peakatom_Dcut_d2_np8.sh`: Dcut-d2 + pool negatives, 8k steps). First attempt: no ≥ 32 GB GPU in stock; scripts retry every 5 min for 1 h.

**Within-formula gate, Dcut_np8** (from scratch, pool negatives ×8; done ~14:30 CET; same metric as above): model alone np 0.592 vs Dcut 0.566 (+0.026; −0.010..+0.063), nplib 0.658 vs 0.663 (−0.004; −0.031..+0.022); combined np 0.588 (+0.001), nplib 0.665 (−0.008). Pipeline c2 np 0.676 / nplib 0.512 (Dcut 0.691 / 0.508). Flat: the from-scratch run leans up on np, the d2att fine-tune on nplib, both inside noise. Pool-weighted negatives: no clear local gain; LB decides (28 Nov).
- 14:45 CET: `build/keep_waiting_pods.sh` relaunches both fine-tunes while no GPU is in stock, until 23:00 CET (user: keep waiting).
- 14:42 CET: d2_np8 got a pod (6x0qsha5e3sfsg, RTX PRO 4500), training from 14:47; d2att_np8b still waiting.

- 26 Nov 15:59 CET: Dcut-d2_np8 done and downloaded (8k steps fine-tune of Dcut-d2, pool negatives x8). Held-out cross-entropy (lower better) 0.170 final vs parent Dcut-d2 0.180. Gate (within-formula, np/nplib c2, 300 q) started 19:00 CET (late: not auto-chained).
- 26 Nov ~18:00 CET: Dcut-d2att_np8b got a pod; 12k more steps from d2att_np8 done, held-out cross-entropy 0.157 (d2att_np8 0.160, d2att 0.168). Downloading at 19:00 CET.
- 26 Nov 21:25 CET: Dcut-d2_np8 gate (vs parent Dcut-d2, within-formula MRR 0-1 higher better, paired diff [95 % CI]): model alone np 0.587 (+0.005 [-0.022..+0.033]), nplib 0.696 (+0.022 [-0.002..+0.046]); combined np 0.575 (+0.010), nplib 0.686 (+0.005). Pipeline c2 MRR@25 np 0.678 / nplib 0.519 (Dcut-d2 0.699 / 0.516). Same pattern as d2att_np8: nplib model-alone +0.02, nothing else clear. Candidate for a 28 Nov slot.
- 26 Nov 21:25 CET: d2att_np8b: download salvaged (final rsync timed out) but model.pt is the step-12000 checkpoint; chained gate never fired (waited for the "downloaded to" line), gate started manually 21:25 CET.
- 27 Nov 04:45 CET LB: 026w (026r + analog vote) 0.360; 026x2 (+ generation block rank 3) 0.358; **026y (weak stratum only) 0.127** → our strong stratum 0.241 vs public 0.373, weak equal (0.127 both). The gap to the public 0.50 sits entirely in library-hit ≥ 0.825 / negative-mode molecules. 026s, 026t pending. 026x not submitted (daily cap).
- 27 Nov 04:50 CET: d2att_np8b gate died silently after loading (likely OOM overnight); relaunched.
- 27 Nov 05:00 CET: added probe modes "neg" (molecules with any negative spectrum) and "poshit" (positive only, best library cosine >= 0.825) to pipeline.py; 026z1 (neg) and 026z2 (poshit) = 026r lists on that sub-stratum only, shipping to casmi26-inference-probe in sequence (build/ship_026z.sh) for 28 Nov slots. neg + poshit = 026y's strong stratum (0.241 of 026r).
- 27 Nov 05:15 CET: rank-based fusion question (user). learned.py diag windows now also store sim1 (first model alone) and fw (formula-word alone). New scripts/rank_fusion_eval.py compares on saved windows the current z-sum with RRF (k 5/20/60), Borda, median rank and a rank-1 consensus rule (>= 2 of 4 models agree). Queued eval: 026r stack, np/nplib c2, 200 q each -> artifacts/cmp/rankfuse_026r.parquet (build/run_rankfuse_eval.sh, after the np8b gate).
- 27 Nov 05:12 CET: scripts/model_rank_table.py (user request): per-model answer rank inside the top 64 (Dcut, Dphys, Learned Physics, formula-word, z-sum), Spearman correlations of answer ranks and of whole orders, oracle 'any model rank 1', and a tiny listwise MLP combiner on reciprocal ranks (± z-scores), 5-fold CV over queries. Smoke-tested; runs automatically after the rankfuse eval (build/after_rankfuse.sh -> build/model_rank_table.txt).
- 27 Nov 05:15 CET: np8b gate stopped (user: defer); rankfuse eval runs now, np8b gate re-queued after the rank analyses (build/after_rankfuse_np8b.sh).
- 27 Nov 05:50 CET: negative-mode plan (user OK). casmi/models/data.py SamplerConfig.mode_only + train_peakatom.py --mode-only {negative,positive} (keeps only that polarity's spectra, incl. the holdout). Launched Dcut_neg on RunPod: fine-tune of Dcut, negative spectra only, 8k steps, lr 2e-5/1e-4, batch 64 (build/run_peakatom_Dcut_neg.sh). Train data: 25 % of spectra negative (640k, 112k structures). Stand-in test: 31 % of molecules have >= 1 negative spectrum. Not smoke-tested locally (RAM held by the rankfuse eval); the pod log is the smoke test.
- 27 Nov 05:55 CET: Dcut_neg attempt 1 crashed in 1 min (my bug: filtered win_lo/win_hi, which are per DB row); fixed (only per-spectrum arrays filtered, count printed), relaunched.
- 27 Nov 06:05 CET: the 5 'unscored' answers are large molecules (C41-C56, 65-68 heavy atoms): LearnedPhysicsScorer max_heavy = 60 skips the whole window (formula-word scores them; my per-compound table had used LP's rows for FW too, fixed). ~4 % of np_holdout compounds; the hidden test goes to 1,159 Da. Candidate change: max_heavy 80 (fragmenter cap).
- 27 Nov 06:20 CET: scripts/heuristic_combiner.py (baseline combiner, thresholds fitted on the other split). On 124 np / 139 nplib queries (partial): override@1 / @2 (z-sum unsure + one model confident) fire rarely (2 / 10 queries), ~0. majority@1 (2 of Dcut/Dphys/LP agree vs z-sum) splits apart: np top-1 -0.081 [-0.137..-0.032] (+1/-11), nplib +0.065 [+0.007..+0.129] (+15/-6). Reading: formula-word's vote inside the z-sum helps on np (timsTOF, test-like) and hurts on nplib, as the 026c LB already suggested. No ship.
- 27 Nov 06:40 CET: rank analysis on the full rankfuse_026r run (026r stack, c2, 125 np / 197 nplib; build/model_rank_table.txt, build/model_rank_per_compound.txt). Top-1 inside the top 64 (0-1, higher better): np Dcut 0.421, Dphys 0.372, LP 0.430, FW 0.198, z-sum 0.537, oracle 0.587; nplib Dcut 0.535, Dphys 0.517, LP 0.488, FW 0.233, z-sum 0.506 (< Dcut), oracle 0.669. Spearman of answer ranks: Dcut-Dphys 0.90 (redundant), LP 0.58-0.65, FW 0.35-0.46 (most complementary, weakest). Margin (top - 2nd, in sd) predicts top-1 correctness: AUC 0.74-0.78 for Dcut/Dphys/LP, 0.64 FW.
  Fusion variants vs z-sum (window top-1): rank fusion / median / consensus / NN combiner (rr, rr+z, rr+z+margins, 5-fold) all +0.02..+0.05 on nplib and 0 or negative on np (best np: NN rr+z+m +0.008, n.s.). Rebuilt z-sum ablation (reproduces the pipeline exactly): no LP np top-1 -0.112, nplib -0.060 (LP load-bearing); no FW np -0.016, nplib +0.065; FW 0.5 np +0.008, nplib +0.022; FW off on negative-only queries np 0, nplib +0.011. Pooled negative-only z-sum 0.385 < Dcut 0.462 comes from nplib (34 of 39). No combiner ships; candidate LB probes: FW weight 0.5; LP max_heavy 60 -> 80.
- 27 Nov 06:50 CET LB: 026s (Dcut-d2 for D) 0.366, 026t (Dcut-d2att) 0.363 vs 026r (Dcut) 0.368. Depth 2 does not pay on the LB; the np8 fine-tunes of d2/d2att (local: model-alone nplib +0.02, stack ~0) are dropped from the 28 Nov slots.
- 27 Nov 07:00 CET: np8b gate stopped (np8 dropped). Started c1 eval of the 026r stack (answer's other spectra stay in the library; nplib + np, 200 q each, query_info with best_cos / top_is_answer / answer_cos) to measure the library-hit merge, where the strong-stratum LB gap sits (build/run_c1lib_eval.sh).
- 27 Nov 07:20 CET: per-molecule combiner prep (user: each query has several spectra, needs its own combiner). Today: Dcut/Dphys merge all query spectra into one 96-token consensus list (trained with sets of up to 9) + two-tower mean; Learned Physics = mean log-likelihood over spectra; formula-word = mean; library = best cosine. Added per-spectrum capture: LearnedPhysicsScorer / FormulaWordScorer .last_each, diag windows get phys_each / fw_each / tt_each (lists in query-spectrum order) + spec_meta (modes, adducts, CEs, peak counts). Smoke test on a stand-in molecule: per-spectrum values average to the old score exactly. Spectrum counts: stand-in test 1-5 spectra for 397 of 400 molecules (73 % one adduct), validation has 6+ spectra for 32 % of queries (rank-1 much lower there); judge on <= 5 spectra. On <= 5 spectra the picture holds: np z-sum 0.539 vs Dcut 0.449; nplib z-sum 0.534 vs Dcut 0.573.
- 27 Nov 07:35 CET: (1) evaluate.py --test-like-spectra: each query keeps a random subset of its spectra, count drawn from the stand-in test distribution (1-9 spectra: 55/97/99/106/24/14/2/2/1), seeded by qid; dropped spectra go neither to the query nor the library. (2) Floor peaks (user: low-information spectra dominated by equal-height peaks): in the stand-in test, 13.7 % of negative spectra vs 0.8 % of positive have >= 30 % of peaks at the lowest intensity level (detector floor; ~0.1 % of intensity, but after the 0.001 filter + sqrt they weigh ~0.04 each); negative spectra have a median of 34 real peaks vs 196. spec_meta now carries floor_share per spectrum. Queued: c2 eval with per-spectrum scores + test-like spectra after the c1 run (build/run_perspec_eval.sh).
- 27 Nov 06:55 CET: stopped the c1 run (150 nplib queries kept in *_qinfo.partial.parquet) and the queued per-spectrum run: superseded by a score cache (user: model scores stay the same while we work on combining).
- 27 Nov 07:10 CET: score cache. evaluate.py cfg cache_lib + cache mode in LearnedRanker: every (query spectrum, library row) cosine with the library row's structure/adduct/CE/instrument/source; library-hit structures stay in the window; physics_top 128; per-spectrum LP / FW scores + spec_meta. Run under c1 (c2 = drop library rows of validation structures, c3 = drop the answer from the window, offline). Smoke test (3 nplib queries) OK; notes: Dcut's two-tower embeds the merged query (one value per molecule), LP skips low-precision spectra. Full run: np + nplib 200 each, test-like spectra, interleaved, ~16 s/query -> ~1.8 h (build/run_cache_eval.sh -> artifacts/cache/c1_026r_*).
- 27 Nov 07:13 CET: cache run crashed on the first query without library spectra in the window (empty lib_row array became float); fixed (int64), restarted.
- 27 Nov 07:35 CET: long table (scripts/long_table.py -> artifacts/cache/c1_026r_long.parquet; one row per query spectrum x candidate x evidence source, library rows per reference spectrum with its adduct/CE/source). First 25 queries: reference cosine answer vs decoy by context: different adduct = no signal (answer 0.04-0.10 vs decoy 0.02-0.06); same adduct dCE <= 10: answer mean 0.68 / 55 % >= 0.7 vs decoy 0.12 / 1 %; dCE > 25: 0.30 / 10 %. Library score variants (c1, 19 queries with the answer among library structures, leave-one-query-out log-ratio table per (adduct match, dCE bin, cosine bin)): today's mean best cosine top-1 0.895; sum of log-ratios 0.737; mean 0.789; best log-ratio per spectrum then mean 0.947 (fixes both of today's misses, ATBZZ, BDCDN). n tiny; recheck as the cache fills.
- 27 Nov 07:55 CET: negative evidence (cache, 100 queries). (a) Demote DB candidates whose comparable references (same adduct, dCE <= 25) all mismatch (best cos < 0.2-0.4): fires on 9-11 decoys / np query, c2 MRR 0.598 -> 0.598-0.602 (no effect), c1 wrongly demotes the answer 1-3x on np. Reason: decoys ranked above the answer are 96-97 % same-formula isomers, only 11 % (np) / 0 % (nplib) have comparable references. (b) Per-spectrum aggregation of LP + FW inside the rebuilt LB stack, multi-spectrum queries: mean (today) np 0.457 / nplib 0.462 top-1; min 0.429 / 0.346; mean - 0.5 sd 0.514 / 0.423 (n 35 / 26, noise level).
- 27 Nov 08:05 CET: per-spectrum Dcut / Dphys option (cfg spectrum_each: each query spectrum scored alone -> diag dcut_each / dphys_each). Queued after the cache run, without LP / FW (fast), same queries and test-like subsets (build/run_each_eval.sh -> artifacts/cache/c1_026r_each_*). LP / FW aggregation grid (78 multi-spectrum queries): mean vs max / mean-0.5sd / peak, floor or polarity weights / drop floor-heavy all within +-1 answer -> keep mean.
- 27 Nov 08:10 CET: per-spectrum run without Dphys (user: Dphys no longer needed); cfg_each_eval.json model2 removed.
- 27 Nov 08:25 CET: polarity plausibility (expert heuristic: [M-H]- needs an acidic site), cache 175 queries. Acidic site (COOH, phenol OH, SO3H/sulfate, P-OH, imide / sulfonamide NH) in queries with >= 1 negative spectrum: answers 0.63 vs same-formula decoys 0.62 (no separation); 23 of 69 such answers have none. Demoting no-acid candidates when a negative spectrum is present: np top-1 0.413 -> 0.261, nplib 0.391 -> 0.304; only for all-negative queries: no change. Dropped.
- 27 Nov 08:45 CET: query x reference matrix reduction (scripts/matrix_reduce.py; cell logit on cosine + adduct/dCE/source context, log-sum-exp per candidate, optional log(n cells) term, fitted on the other split). First 'sparse' test thinned only the answer's references -> leak (the count term marks the answer; np 0.36 -> 0.77 was spurious). Fair version (every structure keeps 1-3 refs): learned 0.522 / 0.402 vs today 0.478 on np, tie / worse on nplib; full c1: no-count learned np 0.848 vs 0.783 but nplib 0.946 vs 0.982. No consistent win. np c1 misses (20 of 92): 18 are same-formula isomers with real references scoring higher (median gap ~0.05), 3 are [M+Na]+ queries won via cross-adduct references; same-adduct-only cells: np 0.786 vs 0.796, no gain. Library cosine cannot separate these isomers.
- 27 Nov 09:05 CET: library merge on the cache (247 queries, c1 vs c2 masks, answer in window, rank-1 share np/nplib): today (hits >= 0.7 first) c1 0.711/0.738, c2 0.368/0.398; z-sum only 0.430/0.466 both; fused z + 2 x cos/0.25: c1 0.807/0.738, c2 0.167/0.243; grid of hit threshold x fusion weight, a per-molecule hit-trust logistic (top-hit cosine AUC 0.79, model agreement 0.73; cross-fitted), and within-formula reorder of the top 40 incl. hits (public forward-model step) all trade c1 against c2 one-for-one; c1/c2 average never beats today (np 0.539). In c2, 31 % of np queries have a decoy isomer hit >= 0.7. The LB (026p: 0.85 threshold, toward c2, -0.015) suggests the hidden strong stratum is c1-like -> LB probe on the c1 side: fused library cosine (w 1-2) or within-formula reorder with lib weight 2 (np c1 +0.07..+0.10).
- 27 Nov 09:15 CET: hedging the library-first rule (model's #1 inserted at rank 2, or #1/#2 at 2/4, or hits and model candidates interleaved): MRR np c1 0.780 -> 0.771-0.778, c2 0.515 -> 0.521-0.524; nplib +0.002-0.004; top-1 unchanged. Negligible: in isomer-hit cases the models' own #1 is rarely the answer either. No fused-library LB probe (c2 cost one-for-one).
- 27 Nov 09:25 CET: user's slot rule (#1 consensus, #2 Dcut's #1, #3 LP's #1 unless already placed, ...; and round-robin variants), cache 247 q: MRR np c1 0.780 -> 0.770-0.781, c2 0.515 -> 0.506-0.514; nplib +0.006..+0.011; top-5 +0.02..+0.04 (answers move from deep ranks into 3-5, but consensus #2 is as good as Dcut's #1, so MRR is flat). Best overall: '#1 cons, #2 Dcut #1, #3 LP #1, then cons' (np -0.004, nplib +0.011).
- 27 Nov 08:45 CET: cache run done (325 queries, 10.9 s/query); per-spectrum Dcut run done (2.5 s/query). Started Dcut_neg scoring of the same 325 queries (Dcut_neg as the only model; build/negmodel_eval.log).
- 27 Nov 08:55 CET: Dcut merged input vs per-spectrum scoring (205 multi-spectrum queries, Dcut alone, top-1): merged np 0.418 / nplib 0.518; mean of per-spectrum scores 0.385 / 0.518; mean of per-spectrum z 0.352 / 0.509; max z 0.385 / 0.474; peak-weighted 0.363 / 0.500; merged + per-spectrum z 0.396 / 0.509. Merging wins (user's worry not borne out). Exception: all-negative queries (n 27) merged 0.407 vs per-spectrum z mean 0.519 (+3 queries; noise-level).
- 27 Nov 09:00 CET: Dcut_neg vs Dcut, model alone, c1 window, 325 cached queries (top-1 / MRR, higher better): all-negative np (13) 0.231 / 0.385 vs 0.231 / 0.378; nplib (37) 0.595 / 0.736 -> 0.649 / 0.758 (+2 queries); mixed equal; all-positive worse (np 0.431 -> 0.338, expected for a negative-only fine-tune). Routing negative-only queries to Dcut_neg: +2 of 50, noise level. Not pursued further.
- 27 Nov 09:10 CET: box-profile library score (scripts/box_profile.py; per 0.02 Da bin presence share + intensity across same-adduct references vs the query spectrum; explained - robust-missing - unexplained) vs today's mean-of-best cosine, answer's rank among structures with references, c1: np (122) box 0.770 / consensus cosine 0.746 / today 0.828 top-1; nplib (133) 0.977 / 0.962 / 0.985. Worse: averaging references across energies/instruments washes out the one comparable reference the max picks.
- 27 Nov 09:20 CET: box profile from comparable references only (same adduct, |dCE| <= 15, >= 2 refs; else today's cosine): 2,180 of 6,571 candidate scores have such profiles; np top-1 box 0.705 / consensus 0.721 vs today 0.828; nplib 0.970 / 0.955 vs 0.985. Worse again (mixing two score scales also hurts). Box-profile idea dropped.
- 27 Nov 09:40 CET: documentation prior on the cache (today's order + w x z(prior), also breaking ties among library hits). Cached 'prior' column leaks under the c2 view (c1 run: dep_spectral unmasked). Leak-free PMID-only prior (log1p n_pmid from the DB; literature, not spectra): rank-1 np c1 0.734 -> 0.798 (w 0.15) / 0.815 (w 0.6), np c2 0.371 -> 0.524 / 0.613; nplib c1 0.783 -> 0.783 / 0.756, c2 0.372 -> 0.428 / 0.422; isomer-hit queries MRR np 0.216 -> 0.336, nplib 0.325 -> 0.313. Caveat: validation answers are well documented by construction (structures with library spectra: mean log1p PMID 3.17 vs decoys 0.34; 40 % have 0 PMIDs). LB history: prior 0.1 (old form, DB candidates only) +0.002 (026a). Candidate LB probe: PMID prior w 0.15, applied in the window and among hits.
- 27 Nov 10:00 CET: 027a = 026r + literature prior (LearnedConfig.pmid_weight 0.15: + w x std(window score) x z(log1p n_pmid) over the mass window; library hits reordered by cosine + 0.25 w z). 027b = 026r + Learned Physics max_heavy 80 (new cfg key lp_max_heavy; pipeline prints the limit). 027c = 026r with formula-word weight 0.5. Smoke test of 027a (6 np queries, c2) ran clean. Ships chained (build/ship_027.sh); 28 Nov queue (build/submit_queue_28.sh): 026z1, 026z2, 027a, 027b, 027c after 01:00 CET.
- 27 Nov 09:35 CET: attribution probe moved up (user: why wait): 026z3 = public 0.488 reference notebook + one appended cell keeping lists only for molecules with any negative spectrum (mask from test.parquet; same as our 026z1). Pushed bindewald/casmi26-ref-488-neg v1. 28 Nov queue now 026z1, 026z3, 026z2, 027a, 027b; 027c moves to 29 Nov.
- 27 Nov 10:30 CET: 027d out-of-pool probe (user: 'weighing the universe'): models/pool_out/mask.npy = 2.84M DB rows not in db_np (2,296,191), new pipeline cfg pool_strict (no unrestricted passes, no nearest fill), hit_threshold 2.0. Smoke (4 stand-in molecules): 25 guesses each, 0 in pool, 18.9 s/molecule. Ships after 027a-c (build/ship_027d_chain.sh); for 29 Nov with 027c.
- 27 Nov 10:40 CET: 027d swapped into the 28 Nov slots in place of 027b (more informative); ship order now 027a (running) -> 027d -> 027b -> 027c; 28 Nov queue: 026z1, 026z3, 026z2, 027a, 027d.
- 27 Nov 10:45 CET: 027a held back from the auto queue (user): 28 Nov auto slots = 026z1, 026z3, 026z2, 027d; the 5th slot is assigned by hand once the diagnostics come in (027a's kernel stays ready).
- 27 Nov 11:40 CET: Dcut-family ensemble (user: make a good model better). Gate windows (c2, model alone, within-formula, 125 np / 299 nplib): 6-model z-mean np MRR 0.622 / rank-1 0.464 vs Dcut 0.566 / 0.400 (best single 0.592 / 0.440); nplib 0.689 / 0.568 vs 0.663 / 0.538. New cfg model_ensemble (pipeline + evaluate + LearnedRanker.ensemble). Depth-2 members re-enumerated fragments per model (026t: +9 s/molecule on Kaggle): shared mol_tensors LRU keyed by barrier-table content; smoke identical output, 16.3 -> 13.7 s/molecule. 027e shipped after 027d (order 027a, 027d, 027e, 027b, 027c); candidate for the free 28 Nov slot.

### 2026-11-27 evening · 027d/027e failed on Kaggle; 027f added

- 027d and 027e kernels (11:00) died with FileNotFoundError: pool_out/mask.npy and
  peakatom_Dcut_d2att_np8 were staged in build/kaggle_models but the casmi26-models dataset was never
  re-versioned (ship scripts lacked the upload step). 027a/b/c (models already on Kaggle) completed:
  14.3 / 11.6 / 17.9 s per molecule. No slot lost (27 Nov slots used at 00:02 UTC).
- 20:50: build/ship_027_redo.sh uploads the models dataset (606 MB), waits for the stamp, re-pushes
  027d then 027e. 027f (027e + pmid 0.15) pushes after 027e (build/ship_027f_wait.sh).

### 2026-11-28 · Floor-peak filter on the library cosine: no effect

- scripts/floor_filter_eval.py: drop peaks at the spectrum's floor level (within 5 %) when they are
  >= 30 % of its peaks and >= 3 peaks remain; recompute all 157k cached cosines (310 queries).
- Filter fires on 43 of 716 query spectra and 3,770 of 86,976 references. c1 top-1 / MRR / hit-right
  identical in every polarity group; c2 false hits >= 0.7: all positive 0.233 -> 0.228, others equal.
- Reason: after preprocessing (relative floor 0.001, top 150, sqrt, max-norm) floor peaks carry
  little weight in the cosine. Not shipped. Validation negative-mode queries are already easy in c1
  (MRR 0.92-0.94), so this split cannot show the LB's negative-mode gap.

### 2026-11-28 · LB: group diagnostics

| Submission | Molecules kept | LB MRR@25 (higher better) |
|---|---|---|
| 026y | weak (positive-only, library cos < 0.825) | 0.127 (public ref 0.127) |
| 026z1 | any negative-mode spectrum | 0.224 |
| 026z3 | public 0.488 notebook, same molecules as 026z1 | 0.311 |
| 026z2 | positive-only, library cos >= 0.825 | 0.016 (public ref about 0.05, by difference) |
| 027d | 026r stack, only candidates outside our 638k pool | 0.007 |

Gap to the public reference (about 0.13): about 0.09 in negative-mode molecules, about 0.04 in the strong-positive ones,
0 in the weak group. Out-of-pool answers are worth about one public molecule.

### 2026-11-28 · Public-reference reading; entropy similarity; hit threshold 0.9 probes

- Read the public 0.488 reference (ideas only, CC BY-NC-SA, nothing copied): no special negative-mode
  handling; library search = weighted spectral entropy similarity (Li et al. 2021), tolerance
  max(0.01 Da, 20 ppm); per structure max over all pairs plus mean / top-3 / count as features of a
  LightGBM ranker; the list is protected only from library score 0.9 (ours: forced first from 0.7).
- casmi/candidates/library.py: own `entropy_similarity` from the paper's formula; score_structures
  `sim` (cosine | entropy) and `agg` (mean | max); LearnedConfig `lib_sim`, `lib_agg`.
- scripts/entropy_eval.py on the 157k cached pairs (296 queries; shares, higher better except false):

| variant | c1 top-1 | MRR | AUC true vs false hit | true hits at matched false-hit share 0.274 |
|---|---|---|---|---|
| cosine, mean (today) | 0.910 | 0.941 | 0.864 | 0.703 (t 0.70) |
| cosine, max | 0.910 | 0.943 | 0.875 | 0.753 (t 0.79) |
| entropy, mean | 0.922 | 0.950 | 0.873 | 0.733 (t 0.62) |
| entropy, max | 0.922 | 0.952 | 0.895 | 0.767 (t 0.71) |

  Negative-only queries (46): entropy max AUC 0.886 -> 0.919, true hits at matched rate unchanged.
- Kernels for 29 Nov: 028a (hit threshold 0.9), 028b (028a, negative-mode molecules only, vs 026z1
  0.224), 028c (entropy, max; threshold 0.7 keeps today's false-hit share).

### 2026-11-28 · Cross-polarity library matching (negative query vs positive references)

- Our score_structures compares a query spectrum only with same-mode references; 59 % of the 276k
  library structures have positive references only (35 % both, 6 % negative only). The public
  reference searches all polarities (plus a precursor-shifted search).
- scripts/crosspol_eval.py: 107 validation queries with >= 1 negative spectrum; query rows and the
  answer's negative references removed; negative spectra vs positive references in the window
  (max over pairs; shifted = reference m/z + (prec_q - prec_ref)). 83 answers keep positive refs;
  median 9 window structures with positive refs. Shares 0-1:

| variant | top-1 (higher better) | MRR (higher better) | answer >= 0.6 (higher better) | wrong >= 0.6 (lower better) |
|---|---|---|---|---|
| cosine | 0.518 | 0.662 | 0.072 | 0.056 |
| cosine, shifted | 0.554 | 0.698 | 0.229 | 0.206 |
| cosine, max of both | 0.566 | 0.716 | 0.265 | 0.215 |
| entropy, max of both | 0.530 | 0.699 | 0.133 | 0.047 |

  Same-mode c1 reference: top-1 0.91. Raw cross-polarity scores carry ranking signal (about half
  of answers first among ~9 structures) but are low and as high for wrong structures: usable as a
  feature, not as a forced hit. Headroom 0.55 -> 0.91 motivates a learned negative -> positive
  model (user idea, trained on the 96k structures with both modes).
- Distance space (user idea): all pairwise peak differences among the top k peaks (+ precursor,
  so neutral losses count), weight sqrt(it_i it_j), greedy cosine at 0.02 Da. Same 83 queries
  (shares, higher better): diff20 top-1 0.590 / MRR 0.723 (best; cosine max of both 0.566 /
  0.716, +2 queries); diff10 0.494 / 0.660; diff30 0.578 / 0.705; diff20 without precursor
  0.518 / 0.640; max(cosine both, diff20) 0.542 / 0.704. Within noise of shifted cosine; scores
  stay low (answer >= 0.6: 0.05). Rule-based alignments all plateau near 0.55-0.59 top-1.
- Learned matcher: scripts/build_crosspol_pairs.py (pairs from structures with both modes,
  validation excluded), scripts/train_crosspol.py (shared SpectrumEncoder, InfoNCE, 16 window
  hard negatives), pod script build/run_crosspol_v1.sh.
- crosspol_v1 (pod rd7c2zvdc1nsz0, RTX PRO 4500, started 08:37 CET; 372k negative anchors,
  10 epochs). Held-out structures (median 49 window structures; random top-1 0.09): top-1 0.18
  untrained, 0.37 / 0.43 / 0.46 after epochs 1-3. Validation (scripts/crosspol_model_eval.py,
  same 83 queries; shares, higher better): epoch 1 learned 0.458 / 0.575; epoch 2 learned
  0.530 / 0.637, shifted cosine 0.566 / 0.716, learned + shifted cosine 0.627 / 0.761
  (all-negative 18 queries 0.500 vs 0.556). Two towers: library spectra embedded once (or only
  the window rows of negative-mode molecules at inference), matching = dot products.
- scripts/xpol_window_eval.py: cross-polarity bonus inside the 026r window ranking (score = final
  + w std(final) xpol, xpol = best cosine / precursor-shifted cosine of the negative query spectra
  vs the candidate's positive references, 0 without); answer's negative refs removed. Window
  top-1 / MRR (higher better), 117 queries: w 0 0.444 / 0.588, w 1 0.573 / 0.702, **w 2 0.624 /
  0.747**, w 3 0.598 / 0.740; answer with positive refs (83): 0.434 / 0.571 -> 0.687 / 0.801
  (all-negative 18: 0.278 -> 0.667); answer without positive refs (34): unchanged. 20 % of window
  candidates have positive refs. Pending: has-ref indicator control (leak rule).
- User: adducts are known, so the shift follows from them. library.carrier_shifts: fragment
  carrier per adduct (NH4+ -> H+, formate / Cl- -> -H after loss, Na+/K+ kept or H+), shift =
  carrier(query) - carrier(reference); library.multi_shift_cosine (one-to-one over a shift set).
- Bigger validation (crosspol_model_eval.py --big 600: 600 validation structures of all splits,
  up to 3 negative train spectra as query, positive refs as library; top-1 / MRR, higher better),
  crosspol_v1 epoch 2: learned 0.427 / 0.576, shifted cosine 0.373 / 0.515, learned + shifted
  cosine 0.475 / 0.608. Per split (combined vs shifted cosine top-1): np_holdout 0.646 vs 0.532,
  np_tune 0.588 vs 0.435 (learned alone 0.612), nplib 0.514 vs 0.458, e180 0.359 vs 0.247. The
  83-query set was too small (learned looked below the rule there).
- Adduct-derived shifts on the 83 queries: carrier 0.518 / 0.672, carrier + precursor 0.518 /
  0.692 vs best-of-two 0.566 / 0.716 (mostly [M-H]- vs [M+H]+, all rules shift the same there).
- Big set, epoch 6: learned 0.492 / 0.631, shifted cosine 0.373 / 0.515, learned + shifted cosine
  0.500 / 0.629 (top-1 / MRR, 600). Per split learned vs shifted cosine top-1: np_holdout 0.633
  vs 0.532, np_tune 0.553 vs 0.435, nplib 0.542 vs 0.458, e180 0.394 vs 0.247.
- Has-ref control (xpol_window_eval.py, 83 queries with answer refs): indicator alone 0.434 ->
  0.578 top-1 vs cosine w 2 0.663: most of the window gain there was the leak. Leak-free form:
  scripts/xpol_window_eval2.py (score measured against wrong candidates with refs).
- xpol_window_eval2.py (epoch 6; term u = (x - median wrong) / sd wrong over wrong candidates with
  positive refs, 0 without; window top-1 / MRR, higher better, 117 queries): today 0.444 / 0.588;
  **shifted cosine w 1 0.607 / 0.740** (answer with refs 0.434 -> 0.663, without refs 0.471 ->
  0.471); w 0.5 0.598 / 0.724; w 2 0.556 (hurts no-ref answers 0.382); learned w 0.5 0.530 / 0.666
  (no-ref answers 0.382); both w 1 0.573 (no-ref 0.353); has-ref control w 1 0.556 / 0.700. Wrong
  candidates: cosine median 0.076 (sd 0.186), learned 0.597 (sd 0.141). Inside the ranking the
  learned score's false positives hurt; kernel gets shifted cosine w 1 only.
- crosspol_v1 done (09:33 CET, 1 h 56 min, ~$1.40; held-out top-1 0.518 / MRR 0.653 at epoch 10).
  Big set epoch 10: learned 0.490 / 0.640, + shifted cosine 0.488 / 0.624 (= epoch 6; plateau).
- 028d: casmi/candidates/learned.py xpol_rescore (LearnedConfig xpol_weight / xpol_center 0.076 /
  xpol_scale 0.186; pipeline prints "cross-polarity term: ..." counts); build/cfg_028d.json,
  build/ship_028d.sh (kernel casmi26-inference-xpolneg), smoke test on 15 stand-in molecules.
- 10:50 CET: 028d kernel pushed (bindewald/casmi26-inference-xpol v1, full lists, vs 026r 0.368;
  user: no sub-stratum probe needed, only negative-mode molecules can change). Smoke test 15
  stand-in molecules: 12.5 s/molecule, term fired on 6 of 6 negative-mode molecules. User on the
  29 Nov plan: too many small tangential probes; submit 028d, leave slots open for new ideas.
- Cross-polarity analog vote (casmi/candidates/analog.py AnalogConfig.cross_polarity: negative
  query spectra also search positive index rows, fragments shifted by the proton swap, exact
  re-score multi_shift_cosine {proton swap, precursor difference}); scripts/analog_window_vote.py
  --cross --neg-only on the c2 Dcut gate windows, scripts/cross_vote_eval.py (194 queries with a
  negative spectrum, z(sim) + w z(vote), top-1 / MRR higher better): no vote 0.510 / 0.658;
  same-mode w 0.5 0.593 / 0.708; cross-polarity w 0.5 0.593 / 0.706. 99.5 % of queries already
  have a same-mode analog (mean best similarity 0.87): validation has no analog-poor negative
  queries, so it cannot show the effect. Not shipped.
- Is Learned Physics worse on negative spectra? scripts/lp_polarity_eval.py (026r c1 windows, per
  query spectrum, answer's rank among isomers, top-1 / MRR higher better): LP negative 0.306 /
  0.480 (157 spectra, random 0.112) vs positive 0.308 / 0.441 (429, random 0.081); within peak-
  count bins LP is ahead on sparse negative spectra (<= 50 peaks). FW negative 0.214 / 0.394 vs
  positive 0.289 / 0.433. No negative-mode deficit in our fragmentation models: the LP
  negative-mode charge-site idea is dropped. By adduct LP is weak on metal adducts: [M+Na]+ 0.129
  (62), [M+K]+ 0.083 (12), [M+NH4]+ 0.233 (43) vs [M+H]+ 0.365 (285); stand-in test shares Na
  1.8 %, K 0.2 %, NH4 0.3 % of spectra.
- User: "the idea is already dropped?" (the LP negative-mode check only shows no deficit, not
  that a negative-mode model cannot help). Follow-up: the shipped LP (w256) has no adduct input;
  the adduct-aware fragcurvecomb_adduct4 (22 Nov, carrier head) was never ranked. 22 Nov gates by
  adduct (gate_by_adduct.py gate_w256s vs gate_v4s, within-formula MRR curve_ll): np with
  Na/K/Cl 0.624 -> 0.640, np without 0.527 -> 0.549, nplib with 0.544 -> 0.590, nplib without
  0.721 -> 0.682. enveda-np-examples adducts: NH4+ 8.3 %, Na+ 6.8 %, K+ 1.4 %.
  casmi/learned_physics.py wants_adducts + learned.py physics_rescore pass the adducts; toy check
  caffeine [M+Na]+ spectrum: w256 -6.235 either way, adduct4 -6.001 as [M+H]+ / -4.555 as
  [M+Na]+. 028e = 026r with adduct4 (build/ship_028e.sh: models dataset re-versioned, kernel
  casmi26-inference-lpadduct). Smoke 15 molecules 16.3 s/molecule.
- 028f = 028d + 028e (user: combine them), build/ship_028f.sh waits for 028e's push (shared staging folders), kernel casmi26-inference-lpxpol.
- adduct4's carrier head overfit (held-out BCE 0.525 at epoch 3 -> 0.587 at 15; constant 0.658;
  carrier targets on 0.18 % of rows). scripts/train_fragcurve.py --carrier-only (everything but
  the carrier head frozen; only molecules with carrier targets; early stop on carrier BCE) on the
  Na/K/Cl event parts (artifacts/fragevents_cat2, hard links, 1.1 GB; local CPU ~8 min/epoch).
  Try 1 (from the overfit head, lr 1e-3): 0.589, 0.611 -> stopped. Try 2 (fresh head, lr 3e-4,
  wd 0.05; held-out n 8,094, constant 0.669): 0.577, 0.570, 0.557, **0.545**, 0.567, 0.564,
  0.548 -> early stop, best epoch 4 -> artifacts/models/fragcurvecomb_adduct4c/model.pt (only the
  4 carrier tensors differ from adduct4). 028f now uses adduct4c (+ cross-polarity term);
  build/ship_028f.sh uploads the models dataset with adduct4c, kernel casmi26-inference-lpxpol.
- adduct4c gate (curve_gate, 75 of 398 queries before stopped): ranks like adduct4 (Na/K/Cl
  queries within 0.003): the better carrier head barely moves isomer ranks.
- User: adduct4 helps np, not nplib? By group (22 Nov gates, within-formula MRR curve_ll): adduct4
  helps Na/K/Cl queries on both splits (np +0.016, nplib +0.046) but loses on nplib queries
  without them (0.721 -> 0.682). Hybrid (adduct-aware net only for [M+Na]+/[M+K]+/[M+Cl]-
  spectra, w256 for the rest; per-spectrum likelihoods of gate_w256s / gate_v4s ->
  build/gate_hybrid_w256_v4.parquet): np with 0.678, without 0.527; nplib with 0.634, without
  0.721; overall np 0.554 -> 0.570, nplib 0.675 -> 0.699 vs w256 (adduct4 alone: 0.575 /
  0.658). casmi/learned_physics.py adduct_model + ION_KEEPING_ADDUCTS, cfg
  learned_physics_adduct. 028g = 026r + hybrid (adduct4c), 028h = 028g + cross-polarity term;
  build/ship_028g.sh / ship_028h.sh (no upload), kernels casmi26-inference-lphybrid /
  lphybxpol. Smoke 15 molecules 6.8 s/molecule.
- 027e LB **0.372** (026r 0.368, +0.004 = noise; ties 026o). The 6-model Dcut ensemble's
  validation gain (within-formula np 0.566 -> 0.622) did not reach the LB; 48 s/molecule vs 27 s.
  026r stays the base; 027f (ensemble + pmid prior) dropped.
- FW weight for negative spectra (scripts/fw_neg_weight_eval.py: 026r window score rebuilt from
  the cache, exact for 99.7 % of queries; FW = weighted mean over spectra, w_neg for negative
  ones; window top-1 / MRR higher better): all-negative queries (50) FW off 0.400 / 0.566 ->
  0.440 / 0.620 (+2 queries); mixed (67) w_neg 0.25 0.478 / 0.605 -> 0.493 / 0.613; all positive
  unchanged. By split w_neg 0: np MRR -0.002, nplib +0.017. Noise-level; not a slot on its own
  (could ride along in a final: FW off for all-negative molecules).
- crosspol_v2 (user OK): casmi/models/encoders.py EncoderConfig.piece_input: per peak also the
  neutral piece m/z - carrier for both fragment carriers of the spectrum's adduct
  (library.FRAGMENT_CARRIERS; others +-H by polarity), so a fragment has the same input in both
  polarities; scripts/train_crosspol.py --piece, crosspol_model_eval.Embedder handles it.
  build/run_crosspol_v2.sh (RunPod, 8 epochs, same data as v1). Judge inside the window ranking
  (xpol_window_eval2.py), where v1 hurt, and on the 600-structure set.
- crosspol_v2 held-out (top-1 / MRR): epochs 1-5 0.398/0.540, 0.464/0.601, 0.489/0.626,
  0.509/0.644, 0.519/0.653 (= v1's final at epoch 10; v1 epoch 1 0.366/0.507): the neutral-piece
  input learns faster and better.
- Window evaluation v2 epoch 5 (xpol_window_eval2.py, 117 queries, window top-1 / MRR): learned
  w 0.5 0.564 / 0.692 (v1 0.530 / 0.666); shifted cosine w 1 0.607 / 0.740; both w 1 0.598 / 0.736
  (answer with refs 0.699 vs cos 0.663; without refs 0.353 vs 0.471, like the has-ref control
  0.382: wrong candidates' learned scores are dense, median 0.601 sd 0.149). Learned counted only
  above the 90th percentile of wrong scores on top of cosine: 0.624 / 0.750 (+2 queries; no-ref
  0.471 unchanged; threshold chosen on these queries). Not shipped: shifted cosine stays.
- Kernels done 28 Nov, all guards passed, none submitted: 028d (12:35, 15.3 s/mol; xpol fired on
  155 of 158 negative molecules), 028e (13:08, 16.5 s), 028f (14:00, 15.6 s), 028g (14:07, 14.8 s;
  hybrid LP), 028h (14:09; hybrid LP + xpol). Proposed 29 Nov slots: 028d, 028g, 028h (user to
  decide); 028e / 028f superseded by the hybrid.
- crosspol_v2 done 14:26 CET (1 h 38 min, ~$1.20); epoch 6-8 held-out top-1 ~0.53 / MRR 0.66; kept in reserve (not shipped).
- 028d / 028g / 028h lists vs 026r on the stand-in test (share of molecules whose list changed):
  028d negative molecules (124) 98 % any / 58 % top 5, Na/K/Cl (18) 17 %, others (261) 0 %; 028g
  Na/K/Cl 100 % / 67 %, negative 2 %, others 0 %; 028h negative 98 % / 59 %, Na/K/Cl 100 % / 72 %.
  Rank 1 unchanged everywhere (stand-in molecules all have exact library hits). The kernel's
  "158 molecules" counts ranker calls (re-ranks from a wider window), not molecules: label fixed.
- 29 Nov queue (user OK): build/submit_queue_29nov.sh submits 028d, 028g, 028h after 00:00 UTC (kernel v1 each); two slots open.
- User: the cross-polarity term may be foundational (usable library for negative spectra 41 % ->
  100 % of structures), so earlier refinements may matter more on top of it. Retests (117
  queries, window top-1 / MRR): shifted entropy instead of cosine w 0.5 0.615 / 0.724, w 1 0.598
  / 0.726 vs cosine w 1 0.607 / 0.740 (no gain). FW off for negative spectra on top of the term:
  all 0.607 / 0.740 -> 0.632 / 0.762; all-negative (50) 0.540 / 0.680 -> 0.600 / 0.738 (+3,
  without the term +2); mixed unchanged. v2 thresholded on top: +2 (above). Candidate 028i =
  028h + FW off for negative spectra (+ v2 thresholded), after 028d's LB score.

**Unified library term (28 Nov evening, scripts/unified_lib_eval.py).** Library score L (mean over
query spectra of the best same-mode cosine) below the 0.7 hit threshold as a window term, leak-free
form u = (L - 0.090) / 0.161 (median / sd of wrong window candidates with refs), score = final +
w x std(final) x u; final list rebuilt from the c1 026r caches (hits >= 0.7 first, reproduces
today's rank for 95.7 % of 304 queries). c2-sim = answer's library scores removed (no public
spectra). Answer's final rank, MRR@25 (higher better):

| variant | c1 np | c1 nplib | c2-sim np | c2-sim nplib |
|---|---|---|---|---|
| today (026r) | 0.797 | 0.841 | 0.519 | 0.543 |
| xpol (028d) | 0.825 | 0.839 | 0.478 | 0.527 |
| lib w 0.5 | 0.881 | 0.852 | 0.449 | 0.489 |
| lib w 1 | 0.892 | 0.849 | 0.398 | 0.460 |
| lib floor 0.5, w 1 (u = max(L - 0.5, 0) / 0.161) | 0.852 | 0.850 | 0.491 | 0.521 |
| lib floor 0.6, w 2 | 0.829 | 0.852 | 0.507 | 0.535 |
| has-ref control w 0.5 | 0.846 | 0.839 | 0.468 | 0.498 |

- c1 queries whose best match is below 0.7 (73): top-1 0.329 -> 0.548 (lib w 1), control 0.411:
  a real near-miss signal beyond the leak.
- But when the answer has no spectra, wrong neighbours with moderate L (best wrong L median 0.39,
  p75 0.57) get pulled ahead: every variant costs on c2-sim, and the cost scales with the gain.
  Break-even class-1 share ~45 % (floor 0.5) to ~60 % (no floor); the LB has ~10-15 % molecules
  with a library hit (probe A, 16 Nov). Not shipped; no 028i from it.
- Same reading applies to the cross-polarity term: c2-sim -0.041 np / -0.016 nplib, c1 +0.028 /
  -0.002, break-even ~70 % class 1. The earlier "answer without refs unchanged" (34 negative
  queries) did not cover answers whose window neighbours are well documented. 028d's LB score
  (29 Nov) is the direct test; c2-sim may be pessimistic (validation answers are library compounds,
  so their analog series are more often in the library than the hidden test's).

**Calibrated library likelihood ratio (28 Nov, user principle "spectra or no spectra should not
change ranking; spectra only narrow the distribution"; scripts/lib_lr_eval.py).** Library score as
log LR = log p(s | answer) / p(s | wrong candidate), binned densities cross-fitted between np and
nplib, 0 without references (a poor match now counts against). Mix weight from the principle: the
answer has references as often as a window candidate (29 %). MRR@25 (higher better):

| variant | c1 np | c1 nplib | c2-sim np | c2-sim nplib | mix 0.29 np | mix 0.29 nplib |
|---|---|---|---|---|---|---|
| today | 0.797 | 0.841 | 0.519 | 0.543 | 0.599 | 0.630 |
| LR lib w 0.25 | 0.827 | 0.855 | 0.515 | 0.542 | 0.605 | 0.633 |
| LR xpol w 0.25 | 0.817 | 0.841 | 0.506 | 0.542 | 0.596 | 0.628 |
| LR lib + xpol w 0.1 | 0.815 | 0.852 | 0.512 | 0.548 | 0.600 | 0.636 |

Calibration removes the c2-sim cost of the library term (-0.004 / -0.001 vs -0.07 / -0.05 for
the linear term) but leaves only +0.03 / +0.014 on c1: net +0.003-0.006 at the 29 % mix. The
cross-polarity term stays slightly negative on np c2-sim even calibrated. Next: the full form,
reference spectra blended into Learned Physics' predicted spectrum (scripts/lp_refmix_eval.py).

**Interleaving library and model lists (28 Nov, user idea; scripts/interleave_eval.py,
scripts/hit_hedge_eval.py).** MRR@25 (higher better), mix = p x c1 + (1 - p) x c2-sim.
- Sub-threshold library list (B, by L < 0.7) interleaved into the model list (A): every layout
  loses on the mixes (best "B1 at slot 2, never #1": mix 0.29 np 0.599 -> 0.595, nplib 0.619 ->
  0.603). B's top pick below 0.7 is rarely the answer unless the answer is in the library, and
  every inserted wrong pick pushes the model's rank-2+ answers down.
- Reverse direction, hits >= 0.7 interleaved with the window (hit1, A1, hit2, A2, ...): c1 np
  0.797 -> 0.790, nplib 0.835 unchanged; c2-sim np 0.519 -> 0.528, nplib 0.531 -> 0.544; mix 0.15
  np 0.560 -> 0.568, nplib 0.577 -> 0.588. Today a wrong hit's relatives (further hits) take #2,
  #3 ... ahead of the model's pick in 27 % of c2-sim queries. Small (+0.01, below LB noise) but
  costless on c1. "Window #1 when the top hit < 0.9" gains on nplib (+0.03) but np c1 0.797 ->
  0.575 (np class 1 lives on 0.7-0.9 hits): rejected.

**Reference-sharpened Learned Physics (28 Nov, scripts/lp_refmix_eval.py; 270 queries, 4,542
rescored candidates with references).** Predicted spectrum = (1 - lam) x LP synthetic + lam x mean
of up to 8 same-mode references (same adduct, closest CE); lam 0 without references; LP z-term
recomputed, ranking rebuilt (lam 0 reproduces cached LP for 100 % of candidates). MRR@25 (higher
better):

| lam | c1 np | c1 nplib | c2-sim np | c2-sim nplib | mix 0.29 np / nplib | mix 0.15 np / nplib |
|---|---|---|---|---|---|---|
| 0 (today) | 0.808 | 0.877 | 0.515 | 0.546 | 0.600 / 0.642 | 0.559 / 0.595 |
| 0.25 | 0.843 | 0.887 | 0.499 | 0.512 | 0.599 / 0.621 | 0.550 / 0.568 |
| 0.5 | 0.840 | 0.890 | 0.496 | 0.507 | 0.596 / 0.618 | 0.548 / 0.564 |
| 0.9 | 0.835 | 0.886 | 0.498 | 0.501 | 0.596 / 0.613 | 0.549 / 0.559 |

Same pattern as the linear term, smaller: a related structure's measured spectrum explains the
query better than LP's synthetic spectrum of the true structure, so in common units relatives with
references still overtake the answer when it has none. Not shipped. Running: the user's
equal-average rule (synthetic = 1 of n + 1 members, lam = n / (n + 1)), --avg.
- Equal average (user rule: synthetic spectrum = 1 of n + 1 members, lam = n / (n + 1); --avg,
  270 queries), MRR@25: c1 np 0.808 -> 0.835, nplib 0.877 -> 0.887; c2-sim np 0.515 -> 0.498,
  nplib 0.546 -> 0.502; mix 0.15 np 0.559 -> 0.548, nplib 0.595 -> 0.560. Like lam 0.9.
- Why (lp_refmix cache): blending references changes wrong candidates' log-likelihood by 0.00 on
  average (sd 0.47) and the answer's by +1.55 (the principle holds in the mean). The spread still
  costs a well-ranked answer without references (more wrong candidates below it than above, so
  zero-mean noise moves more of them past it). Down-weighting the reference gain (tau 0.1-0.5,
  scripts/refmix_tau_eval.py) stays neutral to negative on the LB mixes. Conclusion: sub-threshold
  library evidence tops out near zero at the LB's 10-15 % class-1 share; line closed except the
  hit / window alternation (+0.01). Reference choice (currently same adduct, closest CE, first 8;
  no instrument or resolution preference) noted as a refinement, not run.

## 2026-11-28 — np-h: an evaluation set calibrated to the hidden test (user: "h for hidden")

Decision in meta/decisions.md. `scripts/build_np_h.py` -> artifacts/np_h: the parity queries
(np_holdout 125 + nplib_holdout 300) in test.parquet format, spectra per molecule subsampled to a
test-like count (958 spectra, 2.3 per molecule; the test has ~3, nplib structures often have only
1-2). Conditions as pipeline cfg keys:
- c1: `holdout_rows` (new pipeline option) = the query spectra **and every library copy of them**
  (rows of the answer structure with cosine >= 0.99 to a query spectrum: 988 rows).
- c2: `holdout_ik14` = all 2,250 validation structures (= parity).
- c2-far: c2 + 9,384 library relatives (Morgan-2 Tanimoto >= 0.7 to an answer); relatives stay
  candidates, they only lose their spectra.

**Leak found in our c1:** 89 % of nplib c1 queries have a near-exact copy (cosine >= 0.99) of
their own spectrum in the external libraries, 20 % in train under another library (np: 0 %; its
timsTOF spectra are not public). The c1 caches used today (c1_026r_lib / windows, answer median
library score 0.914, nplib hits at 1.000) and every earlier nplib c1 number are inflated; the
hidden test's class 1 looks like np c1 (other instruments' spectra of the compound). The pipeline
also now masks the learned ranker's analog index under holdout (026w-style vote was unmasked in
parity runs).

Runs: `scripts/np_h_kernels.py` builds one private Kaggle CPU kernel per version (template
028h's notebook and datasets + bindewald/casmi26-np-h, no competition data), each running c2-far,
c2, c1. Versions (LB): 022 0.256, 026b 0.280, 023 0.315, 026a 0.328, 025 0.330, 026p 0.346,
026c 0.351, 026w 0.360, 026k 0.361, 026r 0.368. Then: fit condition / split weights to the LB,
leave-one-version-out check. `build/nph_launch.sh` (28 Nov ~21:40 CET).

**Greedy LB subset from local 026r results (28 Nov, user idea; scripts/greedy_lb_subset.py).**
Cells = cached 026r validation queries as c1 and c2-sim (608); equations = 026r's probe split of
its LB 0.368: any negative spectrum 0.224 (026z1), positive with best library cosine < 0.825 0.127
(026y), positive with cosine >= 0.825 0.016 (026z2). Removing the most error-reducing cell each
step: error (sum of squared z, sigma 0.035) 35.4 -> 3.0 after 238 of 608 cells; c1 share 0.50 ->
0.38; strong-hit share 0.22 -> 0.08 (103 removed cells are c1 strong hits). Robust: 026z2 = 0.016
caps positive strong-hit molecules at ~2 % of the hidden test (validation 22 %, MRR 0.94-0.99:
worth ~0.2 of validation optimism; nplib's are mostly copies of the query spectrum, see the np-h
leak). Undetermined with 3 equations: negative vs weak-positive shares and their c1 / c2 mix. The
stand-in test has 31 % molecules with a negative spectrum, but then the public notebook's
negative-only probe (0.311) would need MRR 1.0: the hidden test's negative share is likely ~0.5+.
The np-h kernel runs (18 versions) supply the missing equations.

**np-h proxy table (28 Nov late; scripts/np_h_proxy_table.py).** Today's approaches on the 370
cells greedy_lb_subset.py kept (fitted to 026r's probes only; still ~0.10 above the LB, c1 share
0.38, no c2-far). MRR@25, higher better (all cells / c1 / c2-sim / proxy / proxy vs today):
today 0.678 / 0.823 / 0.533 / 0.471 / 0; xpol (028d) 0.670 / 0.833 / 0.507 / 0.465 / -0.006;
linear library term w 0.5 0.668 / 0.864 / 0.473 / 0.481 / +0.009; floor 0.5 0.679 / 0.851 / 0.508 /
0.485 / +0.014; calibrated ratio w 0.25 0.687 / 0.844 / 0.531 / 0.494 / +0.022; calibrated lib +
xpol w 0.1 0.685 / 0.837 / 0.533 / 0.489 / +0.018; LP blend lam 0.25 0.676 / 0.841 / 0.510 / 0.481
/ +0.010; equal average 0.671 / 0.838 / 0.505 / 0.482 / +0.011; hit / window alternation 0.682 /
0.821 / 0.543 / 0.477 / +0.006. All within +-0.02 (below LB resolution); the proxy's c1 share
flatters library terms. Consistent across scorings: calibrated ratio best of the library ideas,
alternation small and safe, xpol slightly negative outside c1.

**Stored per-query results re-weighted to np-h (28 Nov late; scripts/np_h_model_table.py).**
c2 window rank by the model score alone (artifacts/cmp, 424 np-h queries) and within-formula rank
(gate files, 355 queries); np-h weighting = negative / positive-only x np / nplib equal (by query
features, not outcomes). MRR@25, higher better, np-h weighted: Dcut 0.598, Dcut-d2_np8 0.596,
Dcut_np8 0.595, Dcut-d2att_np8 0.594, Dcut-d2 0.594, Dcut-d2att 0.590, E 0.574, D 0.574, Dphys
0.567, v2 0.555, C 0.539, gpu3 0.498, merged/fusion 0.40-0.44, DreaMS 0.38. Within formula: LP
hybrid 0.552, v4s 0.538, w256 0.532, other LP 0.49-0.52, FW v1 0.484 (negative 0.447), FW v2
0.41-0.48. Models submitted alone order like the LB (gpu3 0.247 < C 0.283 ~ v2 0.282 < D 0.288 ~
E 0.290): LB ~ 0.57 x np-h model MRR - 0.04. Every model scores higher on negative than on
positive-only c2 queries: the LB's negative-mode gap is not model quality (library coverage /
class mix). Leads: FW weakest on negative spectra; LP v4s second to the hybrid.

**LB-fitted query weights (28 Nov late, user: "change the weights to resemble the LB";
scripts/lb_query_weights.py, scripts/lb_weighted_models.py).** 5 models submitted alone (gpu3
0.247, C 0.283, v2 0.282, D 0.288, E 0.290) x 424 np-h queries (c2 window rr); max-entropy
weights (KL to uniform, sigma 0.035): fitted within 0.003 of all five, 266 effective queries;
leave-one-method-out C 0.272 / v2 0.292 / D 0.299 / E 0.295 (|err| ~0.01), gpu3 0.311 (+0.06,
the outlier). A zero-score "unfindable" cell gets ~0 weight: the level is explained by hard
queries (weighted window 90 vs 71 candidates, isomers 84 vs 56, mass 456 vs 488, negative share
0.34 vs 0.39). LB-weighted MRR@25 (higher better): Dcut-d2_np8 0.341, Dcut-d2 0.334, Dcut-d2att_np8
0.331, Dcut-d2att 0.329, Dcut_np8 0.328, Dcut 0.324 (026r stack LB 0.368), Dphys 0.296, merged
0.22, DreaMS 0.20; within formula LP hybrid 0.425, v4s 0.406, w256 0.398, FW v1 0.324, FW v2
0.27-0.32. Leads: Dcut-d2_np8 (+0.017 vs Dcut, never submitted), hybrid LP (+0.027, 028g tonight).

**Library similarity measures, LB-weighted (28 Nov late; scripts/lb_weighted_similarity.py
--no-learned).** Cached c1 pairs, copies of the query spectra dropped (374 pairs); answer's rank
among library structures, 225 queries; MRR@25 / top-1, higher better, LB-weighted (query weights
from lb_query_weights.py): entropy max 0.872 / 0.801, entropy mean 0.867 / 0.795, cosine max 0.864 /
0.791, cosine mean (today) 0.857 / 0.782 (uniform: 0.885 / 0.889 / 0.867 / 0.873). Entropy + max =
held 028c; ~+0.015 on c1 matching, diluted to ~+0.002-0.005 on the LB (10-15 % library molecules):
bundle, no own slot. Learned matchers (crosspol v1/v2 on same-mode pairs) not run: the embedding
step OOMs with ~5.4 GB free (twice killed).
- 29 Nov 00:50 CET: LP top3att gate (build/gate_top3att.parquet): within-formula MRR uniform 0.510, LB-weighted 0.364 (w256 0.398, top3 ep3 0.361, hybrid 0.425): the top-peak term + attention does not help ranking; not a candidate.
- 29 Nov 01:02 CET: 028d (ref 59074993), 028g (59074999), 028h (59075003) submitted by build/submit_queue_29nov.sh; two slots left today.
- 29 Nov 01:30 CET: LP adduct4c gate on all spectra: within-formula uniform 0.533, LB-weighted 0.407 (adduct4 0.406, w256 0.398, hybrid w256 + adduct4 0.425): retrained carrier head = adduct4 in ranking; the hybrid stays best.
- 29 Nov 01:43 CET: Dcut-d2att_np8b gate died again right after loading (no traceback: OOM with ~5 GB free; second time). Deferred to a pod or a quieter moment.
- 29 Nov 02:40 CET: first np-h kernel done, 023 (LB 0.315), MRR@25 np / nplib: c1 0.877 / 0.599
  (copies removed; earlier nplib c1 ~0.85-0.99), c2 0.662 / 0.494, c2-far 0.695 / 0.514. c2-far
  > c2: relatives with spectra in the library produce false hits >= 0.7 that take the top slots;
  without them (hidden-test-like) the answer ranks higher. Masking counts as planned (c2-far
  11,426 structures, c2 2,250, c1 1,854 spectra). ~80-90 min per condition on Kaggle CPU.

**29 Nov LB scores (public; higher better), vs 026r 0.368:** 028g hybrid LP **0.372** (+0.004,
noise; ties best), 028d cross-polarity term **0.334** (-0.034; negative-mode stratum 0.224 ->
~0.190), 028h both **0.344** (-0.024; ~additive). Cross-polarity term dropped. Lesson: the
28 Nov window evaluation (+0.16 top-1) only scored queries whose answer had references; the
no-spectra (c2-sim) check of 28 Nov evening predicted the loss. Validation that ignores the
hidden test's class mix is not a valid judge for library-side terms.
- 29 Nov 04:45 CET: np-h 026k (LB 0.361) vs 023 (LB 0.315), MRR@25 np / nplib: c1 0.816 / 0.597
  vs 0.877 / 0.599; c2 0.513 / 0.482 vs 0.662 / 0.494; c2-far 0.520 / 0.503 vs 0.695 / 0.514.
  **Order inverted vs the LB.** Prime suspect: the documentation prior (023 prior 0.1, 026k 0):
  validation answers are well-documented library compounds, np-h masks depositor flags but not
  literature counts, and on the LB the prior was neutral (026a 0.328 vs 025 0.330). A per-version
  bias query weights cannot absorb. Plan: fit on prior-off versions only (026a onward); 025 vs
  026a (prior only) and 026c vs 026k (pool only) will size the two candidate causes.
- 029a (028g + Dcut-d2_np8) kernel pushed 04:40 CET (np-h queues paused for the slot; queue3
  resumes the remaining 12 np-h versions).
- 29 Nov ~05:30 CET: first np-h LB fit (scripts/np_h_lb_fit.py; 4 versions 023 / 025 / 026c / 026k
  x 1,275 cells): weights reproduce all four LB scores (even the inverted order; 714 effective
  cells), but leave-one-version-out errors +0.035 / +0.067 / +0.017 / -0.035 (mean |err| 0.04 =
  the LB range): no predictive power yet. Two of four versions carry the prior bias. Refit as the
  prior-off versions land; trust only with LOO error clearly below 0.035. Until then the
  model-alone fit (LOO ~0.01) ranks models; it does not cover pipeline settings.

**LB predictor refit with the 29 Nov scores (scripts/lb_stack_fit.py).** 608 cells (026r cached
queries as c1 / c2-sim) x 7 LB equations: 026r 0.368, 028g 0.372, 028d 0.334, 028h 0.344 (all
rebuilt per cell from caches: hybrid LP via gate curve_ll deltas, xpol via x_cos) and 026r's three
probes. Max-entropy weights, 331 effective cells; leave-one-out errors 026r -0.003, 028g +0.005,
028d +0.008 (predicts the drop: 0.342 vs 0.334; uniform validation said ~even), 028h -0.004,
probes |err| <= 0.003. Mean |LOO error| on the submissions 0.005. Implied mix: c1 cells 31 %,
negative 48 %, weak positive 48 %, strong positive 3 %.
Predicted LB (scripts/np_h_proxy_table.py, scripts/lb_stack_combos.py): on 026r alternation
+0.009, calibrated library ratio w 0.25 +0.009, floor 0.5 +0.003, LP blends -0.003, linear term
-0.004, xpol -0.030; on 028g (0.374 predicted): + alternation 0.384, + calibrated ratio 0.385,
+ both **0.394** (+0.021). Candidate 029b = 028g + both (needs pipeline code).

**Public 0.488 engine vs ours, library side (29 Nov; ideas only; data/external/v4b_code engine.py /
library.py / ranker.py).** Strata (public LB contributions): weak positive public 0.127 = ours
0.127; negative-mode 0.311 vs 0.224; strong positive ~0.062 vs 0.016: the whole gap is in molecules
with library evidence. Differences: (1) library scores are features (lib_max / mean / top3 / cos /
gap / rank / same-adduct) of a LightGBM lambdarank reranker trained over simulated class 1/2/3
regimes, not a hard >= 0.7 slot rule; (2) entropy-weighted similarity on 256 peaks (floor 0.002) vs
our cosine on 64 sqrt peaks; (3) analog propagation: mass-shifted search of representative spectra
+-200 Da, candidate feature = Tanimoto to top-100 analogs x sim^4 (NP libraries separate), for every
candidate; (4) per-molecule context features (n_pos / n_neg / n_cand / gaps) let the ranker learn
polarity-dependent trust; (5) library window by the reference structure's neutral mass. Proposal to
the user: a learned library-trust ranker on our features, regimes weighted by the LB-fitted cells
(conflicts with the 23 Nov "model over ranker" decision: asked).

**Learned library-trust ranker, prototype (29 Nov; scripts/ranker_proto.py; diagnostic).**
LightGBM lambdarank on cached per-candidate features of the 026r c1 windows (319 holdout queries x
c1 / c2-sim cells; model scores raw / z / rank, LP w256 + hybrid delta, FW, library cosine and
entropy aggregates, cross-polarity match, context; no prior), 5 folds grouped by query. MRR@25
(higher better), predicted LB with the lb_stack_fit weights: 026r rebuilt 0.361 (c1 0.751, c2-sim
0.533); ranker 0.457 (+0.097; c1 0.741, c2-sim 0.618); without ref-count / has-ref 0.451 (+0.090);
without any library feature 0.397 (+0.036, better fusion of the model scores alone); hits >= 0.7
first + ranker 0.416 (+0.055); LB-weighted training ~same. Top features: 026r rank, combined model
z, max entropy similarity, hybrid LP z. Caveat: predictor validated on library-term variants, not on
a learned ranker. Shipping needs a training set: asked the user (np_tune only vs holdouts + np_tune).

**Trust ranker v1 trained (29 Nov; scripts/train_trust_ranker.py -> artifacts/models/trust_v1).**
Features from build/run_rk_eval.sh (026r stack, NP pool, top 64; np_tune + np_holdout +
nplib_holdout, 509 queries with the answer in the window; c1 + c2-sim cells; copies of the query
spectra dropped). 5-fold CV by query, MRR@25 (higher better), 026r (hits first) -> trust ranker:
np c1 0.801 -> 0.762, np c2 0.529 -> 0.544; tune c1 0.833 -> 0.839, c2 0.559 -> 0.570; nplib c1
0.701 -> 0.719, c2 0.564 -> 0.634. Hits first + trust: c1 0.812 / 0.882 / 0.722, c2 0.514 / 0.532
/ 0.599. Predicted LB: 026r 0.362, window only (no hit rule) 0.383, trust 0.428, hits first + trust
0.389. Caveat: "window only" +0.02 conflicts with 026p (threshold 0.85, LB -0.015): the
predictor's c1 weight may be low. Pipeline smoke test (6 np-h c2 molecules) passed, 14 s/molecule.
029b kernel building (np-h queue paused for the slot; queue4 resumes 7 versions).
- 29 Nov ~10:30 CET: np-h 026p (= 026k with hit threshold 0.85; LB 0.346 vs 0.361), MRR@25 np / nplib:
  c1 0.675 / 0.575 (026k 0.816 / 0.597), c2 0.553 / 0.509 (0.513 / 0.482), c2-far 0.561 / 0.517
  (0.520 / 0.503). The LB loss (-0.015) implies a class-1 share of ~40 % (c1 delta ~-0.08, c2 ~+0.03),
  vs 31 % in the lb_stack_fit weights: the predictor overrates giving up library slots. Rough
  re-estimate for 029b (trust ranker) at 40 % c1: +0.02 to +0.04 vs 026r (was +0.066).
- 29 Nov ~11:00 CET: np-h 026a (= 025 with prior 0; LB 0.328 vs 0.330), MRR@25 np / nplib: c2 0.520 /
  0.548 (025 0.648 / 0.545), c2-far 0.524 / 0.578 (0.679 / 0.574). The prior is worth +0.13 on np c2
  and 0 on nplib, 0 on the LB: np_holdout answers are well documented (bias confirmed, np only).
  026a -> 026c (+ formula-word; LB +0.023): np c2 +0.002, nplib c2 -0.031, c2-far -0.006 / -0.036:
  np-h, like the old gate, under-rates formula-word. Fit on prior-off versions; treat FW-related
  np-h differences with caution.

**029b scored LB 0.349 (29 Nov ~15:00 CET): -0.019 vs 026r, -0.023 vs 028g.** Trust ranker v1 fails
on the LB despite CV gains in 5 of 6 cells and a predicted 0.428 (shrunk 0.39-0.40). Likely causes:
(1) the one CV loss is np_holdout c1 (-0.04), the cell most like the hidden test's class 1 (timsTOF
spectra, references from other instruments); at the ~40 % class-1 share implied by 026p that alone
is ~-0.016; (2) the c2-sim cells (answer never has references, wrong candidates with references are
demoted) teach a rule whose payoff depends on validation-specific neighbourhoods; (3) validation
under-rates formula-word (np-h: FW -0.03, LB +0.023), so a ranker trained on validation down-weights
our best LB-proven term. The LB-fitted predictor (LOO 0.005 on 7 equations) failed out of sample on
this new kind of change: trusted for model-score changes only. 029c prep stopped.
- 29 Nov ~17:10 CET: np-h 026w / 026d / 026m scored. 026w (analog vote; LB 0.360 vs 026r 0.368):
  c1 +0.036 / +0.039, c2 +0.048 / +0.035, c2-far +0.016 / -0.007 (np / nplib): only c2-far matches
  the LB's direction (relatives removed, the vote's validation gain disappears). Correlation with the
  LB over 10 prior-off versions: c2 np Pearson 0.88 / Spearman 0.39, c2-far np 0.89 / 0.38, c1 np
  0.16 / 0.77, nplib 0.61-0.73 / 0.15-0.30: np-h separates gross differences (022 / 026b vs the
  rest) but cannot order the 0.33-0.37 cluster, whose LB differences are inside the LB noise.

**Public-stack diagnostic on np-h c1 (29 Nov, user: "the only one that interests me").** 012 (the
unchanged public 0.488 notebook) run on np-h c1 as a diagnostic, never a final. Kernel A
casmi26-nph-train (CPU) writes train.parquet without np-h's c1 rows (query spectra + library
copies), np-h test.parquet and sample_submission.csv as its output; kernel B casmi26-ref488-nph
(GPU T4) attaches it. Only the outer cells that locate data are patched (cell 2 COMP via a marker
file + CASMI_TEST_PATH; cells 20 / 21 test path); the hash-pinned base notebook finds the
shortest test.parquet path under /kaggle/input (= A's output) and its engines rebuild their
library from A's train.parquet, so all channels see the same mask. The np-h test signature differs
from the stand-in's, so it runs in full. Caveat: its pretrained models were trained on all of
train (including our holdout structures), so only library-driven differences are interpretable.
build/ref_nph_chain.sh chains A -> B -> output.
- 29 Nov ~18:20 CET: user frustrated by the full queue; np-h kernels 026t and 026x2 deleted (rebuildable from build/kaggle_nph_*) to free slots for the public-stack diagnostic.
- 29 Nov 18:16 CET: B v1 ERROR after 2 min: the base notebook's E004 preflight (cell 28, hash-pinned) asserts COMP is the competition path. Fix in the outer notebook's runner.py (its MODULE_SHA256 entry updated; the base stays byte-identical): COMP = competition path only while the guard cell runs, then back to np-h, and E004_PREFLIGHT input_ids / runtime_input_path set to np-h's 425 molecules for the postflight audits (cells 50, 54). B v2 pushed ~18:25 CET.

### 2026-11-29 — Public stack (012) vs ours (026r) on np-h c1 (diagnostic)
Kernel bindewald/casmi26-ref488-nph v2 (012 patched to np-h; train without the query spectra and copies).
Ran ~3.1 h on GPU and ended in ERROR at pipeline cell 48 ("Engine 2 did not cover all active molecules"),
after ICEBERG. submission.csv = baseline_submission.csv (pre-final-pass list, all 425 molecules), so the
comparison is the public stack without its final pass. `scripts/ref_vs_ours.py` -> build/ref_vs_ours_np_h_c1.csv.
MRR@25 (higher better): all public 0.732 / ours 0.669; negative (164) 0.805 / 0.722; strong positive
(84, best lib cos >= 0.825) 0.822 / 0.813; weak positive (177) 0.622 / 0.553. np_holdout gaps larger
(negative +0.120, weak +0.207; leakage suspect: public models trained on all train) than nplib (+0.061, +0.041).
Public #1 & ours not: 58 (43 with our answer at rank 2-6, 13 at 7-25, 2 outside). Ours #1 & public not: 35.
Upper bound: taking #1 on those 43 -> 0.735 (level with public). The gap is top-of-list ordering, not recall.
Follow-up (same day): per-term view of the 32 of those 43 cases that the 026r diagnostic cache reproduces
(`scripts/top6_terms.py` -> build/top6_terms.csv). 27/32: our #1 is an isomer of the answer (same formula). No
single term is at fault: each term alone puts the answer above our #1 in 0.34-0.44 of cases (formula-word 0.23,
prior 0.31 in negative mode); the 5 terms split 0-4 for the answer. Cache library cosines are not np-h-faithful
(np-h removes near-copies by row). Public lists (build/top6_public_ranks.csv): the public engine list alone has the
answer at #1 in 16/32 and at 2-5 in 10; our #1 isomer sits at public final rank 2-3 in only 8/32, 4-25 in 14, and
is absent in 10. PubChem promotion changed none of the 32. The public stack demotes our isomer hard: not a near-tie.
Follow-up 2: analog evidence for those cases (`scripts/top6_analogs.py` -> build/top6_analogs.csv; analog_ext,
exact modified cosine 300, np-h c1 mask; answer and our #1 excluded from the analogs; 26 of 32, 6 skipped: no SMILES
for our #1). Morgan-2 Tanimoto to the query's analogs, answer vs our #1. Where the public stack dropped our #1 from
its list (7): weighted vote higher for the answer in 6/7 (median 0.27 vs 0.14), best analog closer to the answer in
6/7 (e.g. 0.98 vs 0.81, 0.97 vs 0.07); neither has own references -> pure analog evidence. Where it kept our #1
(19): 12/19, medians equal (0.19). Per-query oracle over single terms (026r cache, 509 queries): 0.851 vs combined
0.600; noise control (best of 5 noisy copies of the combined score) 0.724.
Follow-up 3: router check (`scripts/router_cv.py`; 026r cache 509 queries x {c1, c2-sim}; analog features from
build/vote_rk_026r.parquet, every validation structure's spectra silenced; LightGBM lambdarank, 5-fold CV by query).
MRR@25 (higher better), nplib_holdout c2 / np_holdout c2: 026r 0.564 / 0.529; window only 0.614 / 0.572.
With prior features the terms router jumps on np (0.863) = the np documentation-prior inflation (026a: prior LB-neutral);
discarded. Without prior: terms router window only 0.616 / 0.551 (no gain: routing among model terms adds nothing);
+analog window only 0.722 / 0.698, +analog hits first 0.657 / 0.615. The analog features carry the gain. Not yet
tested on c2-far (analog relatives with Tanimoto >= 0.7 to the answer removed), where 026w's vote gain reversed.
Follow-up 4 (`scripts/hits_analog_eval.py` -> build/hits_analog_eval_cells.csv; 509 queries x {c1, c2, c2-far};
c2-far = pairs and analogs of structures with Morgan-2 Tanimoto >= 0.7 to the answer removed). MRR@25 (higher better),
nplib c2-far / np c2-far / holdouts mix 15 % class 1 (0.15 c1 + 0.85 c2-far):
- hits rules on 026r: R0 (026r) 0.589 / 0.548 / 0.600; window only 0.614 / 0.572 / 0.601; R3 (slot 1 only for hits
  with model rank <= 3, cosine >= 0.8, > 10 refs; other hits from slot 2) 0.626 / 0.578 / 0.618 (c1 cost -0.05 to -0.13).
- simple analog gate (tuned on np_tune): best wmax6 w 0.25 tau 0.6 0.637 / 0.594 / 0.630; NOT better than the fixed
  026w-like vote (mean, w 0.5) 0.654 / 0.603 / 0.643. Max and threshold gating add nothing on their own.
- learned (5-fold CV): terms only 0.602 / 0.551 / 0.585 (nothing); terms + analog features 0.699 / 0.653 / 0.688
  (+0.045 over the 026w-like vote at mix 15 %); with R3 0.696 / 0.640 / 0.686.
Caveat: 026w's vote also showed validation gains here and was flat on the LB (0.360 vs 0.368).

### 2026-11-30 — np-h c1x: cross-instrument class 1 (scripts/build_np_h_c1x.py)

c1x = np-h c1 plus, per query, every library row of the answer that shares an ingest_lib or an
instrument family (timstof / orbitrap / qtof / qq / trap / other) with any query spectrum
(+8,049 rows -> artifacts/np_h/query_rows_c1x.txt; decoys keep their references). Answer evidence
left (share of queries; best = max cosine query vs answer reference, 0-1, higher = easier):

| split | polarity | n | has refs c1 / c1x | hit >= 0.7 c1 / c1x | mean best c1 / c1x |
|---|---|---:|---|---|---|
| np_holdout | positive-only | 65 | 1.00 / 1.00 | 0.89 / 0.88 | 0.84 / 0.83 |
| np_holdout | negative | 60 | 1.00 / 1.00 | 0.92 / 0.87 | 0.88 / 0.85 |
| nplib_holdout | positive-only | 196 | 0.51 / 0.20 | 0.42 / 0.14 | 0.41 / 0.15 |
| nplib_holdout | negative | 104 | 0.51 / 0.23 | 0.44 / 0.14 | 0.44 / 0.15 |

- np queries are already cross-instrument: c1x removes almost nothing (median 305 answer
  references before and after; all from non-timsTOF libraries). np c1 is easy because the np
  compounds are very well documented (~300 references each), not because of same-lab siblings.
- nplib c1 was half c2 already (51 % keep any answer reference after near-copy removal); c1x
  leaves 20-23 %, with a hit in 14 %.
- Neither split shows a polarity difference in answer evidence, so the LB's negative-mode gap is
  not explained by reference availability on validation.

### 2026-11-30 — LB plan started; final-model retrain with validation data

- Decision (meta/decisions.md): the LB judges the remaining stacks (meta/lb_plan.md); bug check
  = scripts/smoke.py (20 np-h molecules under c2, ~10 min, reference 028g).
- Submitted 09:44 CET (built kernels, single changes): 028c entropy similarity (vs 026r), 028a hit
  threshold 0.9 (vs 026r), 029a Dcut-d2_np8 main model (vs 028g), 027a PMID prior 0.15 (vs 026r).
- Training so far excluded the 2,250 validation structures **and 13,607 training structures with
  Morgan-2 Tanimoto >= 0.7 to them** (exclude_val_sim 0.7 inherited from mergedz_judge; 266,394
  structures used). New: `build_train_data.py --include-val` -> artifacts/train_all/index.npz,
  `train_peakatom.py --exclude-val-sim 0`. Run Dcut-d2_np8_all: fine-tune of d2_np8 on all
  structures, d2_np8's recipe (8k steps), build/run_peakatom_Dcut_d2_np8_all.sh. Its holdout
  cross-entropy is not comparable with earlier runs (different structure set).

### 2026-11-30 — What the public stack's +0.097 "forward pass" is (frozen cells 41/45 of 012)

- Ablation 014 (18 Nov) starved ICEBERG, GLACIER and N1 (1 s budgets): 0.485 -> 0.388. Never followed up.
- Read today (frozen pipeline decoded from 012's FROZEN_B64, cells 41 and 45). The final pass is
  **GLACIER** (ms-pred `glacier.JointModel`, MassSpecGym checkpoint, MIT; dataset
  ahmedberatozer/casmi26-glacier): predicted MS/MS for every candidate at the query's adduct / CE
  bucket, score = mean entropy similarity over the molecule's **[M+H]+ spectra only** (their v29:
  +0.006 vs all adducts). Fusion: after the two-engine RRF list, within same-formula groups of the top
  40, order by z(list score) + 1.0 * z(GLACIER), slot-preserving. ICEBERG's column is explicitly
  **off** in that step: their notes say ICE + GLACIER 0.402 vs GLACIER alone 0.417. N1 extends
  GLACIER to molecules without an [M+H]+ spectrum, via [M+NH4]+ / [M-H2O+H]+ proxies.
- We only ever tried ICEBERG (026o +0.011, 026u +0.003). GLACIER has never been in our stack.
- Both checkpoints are MassSpecGym-trained, i.e. on public library spectra; the hidden test's class-1
  molecules are exactly those with public spectra. ICEBERG on 23 Nov was much stronger on molecules
  from its training set than on unseen ones (0.664 vs ours 0.629 on n = 21 unseen).

### 2026-11-30 — Learned Physics + global atom attention (G1) vs control (G0): launched

Plan `meta/plan_graphormer_lp.md`. `casmi/models/fragapp.py`: `GlobalAtomBlock` (Graphormer-style:
all-atom self-attention per molecule, per-head bias by shortest-path distance clipped at 12,
other molecules masked, pre-LN, zero-initialised output and FFN) and `shortest_paths` (sparse BFS);
`CurveCombAppearance(global_layers=k)` applies k blocks after the local message passing, inside
`atom_states`, so training, inference and gates all use it. Checks: warm start from w256 is exact
(max |diff| 0.0), distances correct, gradients reach the blocks, 64 molecules / 1,408 atoms 0.6 s
on CPU; 3 blocks add 1.58 M parameters (3.18 M -> 4.76 M).
Runs (`build/launch_lp_g0.sh`, `build/launch_lp_g1.sh`; RTX PRO 4500, $0.72/h each): w256 epoch 9
fine-tuned 3 epochs, lr 3e-4, same data and seed; G1 adds `--global-layers 3`. G0 is needed: w256
was still improving at epoch 9 (held-out curve cross-entropy -0.017 per epoch). Decision: G1 vs G0
held-out curve / comb cross-entropy (lower better), by polarity and size; kill if G1 is not below G0.

### 2026-11-30 — G1 vs G0 result: global atom attention ties the control

Held-out (3,721 molecules), lower is better:

| epoch | curve cross-entropy G0 | G1 | comb cross-entropy G0 | G1 |
|---|---|---|---|---|
| 1 | 2.7180 | 2.7266 | 0.7737 | 0.7774 |
| 2 | 2.7071 | 2.7099 | 0.7707 | 0.7719 |
| 3 | 2.6866 | 2.6858 | 0.7680 | 0.7666 |

Epoch 3 by adduct (curve cross-entropy, G0 / G1): [M+H]+ 3.099 / 3.096, [M-H]- 3.315 / 3.314,
[M+Na]+ 3.165 / 3.162, [M+CH2O2-H]- 2.631 / 2.631, [M+Cl]- 2.812 / 2.814. Cost: 22 vs 23 min per
epoch. G1 started behind (zero-initialised blocks) and crossed G0 at epoch 3 by -0.0008 (curve)
and -0.0014 (comb), far below the per-adduct spread; no polarity in which it helps. Reading: the
4-layer local encoder is not LP's bottleneck; long-range atom context adds nothing visible within
3 epochs. Kill criterion formally not met (G1 below G0), but the margin is noise. Remaining
suspects for GLACIER's lead: the fragment decoder (atom-removal slots) and MAGMa-supervised
fragment targets. Spend: 2 pods x ~70 min x $0.72/h ≈ $1.8.

### 2026-12-01 — Two-level ranking (channels + rank fusion): implemented, smoke OK

Plan `meta/plan_two_tier.md`. `LearnedConfig.channels` / `LearnedRanker.channel_fuse`: per-channel
top 40 (lib = library structures in the mass window, similarity >= 0.5, same-formula groups
re-ordered by z(similarity) + z(model score); db = DB candidates by the full ensemble score; dcut / lp /
fw = Dcut, Learned Physics, formula-word alone), pooled by sum_c w_c / (3 + rank_c); library-hit
rule off. Absent key = unchanged pipeline. Smoke (20 np-h molecules, c2 holdout, bug check only;
MRR@25, higher better; reference 028g 0.549): 030a (lib + db) 0.479, 030b (lib + dcut + lp + fw)
0.557; no errors, no short lists, 20-21 s/molecule. Also 1 Dec: 029g/029h (public train ∪ COCONUT
pool, with / without GLACIER) smoke 0.557 both (GLACIER not installed locally).

## 2026-12-01 — Fork of the public 0.514 stack (decision 1 Dec); 030a/b scored

- LB 030a (two-level, lib + db) **0.346**, 030b (two-level, lib + dcut + lp + fw) **0.357**, vs 029a
  0.375 (MRR@25, higher better): two-level ranking closed.
- New LB base: public 0.514 stack (adityaraj0612 exp355 via alexchilton 78-arms). Probe 031a adds our
  hybrid Learned Physics as a third scorer (λ 0.5) to its final same-formula ICEBERG + GLACIER fusion
  (`casmi/fork_overlay.py`, `scripts/build_fork.py`). Local: 2.5 s/molecule, 0 failures.
- Finding: on our account the stack's ICEBERG + GLACIER step fails (`pip install failed`, cp312 wheel
  vs newer CPython); the public metadata's pinned image does not apply to our kernels. Fixed with the
  casmi26-icewheels swap in both 031a and the control 031c.

### 2026-12-02 — 031a / 031c scored

- LB 031c (public 0.514 stack + ICEBERG wheel fix, control) **0.514**: reproduces on our account; the
  wheel swap works.
- LB 031a (031c + hybrid Learned Physics λ 0.5 in the same-formula fusion) **0.511**: −0.003 vs
  control (MRR@25, higher better), noise. Graft 1 of ~3 (decision 1 Dec): no effect.

### 2026-12-02 — GLACIER instrument-gap diagnostic (launched)

- Question: is a timsTOF fine-tune of GLACIER worth it? Stock checkpoint = MassSpecGym, trained on
  [M+H]+ only, instruments Orbitrap / QTOF; the runner maps timsTOF to the QTOF token. A
  negative-mode GLACIER was set aside: on the stand-in test, 366 / 400 molecules have an [M+H]+
  spectrum and 27 are negative-only, so the ceiling is about +0.01 LB.
- `scripts/glacier_diag.py build`: [M+H]+ spectra (≤ 6 per structure and condition), candidates = truth + ≤ 9
  same-formula decoys from the candidate DB. Conditions: tims (QTOF token), tims_orb (same spectra,
  Orbitrap token = zero-training probe), orbi, qtof. Groups: np (all np_tune + np_holdout; 98 % are
  in MassSpecGym, so their Orbitrap/QTOF spectra may be training data), e180 (150 timsTOF
  structures, 1 % in MassSpecGym), nplib (300 non-timsTOF NP-like structures, ~35 % in MassSpecGym).
  No tuning, so holdout structures are fine. 1,587 runner items.
- Runs as private notebook `bindewald/casmi26-gldiag-run` (T4) on private dataset
  `bindewald/casmi26-glacier-diag`; `build/glacier_diag/ship.sh` + `wait.sh`. Decision: report truth score
  (mean entropy similarity) and within-candidate MRR (both higher better) per condition, split by
  MassSpecGym membership; fine-tune only if timsTOF is clearly worse than Orbitrap/QTOF on unseen structures.

### 2026-12-02 — GLACIER instrument-gap diagnostic: no timsTOF gap, no fine-tune

Notebook `bindewald/casmi26-gldiag-run` (T4): 1,587 items, 14,836 candidates, 501 s (97 predictions/s,
0.45 GB). Truth score = mean entropy similarity predicted vs observed; MRR = truth's reciprocal
rank among truth + ≤ 9 same-formula DB decoys; both higher better.

| group | in MassSpecGym | condition | n | truth score | MRR |
|---|---|---|---:|---:|---:|
| np | yes | timsTOF | 206 | 0.581 | 0.831 |
| np | yes | Orbitrap | 226 | 0.475 | 0.818 |
| np | yes | QTOF | 233 | 0.399 | 0.801 |
| e180 | no | timsTOF | 149 | 0.535 | 0.978 |
| nplib | no | Orbitrap | 69 | 0.400 | 0.738 |
| nplib | no | QTOF | 64 | 0.246 | 0.663 |

Paired on the same np structures (cond − timsTOF): Orbitrap truth score −0.071 ± 0.014, MRR +0.014 ±
0.018; QTOF −0.153 ± 0.015, MRR +0.005 ± 0.016. Orbitrap token on timsTOF spectra: e180 −0.005 ±
0.005 / MRR +0.003 ± 0.009; np −0.015 ± 0.004 / +0.008 ± 0.014.
- GLACIER fits timsTOF spectra **better** than Orbitrap/QTOF spectra of the same structures, and
  ranks the truth as well (MRR within noise). Part of the higher similarity may be simpler timsTOF
  spectra, but the ranking metric shows no gap either. Unseen e180 structures rank well too (0.978;
  drug-like formulas, easier decoys).
- **Decisions:** no timsTOF fine-tune of GLACIER; no instrument-token probe (no effect). Negative-mode
  GLACIER stays out (≤ ~8 % of molecules).
- Side finding: GLACIER is cheap on a T4 (~100 candidates/s), so wider GLACIER coverage (more
  isomers per group) is affordable inside the 9 h budget.

### 2026-12-02 — 031b scored: Dcut re-ranking the fork's final top 25 is a clear loss

- LB 031b **0.455** vs control 031c 0.514 (MRR@25, higher better): −0.059, about 7 rank-1 hits
  on the public subset. The stand-in check (rank 1 changed 1 / 80) could not see this. Dcut's
  order across formulas is worse than the public stack's. Graft 2 of ~3 negative (031a −0.003).
- 031d (Dcut proposes same-formula DB isomers before ICEBERG + GLACIER) commit run OK on Kaggle.

### 2026-12-02 — Stock GLACIER on negative-mode spectra: real signal on [M-H]-, weak on formate

Notebook `bindewald/casmi26-gldiag-neg` (runner copy patched to accept [M-H]- / [M+CHO2]-; the
checkpoint's adduct table has those slots, MassSpecGym training was [M+H]+ only). 1,312 items,
547 s. Within-candidate MRR (truth + ≤ 9 same-formula DB decoys; higher better; chance ≈ 0.29):

| group | in MassSpecGym | [M+H]+ | [M-H]- | formate |
|---|---|---:|---:|---:|
| np | yes | 0.802 (235) | 0.576 (202) | 0.416 (71) |
| nplib | yes | 0.724 (127) | 0.591 (132) | 0.459 (26) |
| nplib | no | 0.643 (35) | 0.664 (168) | 0.503 (6) |
| e180 | no | 0.975 (127) | 0.763 (150) | 0.583 (6) |

Paired [M-H]- minus [M+H]+ on the same structures: np −0.212 ± 0.027, nplib (seen) −0.130 ± 0.038,
nplib (unseen) −0.044 ± 0.075, e180 −0.199 ± 0.030.
- **Decision:** zero-training probe 031f — the fork's GLACIER also scores [M-H]- spectra, only for
  molecules without an [M+H]+ / [M+Na]+ spectrum (~30 test molecules); formate left out. A
  negative-mode fine-tune would aim at closing the ~0.2 gap; decided after 031f.

### 2026-12-02 evening — fork probes 031d/e/f/g submitted (scores pending)

- 031e (Dcut channel, insert after group's last member) 19:58; 031f (GLACIER on [M-H]- for
  negative-only molecules) 22:48; 031d (Dcut channel, insert after group's first member) 22:49;
  031g (031e + 031f) 23:04. All kernels checked on the stand-in (no failures). Predictions
  ~0 ± 0.015 vs 031c 0.514 (MRR@25, higher better). Rule (1 Dec): if none moves the fork, stop
  grafting; fork final = 031c.

### 2026-12-03 04:30 CET — 031e scored: public LB 0.514 (= control)

- 031e (Dcut candidate channel, isomers inserted after the formula group's last member, before
  ICEBERG + GLACIER): **0.514** MRR@25 (higher better), identical to 031c 0.514. Inserted isomers
  either never reach the top ranks or swap places without changing any public hit. Graft 2 of ~3
  with no move (031a 0.511, 031b 0.455 harmful). 031d/031f/031g still pending.

### 2026-12-03 08:20 CET — 031d/f/g scored; stop grafting the fork

Public LB, MRR@25 (higher better), control 031c = 0.514, one rank-1 hit ≈ 0.008, SE ≈ 0.035:

| Sub | Change | LB | Δ vs 031c |
|---|---|---|---|
| 031e | Dcut channel, insert after group's last member | 0.514 | 0.000 |
| 031d | Dcut channel, insert after group's first member | 0.509 | −0.005 |
| 031f | GLACIER on [M-H]- for negative-only molecules | 0.515 | +0.001 |
| 031g | 031e + 031f | 0.515 | +0.001 |

All within one hit. With 031a (0.511) and 031b (0.455) that is six grafts without a move → per
the 1 Dec rule, stop grafting; fork final = 031c (0.514; 031f/031g equivalent). Negative-mode
GLACIER: stock model reaches ~8 % negative-only molecules but moves at most a fraction of a hit on
the public 31 %; a 3–4 day fine-tune is not justified by this signal.

### 2026-12-03 09:55 CET — GLACIER vs our models on identical candidate sets

`scripts/glacier_vs_ours.py` scores the GLACIER diagnostic's items (truth + ≤ 9 same-formula DB
decoys, [M+H]+, conditions tims/orbi/qtof, real instrument for our models) with the Dcut ensemble
(6 nets, mean z) and Learned Physics; compared with GLACIER's scores from the 2 Dec Kaggle run
(`build/glacier_diag/out/gl_out.json`). 1,186 of 1,227 items scored by all three; 0 failures; CPU,
~3.5 s/item (Dcut) and ~4.2 s/item (LP). All validation structures are excluded from our training
(exclude_val_sim 0.7); GLACIER was trained on MassSpecGym (in_msg = structure in MassSpecGym).

Paired difference vs GLACIER, MRR (higher better; chance ≈ 0.29), mean ± SE over structures:

| Group | in MassSpecGym | Structures | GLACIER MRR | Dcut − GLACIER | LP − GLACIER | GLACIER+Dcut (mean z) − GLACIER |
|---|---|---|---|---|---|---|
| nplib | no | 116 | 0.69 | **+0.107 ± 0.034** | +0.035 ± 0.031 | +0.088 ± 0.024 |
| nplib | yes | 168 | 0.75 | −0.007 ± 0.026 | −0.073 ± 0.024 | +0.036 ± 0.018 |
| np | yes | 229 | 0.82 | −0.006 ± 0.015 | −0.041 ± 0.017 | +0.017 ± 0.010 |
| e180 | no | 147 | 0.98 | +0.011 ± 0.008 | +0.003 ± 0.008 | +0.010 ± 0.006 |

- On structures GLACIER never saw, Dcut beats it by ~0.1 MRR (3 SE); on MassSpecGym structures
  they tie. GLACIER's edge on the np set is memorisation, not a better model. Learned Physics is
  weaker than both except on unseen structures (tie).
- The two are complementary: GLACIER + Dcut beats GLACIER alone in every group.
- Not yet tested on the LB: Dcut *inside* the fork's same-formula fusion (031d/e added isomers,
  031b re-ranked across formulas — different things).

### 2026-12-03 16:24 CET — 031h pushed: Dcut as third scorer in the fork's same-formula fusion

031a's cell with Learned Physics swapped for the 6-net Dcut ensemble (`build_fork.py --dcut-fuse`,
[M+H]+/[M+Na]+ spectra only, lam 0.5). Motivated by the like-for-like comparison above (Dcut +0.107
± 0.034 MRR over GLACIER on unseen nplib structures; GLACIER + Dcut better than GLACIER in every
group). Kernel `bindewald/casmi26-fork514-dcfuse` v1; `build/ship_031h.sh` checks the log and
submits. Prediction (shrunk): +0.00 to +0.02 vs 031c 0.514.
- 20:32 CET: 031h submitted (ref 59315842). Log download had hit Kaggle 429s for ~4 h: the CLI lists
  thousands of ice_site output files 20 per request; `--page-size 200` fixed it (use it in all
  ship scripts). Commit-run log: Dcut 371 molecules, 0 failures, 94 s; wheel fix applied; ICE+GL OK.
- 2026-12-04 03:20 CET: 031h was submitted twice (59315842 20:32, 59315929 20:35; identical
  output, one extra slot used). Cause: the first resume script was launched as the tail of an
  `a && b && nohup X &` chain, so `$!` held the chain's subshell, not the script; `kill` of that pid
  left the script running, and it submitted after the restarted one. Fix: launch `nohup X &` as its
  own statement before `echo $! > pid`, and check with `ps` that the target is gone after a kill.

### 2026-12-04 04:50 CET — 031h scored: public LB 0.509 (control 0.514)

Dcut as third scorer in the same-formula fusion: 0.509 MRR@25 (higher better), −0.005 vs 031c,
under one rank-1 hit. Validation said Dcut beats GLACIER by ~0.1 on unseen structures, but on the
public 31 % adding it to the same-formula fusion moves nothing (the stand-in commit run's 11/400
reranked lists are placeholders, so the real number of affected test molecules is unknown).
Seventh fork graft without a move; fork final stays 031c (0.514).

### 2026-12-04 12:50 CET — removal probes 032r1–r5 on the 0.514 fork (what carries the score)

Context: seven grafts on the fork's same-formula scorer moved nothing; our own pipeline is 0.357 vs
0.514. alexchilton's 78-arm table (in the pulled notebook) shows the stack grew from 0.403 to 0.514 in
~40 steps of +0.001–0.006, so single-overlay removals would be noise; these remove whole parts.
The fork = a frozen 0.465 pipeline (base64 + SHA-256 in fork cell 9, executed cell by cell by
runner.py) + neural consensus (cell 12) + ~15 overlays (cells 13–29) + ICEBERG/GLACIER fusion (31).
`scripts/build_fork.py --ablate R1..R5` (control 031c + one removal):

| Probe | Removed |
|---|---|
| R1 | PubChem channel (105M-structure tier + promotion gate): frozen cell 34 raises, PC = {} |
| R2 | Engine 2 (COCONUT/ChEBI/LIPID MAPS/PubChemLite ranker): frozen cell 32 empties its lists |
| R3 | candidate generation: Engine 1 generate=False, P5 tail (22) and virtual NP tier (29) skipped |
| R4 | external reference spectra: Engine 1 library = train only; extlib overlay (20) returns early |
| R5 | all overlays: fork cells 13–29 and 31 skipped |

R1–R4 commit in smoke mode (whole pipeline on the 12 visible molecules) to test the edit; the ship
script (`build/ship_032.sh`) checks a per-probe log marker, that the frozen pipeline reached its last
cells and that submission.csv exists, then submits. Kaggle allows 2 GPU sessions at once, so R3–R5
queue behind R1/R2.
- 14:30 CET: R1 and R2 smoke commits failed (no slot used) on smoke-only acceptance checks that
  expect every part to produce output: frozen cell 50 asserts non-empty Engine 2 and PubChem lists;
  cell 41 re-raises the N1 GLACIER failure in commits. Finding: the frozen stage's ICEBERG/GLACIER
  score only Engine 2's candidates (BASE_ICE False), so R2 also removes the frozen forward-model
  re-rank (the fork's final fusion cell still runs). Both checks are off in the scoring rerun; R1/R2
  rebuilt with them relaxed (`SMOKE_ENG_PC`, `SMOKE_N1`) and relaunched (`build/ship_032b.sh`, longer
  push retries). R3/R4 smoke runs started 14:24/14:25.
- 15:03 CET: 032r3 (no generation) smoke commit passed, submitted (ref 59351029). 032r1 v2 pushed 15:03; 032r5 push retries re-armed 15:52.
- 16:53/16:55 CET: 032r4 (no external reference spectra, ref 59354333) and 032r5 (no overlays, ref 59354403) submitted after their checks passed. R1 queued at Kaggle; R2 waiting to push.
- 17:48 / 19:32 CET: 032r1 (no PubChem channel, ref 59355924) and 032r2 (no Engine 2, ref 59358723) submitted, kernel v2 each. All five removal probes in; today's slots used.
- 22:08 CET: scored 032r3 (no generation) **0.483** (−0.031 vs 031c 0.514) and 032r5 (no overlays) **0.473** (−0.041). Both above the 0.02 readability bar: candidate generation (~4 public rank-1 equivalents) and the overlay stack (~5) each carry real weight. R1, R2, R4 pending.
- 23:52 CET: scored 032r1 (no PubChem channel) **0.444** (−0.070 vs 031c, ~9 public rank-1 equivalents): the largest single part so far. R2, R4 pending.
- 4 Dec, after R1: read the fork's frozen PubChem channel (cells 34/43). It searches ~105M PubChem structures *outside* its main pool, scores them by fingerprint fit + 0.15·(log1p SIDs + log1p PMIDs), always shortlists the 200 most documented in the mass window, and merges them as a separate channel: fixed interleave slots (main list keeps rank 1) only when no strong library hit; a confident (S > 6) and documented (pop ≥ 5) proposal is promoted to rank 1 (fork notes: promotion alone ≥ +0.024). Our DB (2.84M, literature-filtered) covers 53% of nplib structures; ≥1-synonym tier 76%, full PubChem 80% (BACKLOG, deferred 14 Nov). Candidate coverage is the likely main gap of our own pipeline.

### 2026-12-04 (night) — 033: 90M PubChem tier as a gated, promotable channel on the 029a base

- Decision logged (meta/decisions.md 2026-12-04). Code: `with_tier2` now also wraps the learned
  ranker (029a path); tier-2 options `tier2_pop` (LearnedConfig.pop_weight: + λ·std·(log1p n_sid
  + log1p n_pmid)), `tier2_rerank_top` (peakatom graph rerank depth on the tier-2 window, default
  64, shallow model copy), `tier2_promote_s` / `tier2_promote_pop` (TierConfig: tier-2 leader to
  rank 1 if z + 0.25·pop > S and pop ≥ 5). CandidateDB `meta_cols` (90M DB loads n_sid only).
  tests/test_tiered.py + promotion test pass.
- Kaggle stand-in test is all exact library copies → the gate skips tier 2 there, so the commit
  run cannot exercise it: local smoke on np-h c2 (build/smoke_033.py) and np-h kernels instead.
- Local smoke, first 20 np-h molecules, c2 (MRR@25, higher is better): 029a 0.522; + tier 2 slots
  2/4/6, pop 0.15, promotion S>6 & pop≥5: 0.473; same with the fork's gentle slots 4/8/12/16/20:
  0.516. No ranker failures; 10–14 s/molecule locally (029a alone 18 s). Promotion never fired:
  tier-2 leaders have pop ≤ 3.5 (median 1.4; well-documented structures are in the main pool).
  np-h answers are library structures, nearly all in db_np, so tier 2 can only displace here:
  this measures the channel's cost (−0.006 with gentle slots), not its gain. The gain (answers
  outside the 638k main pool) only the LB can show (cf. 007: np-h-like splits penalise coverage).
  A coverage count of np-h answers in the 90M DB was stopped (container memory).
- 5 Dec 04:35 CET: removal probes complete (public MRR@25, higher is better; control 031c 0.514):
  R2 no Engine 2 **0.423 (−0.091)**, R1 no PubChem channel 0.444 (−0.070), R5 no overlays 0.473
  (−0.041), R3 no generation 0.483 (−0.031), R4 no external reference spectra 0.508 (−0.006,
  noise). R2 also removes the frozen-stage ICEBERG/GLACIER rerank (it scores only Engine 2 lists;
  fork notes: ICE +0.013, GL +0.006), so Engine 2 itself ≈ −0.07. Engine 2 = a two-ranker
  engine: candidates from COCONUT, ChEBI/LIPID MAPS and train; evidence from library matching
  (incl. adduct-shifted), analog propagation, fingerprint models and fragment matching; two
  gradient-boosted rankers blended, top-40 fused into the main list by reciprocal-rank fusion.
- 5 Dec 04:34 CET: 033a kernel (casmi26-inference-t2 v1) COMPLETE, all checks passed: main pool
  638,266, tier 2 loaded (90,241,210, gentle slots, promotion on), 0 errors, 33.4 s/molecule
  (029a 25.2; stand-in test gates tier 2 off, the hidden run may be slower; 9 h limit). Not submitted.
- 5 Dec 05:45 CET: 033a submitted (ref 59375503).

### 2026-12-05 — 034g1: graft probe, the 0.514 stack on our own candidate lists

- Puzzle: parts that carry the fork (R1–R5) did little when added to our stack; seven grafts on
  the fork's scorer moved nothing. Hypothesis: the fork's assembly (trained source-trust ranker,
  rank-1 promotion, fusion) is the lever. Probe G1 (user OK 5 Dec): 031c with Engine 1's ranked
  lists replaced by 029a's (our pipeline runs in the background from a cell before the pinned
  pipeline; frozen cell 39 waits and swaps; Engine 1 still runs for lib_max / P5 tail). Fails
  loudly (raise) if our lists are missing. Page meta/submissions/034g1-fork514-graft-own.md.
- Runtime: fork smoke log (032r2, 12 molecules): Engine 2 670 s, PubChem 107 s, Engine 1 ~170 s
  incl. setup. The fork's own guards skip steps after 8.2–8.5 h; 029a adds ≈ 2.8 h CPU
  concurrently. Timeout risk; the commit run measures our part in situ on 12 molecules.
- 08:53 CET: commit (smoke) run pushed (build/ship_034g1.sh; no submit).
- 029a profile (cProfile, 8 np-h molecules, 349 s in `rank`, profiler overhead inflates totals):
  physics rescore 198 s (57 %; fragment enumeration 211 s cumulative incl. shared calls, RDKit
  bond-cleavage components and physics tables), peakatom cross-rerank 141 s of which molecule
  featurisation (`mol_tensors`) 120 s; network forward passes ≈ 50 s. → The cost is CPU chemistry,
  not the network: moving Dcut to the GPU would save < 15 %. Speed-ups, if needed, are a smaller
  `physics_top` / `rerank_top` or caching fragments across models, not CUDA.
- 09:50 CET: 034g1 commit (smoke, 12 molecules) COMPLETE, all checks passed: own pipeline 28.3 s/molecule
  running beside Engine 2 (alone on Kaggle 25.2), done in 402 s, before Engine 1's stage (wait 0 s);
  12 of 12 Engine 1 lists replaced; frozen pipeline reached its last cells; SUBMISSION READY.
  Cost to the fork: Engine 2 670 → 732 s (+9 %), whole commit 2,336 → 2,522 s (+8 %). Hidden run:
  our part ≈ 400 × 28 s ≈ 3.1 h in parallel with Engine 2 + PubChem; Engine 1 waits only for the
  remainder. The fork's hidden runtime is not visible to us, so the 9 h fit is not certain.
- 11:06 CET: 034g1 submitted (ref 59385900; user OK).
- 11:30 CET: **033a scored 0.382** public MRR@25 (higher is better), +0.007 vs 029a 0.375: about one
  rank-1 hit, inside the ±0.035 noise; prediction was −0.01 to +0.02. The 90M tier 2 (gentle slots,
  popularity 0.15, promotion that never fires on our leaders) does not hurt and may help slightly;
  far from the fork's channel (R1: −0.070). Hidden run ≤ 5 h 45 min (scored between 10:30 and 11:30 CET; stand-in test gates tier 2
  off). Best own score now 033a 0.382; own-final candidate.
- 20:05 CET: **034g1 scored 0.438** public MRR@25 (higher is better). Same assembly, different base
  list: Engine 1 (031c) 0.514 vs 029a 0.438 → the fork's base list is worth ≈ +0.076 over ours
  inside its assembly. Same base list, different assembly: 029a alone 0.375 vs inside the fork 0.438
  → the fork's assembly is worth ≈ +0.063 on our lists. Both are levers, of similar size (each
  ≈ 2 standard errors). Neither band of the prediction (≥ 0.48 assembly / ≤ 0.42 base) held: both.
  Caveats: our lists replace Engine 1's pool-popularity re-rank (POOLPOP_MU 0.15) too, and the
  fork's late time guards may have skipped overlays (hidden log not visible; run finished ≤ 9 h).
  Engine 1 (v4n) is itself FPNet fingerprints + library features scored by 4 LightGBM boosters,
  i.e. a learned ranker over evidence families, so "learned trust over evidence" shows up at both levels.

### 2026-12-05 (night) — 034g1r1 / 034g1r2: which part of the fork's assembly lifts our lists?

- Correction (22:00 CET): the plan "learned fusion ranker + promotion for the own final" repeats
  tested losses: 029b trust ranker 0.349, 029c analog ranker 0.324, 030a/b channel fusion
  0.346/0.357 (all below their base). Not rebuilt.
- Instead (user OK): split 034g1's +0.063 (our 029a lists 0.375 → 0.438 in the fork's assembly) with
  two combined probes, G1 + R1 (no PubChem channel) and G1 + R2 (no Engine 2; also removes the
  frozen-stage ICEBERG/GLACIER, as in R2). `scripts/build_fork.py --ablate G1R1|G1R2`
  (FROZEN_SUBS = G1's + R's edits). Reading (public MRR@25, higher is better; ±0.035): near 0.375
  → that part carries the gain on our lists; near 0.438 → it does not.
- 22:18 CET: both commit (smoke) runs pushed (`build/ship_034g1x.sh r1|r2`, submits on pass).
- 6 Dec 02:22 / 02:24 CET: both commit runs passed (12/12 lists replaced, markers present; ~4 h incl. queue); submitted 034g1r2 (ref 59416635) and 034g1r1 (ref 59416699). They count against 6 Dec's slots (3 left).

### 2026-12-06 (early) — tier-2 margin rule (the fork's second promotion path), c2-out test

- Read the fork's merge cell (frozen 43, consts in frozen 26): the PubChem leader takes rank 1 if
  (S > 6 and pop ≥ 5) **or rel > 150**, rel = its raw f·z log-likelihood minus the best main-pool
  f·z; slots 2/4/6/8/10 if rel > 600, else 4/8/12/16/20; channel off at lib_max ≥ 0.9. 033a
  copied only the S/pop rule (never fired: tier-2 leaders are poorly documented) and the gentle
  slots. The margin rule fires when the answer is outside the main pool, which np-h (answers ~all
  in pool) cannot show: explains 033a +0.007 vs the fork's channel −0.070 (R1) only in part, but it
  is the untested piece.
- Code: TierConfig rel_promote / rel_aggressive / slots_aggressive (cfg tier2_rel_promote,
  tier2_rel_aggressive, tier2_slots_aggressive); rel = raw Dcut score of tier 2's leader minus the
  best raw Dcut score of the main window (LearnedRanker info win_max_raw / raw_of). Diagnostics log
  t2_rel, t2_extra, main_list. cfg holdout_main_only (validation c2-out: the answer also leaves the
  main pool but stays in the 90M tier; TieredRanker no longer hides main-excluded keys from tier 2).
- Test: 033a on the first 200 np-h molecules, c2 and c2-out (build/run_c2out.sh), rules replayed
  offline (scripts/sim_tier2_rules.py).
- 04:31–04:34 CET: both local runs (c2, c2-out) OOM-killed after loading: the Docker VM has ~5.6 GB available (≈4 GB anon memory held outside this container's processes; our processes 1.6 GB), the 033a + 90M tier run peaks ~7 GB. Options asked: free VM memory, or Kaggle np-h CPU kernels (needs code + np-h dataset updates).
- 04:50 CET (user: Kaggle np-h kernels): casmi26-np-h dataset version + answers_ik14.txt, code dataset push, kernels casmi26-nph-t2-c2 / -c2out (033a cfg, first 200 np-h molecules; build/make_nph_t2.py, build/nph_t2.sh). Code changes are inert at defaults (pending LB reruns unaffected).
- 07:24 CET: np-h kernels done (first 200 molecules; c2 32.7 s/molecule, c2-out 45.0). c2-out removed
  425 answers (450 DB keys) from the main pool. rel (raw Dcut, tier-2 leader minus main best)
  percentiles 10/50/90: c2 −0.092 / 0.010 / 0.160, c2-out −0.068 / 0.036 / 0.265 (weak separation).
  Replay (scripts/sim_tier2_rules.py), MRR@25 (higher is better), c2 / c2-out:

  | rule | c2 | c2-out | break-even share of answers outside the pool |
  |---|---|---|---|
  | 033a (gentle slots, no margin rule) | 0.494 | 0.153 | – |
  | promote rel > 0.25 | 0.493 | 0.202 | ~2 % |
  | **promote rel > 0.2** | 0.490 | 0.213 | ~6 % |
  | promote rel > 0.2 + slots 2/4/6/8/10 if rel > 0 | 0.472 | 0.268 | ~16 % |
  | promote rel > 0.15 | 0.478 | 0.220 | ~19 % |
  | promote rel > 0 | 0.371 | 0.351 | ~47 % |

  Chosen: promote rel > 0.2, no aggressive slots (033b). Expected LB change at 20–30 % of answers
  outside the pool: ≈ +0.01 (inside LB noise ±0.035; the probe can show only a large surprise).
  Promotions: 8 of 200 c2, 30 of 200 c2-out.
- 07:35 CET: 033b kernel (casmi26-inference-t2b, cfg build/cfg_033b.json) commit run pushed
  (build/ship_033b.sh; does not submit).
- 07:50 CET: user OK to submit 033b once its commit run passes (build/submit_033b.sh waits on ship_033b, then submits).
- 11:08 CET: scored (public MRR@25, higher is better): 034g1r1 (G1 minus PubChem channel) **0.410**,
  034g1r2 (G1 minus Engine 2, incl. its ICEBERG/GLACIER rerank) **0.409**, vs 034g1 0.438 and 029a
  0.375. On our lists each part is worth ≈ 0.03 (≈ 1 SE each); together ≈ 0.057 of the 0.063
  assembly gain, the rest overlays. On Engine 1's lists the same parts were worth 0.070 / 0.091: they
  add less than half as much on our lists. Engine 2 proper on our lists ≈ 0.01 once ICEBERG/GLACIER
  (fork notes ≈ 0.02) are taken out → not worth rebuilding. The fork's PubChem channel adds 0.028 on
  our lists vs our own channel's 0.007 (033a): 033b (margin promotion) targets that gap.
- 11:13 CET: 033b commit run COMPLETE (rule active, 0 errors, 32.7 s/molecule on the stand-in), submitted (ref 59435791). 2 slots left today.
- 11:34 CET: 033c = 033b + pmid_weight 0.15 (main-list paper-count prior, Engine 1-like documentation re-rank; 027a gave +0.010 on 026r). Kernel casmi26-inference-t2c pushed, submits on pass (user OK).
- 13:29 CET: fast commit (user: no new results since yesterday): build/fast_commit.py patches pipeline kernels so the commit run on the stand-in ranks 12 molecules (IS_RERUN = env KAGGLE_IS_COMPETITION_RERUN or test rows != 1,213) and writes a full-format file; the scoring rerun runs all. 033c v1 (full commit, 2 h in) replaced by v2 with fast commit.
- 13:42 CET: 033c v2 fast commit COMPLETE in ~13 min (12 molecules, 34.5 s/molecule, 0 errors, 400 rows written), submitted (ref 59441410). 1 slot left today.
- 21:57 CET: scored (public MRR@25, higher is better): 033b **0.370** (−0.012 vs 033a 0.382), 033c **0.378** (+0.008 vs 033b). Both within noise (±0.035); the margin rule's predicted +0.01 is not visible, the paper-count prior repeats 027a's +0.01. Own best stays 033a 0.382.
- 22:10 CET: 029d submitted (ref 59458945; kernel casmi26-inference-d2np8all v1 from 30 Nov). Today's slots used. Written diagnosis of the anti-synergy pattern given to the user (within-formula saturation, validation-selected components, excluded test-like chemistry, additive dilution, LB noise, half-grafts, unobservable hidden run, 125-molecule tuning).

### 2026-12-06 (night) — Plumbing audit: do the components get their inputs, are their outputs used?

User: the components and rankings may be fine and the way they work together jinxed (inputs not
reaching a tool, outputs ignored). Checks so far (no slots):
- Code trace of `LearnedRanker.rank`: every query spectrum reaches the model (mean over spectra),
  the library search (same-mode references, mean over spectra of the best cosine), Learned
  Physics and formula-word (all spectra, energies parsed, adduct sign from the name); the
  physics / formula-word z-sums use the top 64 of Dcut+Dphys; tier 2 sees the main pool's
  complement. Kaggle 033c log: external libraries (1,005,327 spectra), db_cur 638,266, both models,
  Learned Physics hybrid, formula-word, tier 2 (90.2M) all load; stand-in input checks pass.
- Files: np-h c2 (200) and stand-in lists have 0 unparsable SMILES, 0 duplicate IK14 slots, 0 short
  lists. np-h c2: answer in the top 25 for 173/200; rank 1: 72, ranks 2–5: 58, 6–25: 43.
- Data inputs: db_np n_pmid is 0 for 76.8 % of rows (≥ 1: 23 %, ≥ 5: 8 %): the PMID prior is close
  to a binary flag. Precursor peak kept by preprocessing, but on timsTOF (stand-in) it is the max
  peak in only 7–10 % of spectra (np-h 20–24 %): not a false-hit driver on the test.
- Library-hit override (np-h c2, 200): 53 molecules (27 %) carry a false hit ≥ 0.7; rank 1 wrong in
  all 53 (no-hit molecules: 49 % right). Under the false hits, the model's own order had the answer
  at rank 1 in 18 (34 %), rank 2 in 9. hits_analog_eval (29 Nov) already measured the trade-off
  (model-confirmed hits: c2 +0.03, c1 −0.05 to −0.13); LB threshold probes (026p/028a) were −0.015.
- Term controls (026r cache, 540 validation queries, window order, MRR@25 higher is better):
  stored final 0.566 = offline replay 0.566 (the combination runs as coded); answer in window
  94 %, in the physics top 64 90 %, formula-word scored 97 %. Dcut alone 0.530, Dphys alone 0.506,
  Dcut+Dphys 0.528 (Dphys adds nothing on validation; it halves Dcut's share). Negative controls:
  physics weight 0 → 0.506 (−0.06), formula-word weight 0 → **0.583 (+0.017: FW is negative on
  validation; LB 026c said +0.023)**. Noise controls: random physics 0.419 (−0.15), random FW 0.498
  (−0.07): each term has large authority at weight 1. Positive controls: oracle physics 0.863,
  oracle FW 0.894, both 0.921: outputs are used. Verdict: the plumbing is sound; the terms carry
  high authority and validation cannot even fix their sign (FW), so a term that does not transfer
  costs ~0.07–0.15 in the window order.
- Input controls launched on Kaggle (np-h, 033a cfg, c2, 200 molecules; cfg `perturb`): no_ce
  (energies blanked), one_spectrum (first spectrum per molecule), scramble (peak lists permuted
  across molecules; must collapse the score). build/nph_ctl.sh.
- 7 Dec 05:20 CET: 029d scored **0.371** (−0.004 vs 029a 0.375, noise): fine-tuning on all
  structures incl. the validation set and its relatives does not move the LB (reason 3 of the
  anti-synergy list is out). Control kernels (no_ce / one_spectrum / scramble) ERROR 03:24 CET:
  `perturb` was popped after build_ranker had consumed the cfg (BaselineConfig TypeError); fixed
  (popped with the other run options), code re-pushed, kernels relaunched 05:25 CET.
- 7 Dec 07:50 CET, input control **one_spectrum** (np-h c2, 200 molecules, 033a cfg, Kaggle,
  40.8 s/molecule; MRR@25, higher is better): **0.434 vs baseline 0.494** (−0.060). Split by
  spectra per molecule: n=1 0.505 → 0.505 (63 molecules, identical: determinism check passes),
  n=2 0.488 → 0.432, n=3 0.529 → 0.389, n=4+ 0.431 → 0.354. Rank-1 hits 72 → 59; 49 molecules
  worse, 21 better. Multi-spectrum fusion is wired in and worth ≈ +0.06 on c2; not a plumbing
  fault. no_ce and scramble still running.
- 7 Dec 08:15 CET, remaining input controls (same setting; MRR@25, higher is better; baseline
  0.494, 72 rank-1 of 200): **no_ce 0.488** (71 rank-1; 147 molecules identical, 23 better, 30
  worse): blanking every collision energy costs 0.006, i.e. the energy input is nearly inert in
  the stack (Learned Physics curves and the model's energy conditioning included). **scramble
  0.107** (8 rank-1, 91 in the top 25; 157 worse): peak lists permuted across molecules collapse
  the score as required; the residual 0.107 is the spectrum-free floor (mass window + priors +
  slot filling). Negative control passes, inputs reach the tools.
- 7 Dec 08:10 CET, window-recall check (scratch script; is the answer inside the ±10 ppm
  candidate window at all?). Physical precursor error on timsTOF train data (neutral mass from
  precursor_mz + adduct vs the structure's mass): enveda-180 (15,165 spectra of 2,341 structures
  in db_np) median +1.49 ppm, 1–99 % range −3.1 to +4.2, none beyond 10 ppm for any adduct;
  enveda-np-examples (1,172 spectra) median +1.55, 99 % at 6.1 ppm, 2 spectra beyond 10 ppm, 0
  structures beyond 10 ppm by the per-molecule median. Stand-in test: 400 molecules, 27 %
  multi-adduct, largest within-molecule neutral-mass spread 5.5 ppm; 32 molecules with a unique
  train match all inside 10 ppm (median +2.4). → On the test instrument the window is not a
  recall problem and adduct labels are consistent. **np-h queries:** np_holdout 0 of 125 outside
  10 ppm; **nplib_holdout 36 of 300 (12 %) have the answer outside ±10 ppm** (21 beyond 30 ppm,
  up to 45,000 ppm; 30 molecules with spectra whose neutral masses disagree by > 10 ppm, i.e.
  wrong adduct or precursor labels in the public libraries). These queries are unanswerable
  through the main window; 15 of them (10–30 ppm) are reachable only by the wider-window fill,
  which fires when the main window is short (small pool), a validation-only artefact. The
  library index windows references by the structure's mass (build_library meta.mass), so
  mislabelled references are still retrievable for a correct query (checked, not a bug).

### 2026-12-07 — Solution attempts 035a–d (user: "I am tired of more tests. propose some solution attempts" / "go for it")

Diagnosis written up for the user this morning (not a wiring bug; one retrieval route with
re-weighting terms vs the fork's several candidate routes with rank-1/rank-2 decisions; the fork's
single-part removals sum to 0.23 against a 0.14 gap = redundancy we lack; our weak-positive stratum
ties the public stack exactly, the whole gap is in library-evidence and out-of-pool molecules).
Five attempts proposed; built today:
- **035a** hit/window alternation (`LearnedConfig.alternate`): slot 2 = window leader when slot 1
  is a library hit. Replay on the 026r c1 cache (319 queries): 0.7816 → 0.7854 (+0.004).
- **035b** the 90M DB as the single main window with the current engine (cfg `db: db_full`,
  new `model_rerank_top` 96 caps the peakatom graph rerank; 007 did this with gpu3 + prior).
- **035c** tier-2 leader at rank 2 (`TierConfig.rank2_weak` / `rank2_t2z`; `tier2_rank2_*` cfg):
  no hit and tier-2 leader z ≥ 6. Replay on the np-h tier-2 diagnostics (scratch rank2_replay):
  c2 0.4937 → 0.4920 (fires 4 %), c2-out 0.153 → 0.182 (fires 13 %); z ≥ 4 would be −0.010 /
  +0.062; break-even at ~7–12 % out-of-pool answers, so the conservative threshold ships.
- **035d** = 035a + 035c.
- Dropped: confidence-selected rank 1 (the single term with the largest top-1 margin takes slot 1).
  Replay on the 026r cache: negative at every threshold (c1 −0.001 to −0.002, c2-like −0.005 to
  −0.021): the z-sum leader beats any single confident term; the oracle gap is not cashable by a
  margin rule.
- Deferred: Dcut retrain with 90M-window negatives (needs the 90M DB on a pod; after today's probes).
- Infra: `build/make_035.py` derives a probe kernel from the packaged template (new CFG, slug,
  fast-commit patch); `build/ship_035.sh <variant> <slug> <marker> <msg>` pushes, checks, submits.
- 09:40 CET: first local smoke failed (`alternate` not in the learned-config key list of
  build_ranker → BaselineConfig TypeError); fixed, smoke relaunched.
- 09:40 CET: local tier-2 smoke died after model loading (5 GB free in the VM; the 90M tier does
  not fit beside the models, as on 6 Dec) → the rank-2 rule is covered by a stub unit test
  (tests/test_tiered.py::test_rank2_rule_puts_confident_tier2_leader_second, 5 pass) and the
  Kaggle commit run. Alternation smoke without tier 2 (6 np-h c2 molecules, 20 s/molecule, 0
  errors): fired on the one molecule with a library hit, `score_gap_z` logged.
- 09:41 CET: build/launch_035.sh started (code push, four kernels 035a–d, fast commits, submit on
  pass). One slot stays free today.
- 09:42 CET: code dataset live (stamp-1796632866); make_035 first failed on the CFG line (the
  notebook keeps a trailing comment after `json.loads(...)`; pattern fixed), four kernels derived
  (035a alternate; 035b db_full + model_rerank_top 96; 035c rank-2 z ≥ 6; 035d both), all with
  the fast-commit patch; ship scripts started 09:42 (build/launch_035_ship.sh).
- 09:58 CET: commit runs 035a / 035c / 035d COMPLETE (12 stand-in molecules, 32–37 s/molecule,
  0 errors, markers present) and **submitted**: 035a ref 59484990, 035d ref 59485000, 035c ref
  59485013. **035b ERROR** at 09:52: `model_rerank_top` was popped after `BaselineConfig(**cfg)`
  (same mistake as `perturb` on 6 Dec; the cfg must be drained of pipeline-level keys before the
  dataclasses consume it) → popped next to `rerank_top_k`; code re-push and v2 next. 2 slots left
  today (one for 035b, one free).
- 10:17 CET: 035b v2 (code stamp-1796634056) commit run COMPLETE: db_full as the main window,
  rerank depth 96, 48.3 s/molecule on the stand-in (≈ 5.5 h hidden run), 0 errors; **submitted**
  ref 59485781. Four probes in; 1 slot left today.
- 10:31 CET: attempt 5 launched as **Dcut-d2_np8_out** (build/run_peakatom_Dcut_d2_np8_out.sh):
  fine-tune of d2_np8 (8k steps, its recipe) with window negatives *outside* the inference pool
  drawn 8× as often (`--neg-pool-bias 0.125` on db_np), i.e. trained to reject the pool's
  complement. Negatives come from the 2.84M DB, not the 90M tier (the sampler needs an
  uncompressed fingerprint array; 90M would be 23 GB): a first step toward the out-of-pool route.
  First attempt found no GPU in stock; the script retries every 5 min (12 tries).
- 10:50 CET: Dcut-d2_np8_out launcher stopped: RunPod credits are empty (user), which likely
  explains the "no instances available" errors. Script kept (build/run_peakatom_Dcut_d2_np8_out.sh);
  relaunch once credits are topped up.
- 10:55 CET: **Dcut-d2_np8_out dropped** (user: "this penalizing out-of-pool thing is a bit like a
  prior"). Correct, and worse: training positives are library structures, which nearly all sit in
  the pool, so negatives drawn mostly from outside the pool teach "pool-like = right, other =
  wrong", a learned prior against exactly the out-of-pool answers the route should find. np8 was
  the sound direction (negatives that look like positives force spectral discrimination). A model
  for the out-of-pool route needs out-of-pool-like positives, which the library cannot supply.

### 2026-12-07 — Adduct-shifted library matching (`lib_shift`)

User agreed: lean into recognising compounds from public spectra. Gap found in our matching:
same-polarity references of another adduct were compared by plain cosine (no carrier shift), so
fragments that keep Na+/K+/Cl- never line up. New `LearnedConfig.lib_shift` (cfg `lib_shift`):
`SpectralLibrary.score_structures(..., query_adducts, query_prec, shift=True)` takes the max of
plain cosine and `multi_shift_cosine` over {0} + `carrier_shifts(query, reference)` for
other-adduct references. Unit test (sodiated query vs protonated reference: 0 → > 0.99).
Offline (`scripts/shift_eval.py`, 026r c1 pair cache, 294 queries, query copies and answer
references with cosine ≥ 0.99 dropped; 66k of 146k pairs have differing adducts). Shares 0-1:

| Queries | Variant | top1 ↑ | MRR ↑ | AUC true vs false ↑ | answer ≥ 0.7 ↑ | wrong ≥ 0.7 ↓ |
|---|---|---|---|---|---|---|
| all (294) | cosine | 0.813 | 0.873 | 0.759 | 0.520 | 0.276 |
| all | shifted | 0.813 | 0.878 | 0.772 | 0.537 | 0.286 |
| other adduct (147) | cosine | 0.782 | 0.845 | 0.747 | 0.517 | 0.245 |
| other adduct | shifted | 0.782 | 0.855 | 0.770 | 0.551 | 0.265 |
| all negative (46) | both | 0.808 | 0.887 | 0.80 | 0.391 | 0.261 |

Reading: a real but small effect on the library side (true hits +0.017 vs false hits +0.010
overall; AUC +0.013), none in negative mode (negative carriers are all H-, so the shift set is
{0} except for Cl-). It does not touch the negative-mode gap. Expected LB effect ≤ +0.005:
not worth a slot alone; bundle it with the best 035 rule.
- Sub-threshold library evidence (user: "should the best library match not automatically get a
  slot?"). Code check: in the shipped stack a library score below the 0.7 hit threshold is used
  for nothing (no window term, no slot); a library structure outside the pool then never reaches
  the list. Replay "no hit and best library match ≥ floor → it takes slot 2": 026r c1 cache, the
  97 no-hit queries: 0.450 → 0.483 (floor 0.4–0.5; the best sub-threshold match is the answer in
  53–66 % of them), i.e. ≈ +0.010 on all c1 queries; np-h c2 (answer has no references, the
  library leader is always wrong): 0.494 → 0.486–0.488 (fires on 20–29 %). At a 30–40 % class-1
  share the net is ≈ 0. Not shipped alone; the same trade-off as the hit threshold.

### 2026-12-07 — 036a: analog ranker with the hits rule kept, as a production candidate

The public stack's class-1 edge over ours (np-h c1 0.732 vs 0.669) is isomer ordering by analog
evidence, not better spectrum matching (29 Nov diagnostic). Our test of that idea, 029c (LB 0.324,
−0.044 vs 026r), changed two things: the analog ranker AND dropping the hits-first rule (replays:
the rule is worth 0.05–0.13 on class 1). The analog ranker alone never had a clean LB test.
New `LearnedConfig.arank_hits` keeps the rule under the ranker. First built on 029c's base (026r);
stopped at the user's objection ("another diagnostics run instead of a production run") and
rebuilt on 033a: **036a = 033a + analog ranker (window order, hits kept) + lib_shift**
(build/cfg_036a.json, build/ship_036a.sh; local smoke, models dataset with analog_rank_v1, commit
run; submission on the user's OK). Risk: analog_rank_v1 was trained on 026r-era score features
(Dcut, not Dcut-d2_np8).
- 12:20 CET: 036a local smoke died after loading (4.4/4.6 GB: analog index + models exceed the container's free RAM); smoke skipped, the Kaggle commit run (12 molecules) is the check.
- 13:36 CET: 036a commit run COMPLETE (36 s/molecule, 0 errors, arank_hits / lib_shift active, tier 2 loaded); ready to submit, held for the user's OK.
- 16:16 CET: 036a submitted (ref 59498859, user OK). All 5 of today's slots used.

## 2026-12-07 — 035a–d scored (public LB MRR@25, higher is better; base 033a 0.382, SE ≈ 0.035)

| Probe | Change vs 033a | Shrunk prediction | Public LB | Δ |
|---|---|---|---|---|
| 035a | alternation (window leader at slot 2 under a library hit) | 0.38–0.40 | 0.380 | −0.002 |
| 035b | 029a engine, 90M PubChem as the single window (rerank 96, no tier 2) | 0.34–0.41 | 0.238 | −0.144 |
| 035c | confident tier-2 leader at slot 2 (z ≥ 6, no hit) | 0.37–0.39 | 0.383 | +0.001 |
| 035d | 035a + 035c | 0.37–0.41 | 0.381 | −0.001 |

- Slot-allocation rules at slot 2 are LB-neutral: they move single molecules, below one rank-1 hit (0.008).
- 035b: the full-PubChem window collapses (−0.144). A larger pool drowns the answer; the
  documented-subset window is load-bearing. Confirms "huge candidate pools hurt" (user).
- 036a pending.

## 2026-12-07 — 036a scored: 0.338 (public LB MRR@25, higher is better; 033a 0.382)

- 036a = 033a + analog ranker ordering the window (hits rule kept) + adduct-shifted library matching: −0.044.
- 029c (analog ranker, hits rule dropped) was 0.324. With the hits rule kept it still loses, so
  the learned analog ranker itself hurts on the hidden test; the confound is ruled out.
- lib_shift is bundled in; offline it moved only ~0.005 on c1, so it is unlikely to explain −0.044.
  Drop analog_rank_v1 from both finals.

## 2026-12-08 — Sub-threshold library leader gated by model agreement (scripts/subthr_agree_eval.py)

User: correct library matches are often top-ranked but below 0.7. Replay on rk_026r (026r windows
top 64, query copies removed; c1 / c2 = answer's spectra removed / c2-far = relatives' too), only
no-hit queries touched. Holdouts (386 queries), MRR@25 (higher better), Δ vs 026r base:

| Rule | c1 | c2 | c2-far | Δ mix 15 % c1 (c2-far / c2) | Δ mix 40 % c1 |
|---|---|---|---|---|---|
| base (hits ≥ 0.7 first) | 0.733 | 0.553 | 0.576 | – | – |
| leader at slot 2 (L ≥ 0.5) | 0.720 | 0.552 | 0.576 | −0.002 / −0.003 | −0.005 / −0.006 |
| leader at slot 1 if model rank ≤ 3 (L ≥ 0.5) | 0.743 | 0.542 | 0.566 | −0.007 / −0.008 | −0.002 / −0.002 |
| same, model rank ≤ 2 (L ≥ 0.6) | 0.736 | 0.552 | 0.575 | −0.001 / −0.001 | +0.001 / +0.001 |
| + margin to 2nd structure ≥ 0.1 (k 3, L ≥ 0.4) | 0.742 | 0.543 | 0.568 | −0.005 / −0.007 | −0.001 / −0.002 |
| + ≥ 10 references (k 3, L ≥ 0.4) | 0.745 | 0.545 | 0.570 | −0.004 / −0.005 | +0.001 / 0.000 |

- No variant is positive at a realistic class-1 share; the best are ±0.001. Model agreement does not
  separate answer from cousin: when the answer has no spectra, the model also ranks the wrong
  library leader in its top 3 in 5–14 % of queries (it likes the same close relatives).
- c1 gains are small (+0.01 at most) because in no-hit c1 queries the answer usually already sits at
  rank 1, or the sub-threshold leader is a relative too. Line closed; no slot.

## 2026-12-08 — SheetNet (answer-sheet model): continued in EXPERIMENTS-g2.md

From 8 Dec the second-generation work (spectrum difference matrix in, molecule answer sheet
out; casmi/sheets.py, casmi/models/sheetnet*.py) is logged in `EXPERIMENTS-g2.md`.
