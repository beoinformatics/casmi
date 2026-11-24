# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

@AGENTS.md

`AGENTS.md` (imported above) is the source of truth for this project: the problem, hard constraints,
target layout, phase plan, and working rules. Read it before you start any task. This file only adds
notes about the repository's current state and how the pieces of the plan connect.

## Competition

- Homepage: https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/overview
  (tabs: `/data`, `/rules`, `/leaderboard`; the timeline is on the overview page).
- The page is rendered client-side, so WebFetch returns only the title. For authoritative details
  (deadlines, rules, the data file list), ask the user to paste the text, or use the Kaggle CLI
  (`kaggle competitions files enveda-CASMI26-molecule-id-mass-spectra`,
  `kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/`). If anything
  on the site conflicts with AGENTS.md, the site wins. Flag the conflict to the user.

- Deadlines confirmed by the user (2026-11-14): entry/merger **7 Dec 2026**, final submission
  **14 Dec 2026**. Solo entry (no team).

## Commands

Work directly in the devcontainer's Python. Don't create a venv.

```bash
pip install -e '.[dev]'                     # once; rdkit pinned to 2026.3.3
pytest                                      # all tests (data-dependent ones skip if data/ is missing)
pytest tests/test_metric.py::test_missing_molecule_scores_zero   # a single test
pytest -m "not data"                        # skip tests that need data/raw or the official metric
ruff check . && ruff format .
python scripts/check_adducts.py --n 10000   # Phase 0 exit (a)
python scripts/build_ik14.py                 # metric IK14 for all train SMILES -> artifacts/ (~15 min)
python scripts/make_splits.py                # validation splits -> artifacts/splits/ (~2 min)
python scripts/evaluate.py --predictor mass_popularity   # MRR@25 per split x class (~8 min)
python scripts/build_library.py              # preprocessed peak index -> artifacts/library/ (~8 min)
python scripts/build_db.py                   # candidate DB -> artifacts/db/candidates.parquet (~6 min)
python scripts/check_db.py --ppm 5 10        # Phase 2 exit check: recall, candidate counts, lookup time
```

- Kaggle auth: `~/.kaggle/access_token` (the raw token, nothing else). Data lives in `data/raw/`
  (`train.parquet` 3 GB / 2.54M spectra, `test.parquet`, `sample_submission.csv`). The schema is
  in `meta/data_schema.md`. Read `train.parquet` with only the columns you need
  (`pq.read_table(..., columns=[...])`), because the peak lists are large and the container has
  about 11 GB of RAM.
- The official metric is `metric/casmi-mean-reciprocal-rank`. Pull it with
  `kaggle kernels pull metric/casmi-mean-reciprocal-rank -p data/external/official_metric`; it
  isn't vendored. `tests/test_metric_parity.py` runs it against `casmi/metric.py`.

## Shell rules (enforced by a hook)

- **Never `pkill` (any form), `pgrep -f` / `pgrep --full`, or `killall`.** Pattern kills match the
  command line of the shell that runs them whenever that command line also names the target (it
  nearly always does), so they kill their own shell (exit 144, nothing after them runs) or the
  wrong process. This happened half a dozen times a day (user, 2026-11-24).
  `.claude/hooks/block_pkill.sh` (PreToolUse, Bash) refuses such commands.
- Kill by pid instead. Long-running jobs write a pid file (`echo $! > build/X.pid`), and you kill
  them with `kill $(cat build/X.pid)`. Otherwise list pids with
  `ps -eo pid,args | grep "[p]attern" | awk '{print $1}'` in a command that does not also contain the
  plain pattern, and kill those pids. The same applies inside `ssh` commands to pods.

## Validation (Phase 1)

- Splits live in `casmi/splits.py`, approved 2026-11-14. **Ask before changing them.**
  - `np_tune` / `np_holdout`: 125 + 125 `enveda-np-examples` structures.
  - `e180_holdout`: 1,000 random `enveda-180` structures (instrument match).
  - `nplib_holdout`: 1,000 natural-product-like structures from non-timsTOF libraries
    (chemistry match).
- **Two decision splits** (AGENTS.md status note, 2026-11-15): judge model/spectral changes on
  `nplib_holdout` and prior/documentation changes on `np_holdout`; ship only what holds on both.
  Tune on `np_tune` only; report `c2h` (doc-poor) subsets separately. Evaluate torch models with
  `--workers 1`.
- Class 1 on the np splits is inflated: those compounds have about 220 reference spectra each.
- `enveda-180` is drug-like rather than natural-product-like (median NP-score −1.5), so it's
  chemically off-distribution for the test set.
- New predictors go in `scripts/evaluate.py` `PREDICTORS`. Each implements `prepare(ctx)` and
  `predict(query) -> list[str]`.
- Load peaks for specific rows with `io.read_rows()`. Spectrum preprocessing is
  `io.PreprocessConfig`; log `cfg.hash()` with every experiment.

## Candidate DB (Phase 2)

- Contents: 2.84M structures, built from PubChem compounds with ≥ 1 literature reference
  (2.59M CIDs) ∪ COCONUT ∪ train, deduplicated by *standard* IK14.
- Use `casmi.candidates.db.CandidateDB(...).query(mass, ppm=10)`. Use ±10 ppm, not ±5.
- The user decided not to index all of PubChem, and a larger tier is deferred. Deferred items
  are in `meta/BACKLOG.md`, so check it before proposing related work.
- Raw downloads are in `data/external/{pubchem,coconut}`. Don't join the multi-GB PubChem gz
  files in DuckDB: it runs out of memory. Stream-filter them with pyarrow, as in
  `build_db._filter_gz`. DuckDB 2.0 relations have no `.fetchone()`; use
  `con.execute(...).fetchone()`.

## Decisions

- Strategic decisions and their reasoning are logged in `meta/decisions.md`, newest first.
  Read it before proposing a change of direction, and add an entry for every non-trivial
  decision.

## Submissions

- Every Kaggle submission gets its own page in `meta/submissions/`. Copy `_template.md` to
  `NNN-name.md` before submitting, fill in the LB score and rank afterwards, and update the
  index table in `meta/submissions/README.md`.
- Ask the user before uploading datasets or submitting. Each submission uses 1 of 5 per day.
- Kaggle team name: **emsy** (solo; user bindewald).

## Facts established in Phase 0 (details in EXPERIMENTS.md)

- **InChIKey14:** the metric strips stereo *before* tautomer canonicalisation. Train's
  `inchikey14` column disagrees with this for about 1% of structures, so always recompute it with
  `chem.inchikey14()`. Never use the column for matching or splitting.
- **Metric rules:**
  - An unparsable guess still uses up its rank slot.
  - More than 25 guesses or a duplicate `molecule_id` is an error.
  - A solution may list several accepted SMILES, separated by commas.
- **Train `precursor_error_ppm`:**
  - It ignores the electron mass, which adds about +1.5 ppm.
  - It is signed and electron-correct only for `enveda-np-examples`.
  - It is wrong for `[M+CH2O2-H]-`.
  - Rows with |ppm| above roughly 100 (about 2%) are bad labels.
  - The physically correct error for timsTOF data has a median of about +1.9 ppm. Account for
    this when you set candidate mass windows.
- Adduct offsets are derived in `chem.parse_adduct` by parsing the adduct name. Any bracketed
  adduct in train works this way, including `[2M+Na]+` and `[M+2H]2+`.
- **The local `test.parquet` is a stand-in.** All 1,213 spectra are exact copies of `enveda-180`
  train spectra, and Kaggle swaps in the hidden test at scoring. Use it only to check format and
  runtime; local "accuracy" on it is meaningless, because every molecule gets a cosine-1.0 hit.
- **Public LB = 31 % of the test** (user pasted the LB page, 2026-11-16): ≈ 124 of ~400
  molecules; one rank-1 hit is worth 0.008, and the standard error of a score near 0.25 is
  ≈ 0.035. Differences below ~0.05 between submissions are noise; the final ranking uses the
  other 69 %. Judge changes on validation and design LB probes for effects ≥ 0.1.
- First LB score: **0.175**, against a validation np_holdout blend of 0.530. The validation
  splits are optimistic for the hidden test (see meta/submissions/001-baseline.md).
- The Kaggle image has no RDKit. Attach the public dataset `metric/rdkit-2026-3-3-wheel` and
  install it offline with `pip install --no-deps --no-index --find-links=...`.
- Compute: a budget of about $100, with paid GPUs via RunPod. Avoid token-heavy autonomous agent
  loops, and never send competition data to third-party LLM APIs.

## How the planned pieces connect

- `casmi/chem.py` is the base layer. It holds the adduct → neutral-mass function, formula utils, and
  `inchikey14()`. The metric, the splits, the candidate DB and the pipeline all depend on
  `inchikey14()` for identity, so this function must match the official metric's canonicalisation
  exactly (RDKit 2026.03.3, stereo stripped, then tautomer canonicalisation).
- `casmi/metric.py` and `casmi/splits.py` together make up the validation harness.
  `scripts/evaluate.py` combines them and reports MRR@25 per simulated class (1/2/3) and a blended
  score. Every later phase is judged by this report, and the result goes into `EXPERIMENTS.md`.
- `casmi/pipeline.py` is the only entry point the Kaggle notebook calls. The notebook stays thin
  and has no internet, so everything the pipeline loads (candidate DB, weights, wheels) must come
  from paths that `scripts/package_kaggle.py` can bundle as a Kaggle Dataset.
