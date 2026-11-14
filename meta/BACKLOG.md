# Backlog

These are deferred items. Each one needs a go-ahead from the user before work starts, and
changes to the validation splits always need explicit approval (AGENTS.md §5).

## Validation splits

- **Exclude bad-label rows from validation queries.** 6.1% of `nplib_holdout` query spectra
  have stored |precursor_error_ppm| > 100, meaning the precursor doesn't fit the labelled
  structure. Those queries produce spurious misses: some have 0 DB candidates at ±10 ppm. The
  `np_*` and `e180` queries have no such rows.
  - **Fix:** in `casmi/splits.make_splits`, add `& ~junk` to the query candidate mask.
    Structures left with no query stay held out. Relax `test_no_leakage` to allow a few
    structures without a query, and add an assertion that no query row is junk.
  - **Impact:** the `nplib_holdout` queries get regenerated, so the baseline numbers in
    EXPERIMENTS.md need re-running.
  - Status: deferred by the user, 2026-11-14.

## Candidate DB

- **Second-tier PubChem: compounds with ≥ 2 filtered synonyms** (about 18.5M CIDs before the
  mass/element filter, roughly 15M after), on top of the current literature + COCONUT + train
  DB of 2.84M.
  - **Coverage, external sources only:**

    | split | current DB | with the tier |
    |---|---:|---:|
    | nplib | 53.1% | 61.7% |
    | np_holdout | 95.6% | 97.0% |
    | e180 | 2.4% | 68.8% |

    Other options: ≥ 1 synonym (63.5M CIDs) gives nplib 76.4%, and full PubChem gives 80.4%.
  - **Cost:** about 6× more candidates per query, which makes ranking harder. Whether it pays
    off is an empirical question, best answered once a learned ranker exists (Phase 4).
  - **Inputs already on disk:** `artifacts/pubchem/syn_cids.parquet` (cid, n_syn) and
    `artifacts/pubchem/val_ik14_cids.parquet`. `scripts/build_db.py` only needs a second
    keep-list.
  - Status: deferred by the user, 2026-11-14.

## Environment

- Capture the Kaggle image's `pip freeze` into `meta/kaggle_image_freeze.txt`, then pin
  numpy, pandas and pyarrow (and torch later) in `pyproject.toml`. Needed by Phase 3 packaging
  at the latest.
