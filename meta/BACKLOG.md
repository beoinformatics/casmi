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

## Fusion reranker (Phase 5)

- `scripts/build_fusion_data.py` died silently three times on 2026-11-15 (no traceback, exit 0
  through the grep pipe): once at query 400 under memory pressure, twice right after loading with
  the current feature set (fragmentation features added). Reproduce with
  `python -X faulthandler ... --splits np_tune --conditions c1 --n 30` once the machine is idle;
  suspect a native crash in the fragmenter / formula scorer on one query. Chunked saves are in.

- **Done 2026-11-20 (pipeline.fill_nearest, caffeine last resort, strict raises → warnings).** Crash-proof list filling (2026-11-20, after 018): strict mode still raises when a molecule
  has no candidate at 100 ppm even in the full DB, or > 2 % of lists are short, and any
  per-molecule exception in the ranker kills the run. Next version: per-molecule try/except,
  fill remaining slots from the nearest masses in the full DB (any distance), last resort "C";
  downgrade the strict raises to warnings (the 013 tripwire has served its purpose).

## Kaggle probe queue (user, 2026-11-25)

Priority for the daily slots: **(1) new concepts, (2) new fine-tunes, (3) re-weightings of
model combinations** — tier 3 only when slots are left in the second half of the day. Each
probe is one change vs the current best (026c, LB 0.351) and gets its page with a prediction
before submitting; each needs the user's OK.

- **Tier 1, new concepts (not built yet):** ICEBERG fusion (z-sum with LP on the top 64; own
  runner from ms-pred + official MassSpecGym weights); router class 1/2/3 with memorizer +
  generalizer LP; class-3 coverage prior; soft-graph cut-cost energy as a score term.
- **Tier 2, new fine-tunes:** LP fine-tuned on 122k molecules (`fragcurvecomb_ftmore`,
  training 2026-11-25); FW v2 final (026d, submitted 2026-11-25); Dcut in place of D
  (`build/cfg_026f.json` to write: model `models/peakatom_Dcut`, needs it in the models dataset).
- **Tier 3, weightings:** FW weight 2 (`physics2_weight` 2.0).

## Queued after 031d + GLACIER diagnostic (user, 2026-12-02)

1. ~~**GLACIER fine-tune**~~ **dropped 2 Dec:** diagnostic found no timsTOF gap (EXPERIMENTS 2 Dec). Was: only if the diagnostic (`scripts/glacier_diag.py`, notebook
   `bindewald/casmi26-gldiag-run`) shows timsTOF clearly worse than Orbitrap/QTOF on unseen
   structures; zero-training probe if the Orbitrap token scores better on timsTOF.
2. **Bond-centred encoder (D-MPNN / Chemprop-style) for Learned Physics** (user OK 2026-12-02):
   directed-bond messages instead of atom messages, since fragmentation is bond breaking. Same
   protocol as G0/G1 (30 Nov): w256 epoch 9 warm start where shapes allow, same data and seed,
   3 epochs, RTX PRO 4500 (~$2). Keep only if held-out curve cross-entropy (lower better) beats G0
   (2.6866) by more than the per-adduct spread; otherwise kill. Reaches the LB through Learned
   Physics, so mainly for the own-pipeline final. Not tried yet: GINE/PNA (incremental), GraphGPS
   (= G1, tied), 3D/equivariant (conformers for every candidate: too slow).
