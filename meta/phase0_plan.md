# Phase 0: Implementation plan (setup)

Target window: 14–16 Nov 2026. Source of scope: `AGENTS.md` §4, Phase 0.

**Exit criteria (from AGENTS.md):**
- **(a)** We compute the theoretical ion m/z from each molecule's structure and adduct, then
  recompute the ppm error against the observed `precursor_mz`. The result matches train
  `precursor_error_ppm` to within rounding on a random 10k sample.
- **(b)** `casmi/metric.py` gives the same scores as the official metric notebook on synthetic
  submissions.

## 0. Starting point (checked 2026-11-14)

| Item | State |
|---|---|
| Repo | `AGENTS.md` + `CLAUDE.md` + `.devcontainer/` only; not a git repo |
| Python | 3.12.13 (devcontainer `python:3.12`) |
| Installed packages | none relevant (no rdkit, pandas, pyarrow, kaggle, pytest) |
| RDKit 2026.03.3 | available on PyPI as `rdkit==2026.3.3` |
| Kaggle credentials | none (`~/.kaggle/kaggle.json` missing) |
| Docker / GPU in container | neither; can't run the Kaggle image from inside the devcontainer |

## 1. Human-only tasks (owner: user / team)

These block downloads and submissions. An agent can't do them.

1. Accept the competition rules on Kaggle (required before the data download works).
2. Form the team (≤ 5, all registered) before many submissions are made, because of the merger cap.
3. Create a Kaggle API token. Place it at `~/.kaggle/kaggle.json` (chmod 600) or export
   `KAGGLE_USERNAME` / `KAGGLE_KEY`. **Don't commit it.**
4. Confirm the dates on the Timeline tab. Paste the Overview, Evaluation and Rules text (or save it
   to `meta/competition_notes.md`, which is gitignored if it quotes competition material), so we
   can check AGENTS.md against it.
5. Find the **official metric notebook** link on the Evaluation tab. We need its exact code for
   exit criterion (b).

## 2. Repo scaffolding

1. `git init`, default branch `main`; Phase 0 work goes on branch `phase-0-setup`.
2. `.gitignore`: `data/`, `artifacts/`, `.venv/`, `__pycache__/`, `*.parquet`, `*.csv` (except
   `tests/fixtures/*.csv` if we need them), `.ipynb_checkpoints/`, `kaggle.json`.
3. `pyproject.toml` (setuptools or hatchling, package `casmi`):
   - runtime deps: `rdkit==2026.3.3`, `numpy`, `pandas`, `pyarrow`;
   - dev extras: `pytest`, `ruff`, `kaggle`;
   - pin numpy, pandas and pyarrow to the versions in the current Kaggle Python image (see §3);
   - `[tool.ruff]` and `[tool.pytest.ini_options]` (`testpaths = ["tests"]`).
4. Skeleton: `casmi/__init__.py`, `casmi/chem.py`, `casmi/metric.py`, `casmi/io.py` (loader only),
   `scripts/`, `tests/`, `EXPERIMENTS.md` (header plus the first entry for Phase 0).
5. Update `CLAUDE.md` with the real commands (`pip install -e '.[dev]'`, `pytest`,
   `pytest tests/test_metric.py::test_x`, `ruff check .`).

## 3. Environment parity with Kaggle

AGENTS.md asks for the dev env to be built from the Kaggle GPU Docker image
(`gcr.io/kaggle-gpu-images/python`). That image is very large (tens of GB), and the current
devcontainer can't run Docker inside it. **Decision needed. Recommendation: option B now, option A
later.**

- **A. Devcontainer on the Kaggle image.** Point `.devcontainer/devcontainer.json` at
  `gcr.io/kaggle-gpu-images/python:<tag>` and `pip install rdkit==2026.3.3` on top. This gives
  exact parity but means a slow rebuild and a lot of disk.
- **B. Pinned venv mirroring Kaggle.** Keep `python:3.12`. Pin the versions that matter (python
  minor, numpy, pandas, pyarrow, torch later) to the Kaggle image's versions, read from a one-off
  Kaggle notebook that prints `pip freeze`. Save that output as `meta/kaggle_image_freeze.txt`.

Either way, also check whether the Kaggle image ships RDKit. If it doesn't, or ships another
version, the inference notebook must install `rdkit==2026.3.3` **offline** from a wheel attached as
a Kaggle Dataset. Record the wheel filename (cp version / manylinux tag must match the Kaggle
Python). Actually building the wheel dataset belongs to Phase 3. Phase 0 only confirms the tag.

## 4. Data download

```bash
kaggle competitions files enveda-CASMI26-molecule-id-mass-spectra
kaggle competitions download -c enveda-CASMI26-molecule-id-mass-spectra -p data/raw
unzip -q data/raw/*.zip -d data/raw
```

Then write a short schema dump (column names, dtypes, row counts, adduct value counts per file) to
`meta/data_schema.md`. It contains only schema and counts, no rows. Phases 0 and 1 code is written
against this. The column names used below (`precursor_mz`, `adduct`, `precursor_error_ppm`,
`smiles`, `ingest_lib`, `collision_energy_ev`) come from AGENTS.md and **must be confirmed** here.

## 5. `casmi/chem.py`

Constants (CODATA / IUPAC monoisotopic):
`PROTON = 1.007276467`, `ELECTRON = 0.000548580`, plus element masses via RDKit.

```python
ADDUCTS: dict[str, AdductSpec]          # name -> (mass_offset, charge, n_M=1)
def ion_mz(neutral_mass, adduct) -> float           # M + offset (z = 1)
def neutral_mass(precursor_mz, adduct) -> float     # inverse
def ppm_error(observed, theoretical) -> float       # (obs - theo) / theo * 1e6
def monoisotopic_mass(smiles_or_mol) -> float       # Descriptors.ExactMolWt on neutral parent
def formula(smiles_or_mol) -> str                   # rdMolDescriptors.CalcMolFormula
def inchikey14(smiles) -> str | None                # see metric section; single shared impl
```

Notes:
- I checked the ten offsets in AGENTS.md by hand against element masses ± electron. All of them
  agree to ≤ 3e-6 Da, for example `[M-H2O+H]+ = −18.010565 + 1.007276 = −17.003289` and
  `[M+Cl]- = 34.968853 + 0.000549 = 34.969402`. Still, derive them in code from element masses
  rather than hard-coding literals, and unit-test them against the AGENTS.md table.
- Adduct strings: normalise the spelling variants that appear in the data (e.g. `[M+H]+` vs
  `M+H`, `[M+FA-H]-` / `[M+HCOO]-` for `[M+CH2O2-H]-`). Build the alias map from
  `meta/data_schema.md`. Unknown adducts raise; they never silently map.
- For charged or salt SMILES in train, the neutral mass needs a defined policy: use the largest
  fragment, neutralised. Find out which convention reproduces `precursor_error_ppm`.

### Exit check (a): `scripts/check_adducts.py`

1. Sample 10k train rows (`seed=0`), restricted to the 10 test adducts.
2. `theo = ion_mz(monoisotopic_mass(smiles), adduct)` and `ppm = ppm_error(precursor_mz, theo)`.
3. Report |ppm − precursor_error_ppm|: median, p99, max, and the fraction ≤ rounding tolerance
   (tolerance is set by the number of decimals stored in the column). Break it down per adduct
   and per `ingest_lib`.
4. Pass when ≥ 99.9 % of rows are within tolerance, and every outlier group has an explanation
   (e.g. a different sign convention, or theo vs neutral denominator). If one adduct is off by a
   constant, its offset or electron handling is wrong. Fix it and don't loosen the tolerance.

Results go into `EXPERIMENTS.md`.

## 6. `casmi/metric.py`

Reimplement the official notebook **verbatim in behaviour**. Until we have its code, these are
assumptions to verify:

- **Per row:** parse the predicted SMILES (submission column format comes from
  `sample_submission.csv`). Canonicalise each with RDKit
  `rdMolStandardize.TautomerEnumerator().Canonicalize(mol)`, then `Chem.MolToInchiKey(...)[:14]`.
  Do the same for the solution.
- **Reciprocal rank** = 1/rank of the first prediction whose IK14 equals the truth; 0 if it's
  absent from the top 25.
- **Edge cases, decided by the official code, not by us:** invalid SMILES (skipped vs counts as a
  slot), duplicate IK14 among predictions, more than 25 predictions, empty predictions, any
  sanitisation or salt stripping before tautomer canonicalisation, and the averaging unit (per
  molecule vs per row).
- Expose `score(solution_df, submission_df) -> float`, keeping the Kaggle metric signature if the
  notebook uses one, plus `reciprocal_ranks(...) -> pd.Series` for per-class reporting later.
- Add an IK14 cache (`functools.lru_cache` on SMILES) because tautomer canonicalisation is slow.
  Check speed on 25 × 1,500 rows.

### Exit check (b): `tests/test_metric_parity.py`

1. Vendor the official metric code to `tests/official_metric/` (check its license first; if it
   can't be redistributed, keep it under the gitignored `data/` and skip the test when it's
   missing).
2. Generate synthetic submissions from a fixed-seed set of ~200 molecules (from train SMILES):
   - correct at rank k for k ∈ {1, 2, 5, 25}; absent; at rank 26;
   - tautomer of the truth, stereo-isomer of the truth, a different SMILES spelling of the same
     molecule;
   - invalid SMILES, empty string, duplicates, > 25 entries, charged or salt forms.
3. Assert per-row reciprocal ranks and the overall score are equal (exact float match, or
   `abs < 1e-12`) between ours and the official code.
4. Also check the RDKit version at test start: `assert rdkit.__version__ == "2026.03.3"`.

## 7. Tests and tooling

- `tests/test_chem.py` covers offset values, the `ion_mz`/`neutral_mass` round trip, alias
  normalisation, `inchikey14` invariance to tautomers, stereo and SMILES spelling, and `None` for
  invalid input.
- `tests/test_metric.py` covers hand-computed MRR cases. These run without the official code.
- Tests that need `data/` use the `@pytest.mark.data` marker and skip when the data is missing.

## 8. Deliverables checklist

- [x] Rules accepted (solo, no team; deadlines confirmed), Kaggle token in place (user)
- [x] Repo: git, `.gitignore`, `pyproject.toml`, skeleton, `EXPERIMENTS.md`
- [ ] Env decision (A/B) made; `meta/kaggle_image_freeze.txt`; RDKit availability on Kaggle noted
- [x] Data in `data/raw/`; `meta/data_schema.md`
- [x] `casmi/chem.py` + tests
- [x] `scripts/check_adducts.py` passes exit (a); numbers in `EXPERIMENTS.md`
- [x] `casmi/metric.py` + parity test passes exit (b)
- [x] `CLAUDE.md` updated with real commands

## 9. Open questions

1. Env option A or B (§3)?
2. Exact submission format and averaging unit (needs `sample_submission.csv` and the metric
   notebook).
3. Does train carry SMILES for every spectrum, or only InChIKeys (which would affect check (a))?
4. Licence of the official metric notebook: can we vendor it into the MIT repo?
