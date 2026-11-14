# Data schema (competition files, downloaded 2026-11-14)

Only schema and aggregate counts are recorded here, no rows. The data itself stays in
`data/raw/` (gitignored, CC BY-NC 4.0).

Files: `train.parquet` (3.0 GB, 2,539,608 spectra, 21 row groups), `test.parquet` (4.8 MB,
1,213 spectra), `sample_submission.csv` (400 rows).

## train.parquet

| column | type | note |
|---|---|---|
| ingest_lib | string | 11 source libraries (table below) |
| normalized_smiles | string | label structure |
| inchikey | string | full InChIKey |
| inchikey14 | string | 275,810 unique |
| molecular_formula | string | |
| ionization_mode | string | positive 1.90M / negative 0.64M |
| instrument_type | string | free text, not normalised (`QTOF`/`qTof`/`qtof`, `Orbitrap`/`orbitrap`, …) |
| adduct | string | normalised, 121 distinct values |
| adduct_orig | string | raw spelling from the source |
| precursor_mz | double | |
| precursor_error_ppm | double | 4,286 NaN; median 1.51, IQR 0.78–2.35, min −21, max 4.7e8 (garbage rows exist) |
| ms2_mzs | list<double> | |
| ms2_normalized_intensities | list<double> | |
| num_peaks | int64 | |
| base_peak_intensity | double | |
| collision_energy_ev | list<double> | list, so there can be several energies per spectrum |
| collision_energy_orig | string | |
| collision_energy_orig_units | string | eV 1.37M, NCE 0.79M, unknown 0.33M, V 57k |

The `precursor_error_ppm` distribution is mostly positive, so its sign convention and denominator
need to be checked in exit check (a).

### Per library

| ingest_lib | spectra | unique IK14 | median peaks | median abs(ppm) |
|---|---:|---:|---:|---:|
| enveda-180 | 1,153,785 | 182,941 | 138 | 0.98 |
| pluskal_ms2 | 527,581 | 46,821 | 21 | 1.66 |
| riken | 347,171 | 15,892 | 9 | 3.75 |
| gnps | 220,849 | 45,750 | 46 | 1.67 |
| massbank | 101,727 | 9,180 | 11 | 1.95 |
| mona | 92,416 | 11,681 | 57 | 1.80 |
| spectraverse | 50,933 | 9,631 | 47 | 0.65 |
| msdial | 40,765 | 9,127 | 11 | 1.47 |
| drug_plus | 2,545 | 2,539 | 108 | 1.73 |
| enveda-np-examples | 1,184 | 250 | 141.5 | 1.65 |
| masaryk | 652 | 416 | 9 | 1.48 |

There are 1.15M timsTOF spectra, nearly all from enveda-180.

### Top adducts in train

| adduct | spectra |
|---|---:|
| `[M+H]+` | 1,324,585 |
| `[M-H]-` | 465,688 |
| `[2M+Na]+` | 190,033 |
| `[M+Na]+` | 178,092 |
| `[2M+H]+` | 92,041 |
| `[M+CH2O2-H]-` | 83,188 |
| `[2M-H]-` | 56,172 |
| `[M+NH4]+` | 53,452 |
| `[M+Cl]-` | 27,511 |
| `[M-H2O+H]+` | 21,682 |
| `[M+K]+` | 18,955 |
| `[M-2H2O+H]+` | 3,439 |
| `[M-H2O-H]-` | 285 |

All 10 test adducts listed in AGENTS.md appear with exactly the spelling AGENTS.md uses.

## test.parquet

Columns: `molecule_id`, `spectrum_id`, `ms2_mzs`, `ms2_normalized_intensities`,
`base_peak_intensity`, `adduct`, `ionization_mode`, `instrument_type`, `precursor_mz`,
`collision_energy_orig`, `collision_energy_ev` (list), `collision_energy_orig_units`.
It has no `num_peaks`, `adduct_orig` or `ingest_lib`.

- 1,213 spectra and 400 molecules; spectra per molecule: median 3, range 1–9.
- All spectra are timsTOF with energies in eV; 987 positive and 226 negative.
- Adducts: `[M+H]+` 959, `[M-H]-` 193, `[M+CH2O2-H]-` 31, `[M+Na]+` 22, `[M+NH4]+` 4,
  `[M+K]+` 2, `[M+Cl]-` 2. Only 7 of the 10 adducts appear.
- `precursor_mz` ranges from 245.09 to 460.16 (median 329.2).

**The local test file doesn't match the AGENTS.md description** (~1,500 spectra, mass 157–1,159 Da,
10 adducts). It's most likely a public subset or stand-in, with the full hidden test swapped in
when the notebook is rescored. Don't tune any priors (mass, adduct mix) to this file.

## sample_submission.csv

Columns: `molecule_id,smiles`. There's one row per test molecule (400), and `smiles` holds up to
25 SMILES joined by `;` (the sample repeats `CCO`, some rows have fewer than 25).
