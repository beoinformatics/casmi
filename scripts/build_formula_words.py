"""Training data for the formula-word model (meta/plan_formula_words.md, stage 2).

Spectra only: the trainer builds each candidate's vocabulary and annotates the peaks on the
fly (casmi.formula_words, < 1 ms per spectrum), so the vocabulary rules can change without a
rebuild.

Selection: as scripts/build_subform_data.py (training index, structures within 0.70 Tanimoto of
a validation / pool answer excluded, <= --per-struct spectra per structure, seeded), plus the
quality rule of the energy-dependent models (usable, single collision energy: ce_steps <= 1),
test adducts only, formulas within casmi.formula_words.HEAVY + H. Per spectrum: the top
--max-peaks peaks in 50 .. precursor - 0.5 by intensity, with their share of the in-range
intensity (library intensities are sqrt, squared here).

Also writes np_tune.npz: all usable spectra of the np_tune structures (allowed for tuning; never
np_holdout), for the validation-like fidelity check per epoch.

Output: <out>/train_XXXX.npz chunks + np_tune.npz + structures.parquet (struct id, smiles,
formula) + info.json. Resumable (finished chunks are skipped).

    python scripts/build_formula_words.py --out artifacts/formula_words --workers 3
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.candidates.library import SpectralLibrary
from casmi.chem import TEST_ADDUCTS
from casmi.formula import parse_formula
from casmi.formula_words import HEAVY, LOW
from casmi.models.featurize import INSTRUMENTS, instrument_family

ADDUCT_CODE = {a: i for i, a in enumerate(TEST_ADDUCTS)}
_G: dict = {}


def encode(rows: np.ndarray, max_peaks: int) -> dict:
    lib, meta = _G["lib"], _G["meta"]
    n = len(rows)
    mz = np.zeros((n, max_peaks), np.float32)
    share = np.zeros((n, max_peaks), np.float32)
    npk = np.zeros(n, np.int16)
    for i, r in enumerate(rows):
        m_, i_ = lib.spectrum(int(r))
        m_, w = np.asarray(m_, np.float64), np.asarray(i_, np.float64) ** 2
        ok = (m_ >= LOW) & (m_ < meta["precursor_mz"][r] - 0.5) & (w > 0)
        m_, w = m_[ok], w[ok]
        if not len(m_):
            continue
        w = w / w.sum()
        top = np.argsort(-w, kind="stable")[:max_peaks]
        mz[i, : len(top)], share[i, : len(top)], npk[i] = m_[top], w[top], len(top)
    return {
        "row": rows.astype(np.int64),
        "mz": mz,
        "share": share,
        "n_peaks": npk,
        "struct": _G["struct_of"][rows],
        "adduct": np.array([ADDUCT_CODE[meta["adduct"][r]] for r in rows], np.int8),
        "prec": meta["precursor_mz"][rows].astype(np.float64),
        "ce": _G["ce"][rows].astype(np.float32),
        "instrument": _G["inst"][rows],
        "positive": (meta["ionization_mode"][rows] == "positive"),
    }


def build_chunk(args):
    k, rows, out, max_peaks = args
    path = Path(out) / f"train_{k:04d}.npz"
    if path.exists():
        return k, 0
    d = encode(rows, max_peaks)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **d)
    tmp.rename(path)
    return k, len(rows)


def usable_formula(f) -> bool:
    if not isinstance(f, str):
        return False
    try:
        return set(parse_formula(f)) <= set(HEAVY) | {"H"}
    except ValueError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-spectra", type=int, default=750_000)
    ap.add_argument("--per-struct", type=int, default=3)
    ap.add_argument("--max-peaks", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=25_000)
    ap.add_argument("--exclude-val-sim", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts/formula_words")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cols = ["normalized_smiles", "adduct", "precursor_mz", "ionization_mode", "formula"]
    rc = pd.read_parquet("artifacts/rows_cache.parquet", columns=cols)
    q = pd.read_parquet("artifacts/spectrum_quality.parquet")
    good_row = (
        q.usable.to_numpy() & (q.ce_steps.to_numpy() <= 1) & rc.adduct.isin(TEST_ADDUCTS).to_numpy()
    )
    formula_ok = {f: usable_formula(f) for f in rc.formula.unique()}
    good_row &= rc.formula.map(formula_ok).fillna(False).to_numpy(bool)
    ci = pd.read_parquet("artifacts/ce_inst_cache.parquet")
    fam = {v: instrument_family(v) for v in ci.instrument.astype(object).unique()}
    inst_codes = {f: i for i, f in enumerate(INSTRUMENTS)}
    ci["instrument"] = ci.instrument.astype(object).map(fam).map(inst_codes)

    z = np.load("artifacts/train/index.npz")
    rows, struct = z["rows"], z["struct"]
    sm = pd.read_parquet("artifacts/train/struct_meta_pool.parquet").set_index("db_row")
    near = sm.max_tan_val.reindex(struct).to_numpy(float) >= a.exclude_val_sim
    keep = ~np.nan_to_num(near, nan=False).astype(bool) & good_row[rows]
    rows, struct = rows[keep], struct[keep]
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(rows))
    rows, struct = rows[perm], struct[perm]
    # different energies first (v2, breakdown curves): rank each spectrum within its
    # (structure, rounded CE) group, so the first picks per structure cover distinct energies
    ce_r = np.nan_to_num(np.round(ci.ce.to_numpy(float)[rows]), nan=-1)
    dup = pd.DataFrame({"s": struct, "e": ce_r}).groupby(["s", "e"]).cumcount().to_numpy()
    order = np.argsort(dup, kind="stable")
    rows, struct = rows[order], struct[order]
    pick = pd.Series(np.arange(len(rows))).groupby(struct).head(a.per_struct).to_numpy()
    pick = np.sort(pick[: a.max_spectra])
    rows, struct = rows[pick], struct[pick]

    # np_tune: all usable spectra of its structures (library ik14 is the metric IK14)
    lib = SpectralLibrary("artifacts/library")
    tune_ik = set(
        pd.read_parquet("artifacts/splits/structures.parquet").query("split == 'np_tune'").ik14
    )
    tune_rows = np.flatnonzero(lib.meta.ik14.isin(tune_ik).to_numpy() & good_row)
    ik_codes = {ik: i for i, ik in enumerate(sorted(tune_ik))}

    n_rows = len(rc)
    struct_of = np.full(n_rows, -1, np.int64)
    struct_of[rows] = struct
    struct_of[tune_rows] = -2 - lib.meta.ik14.iloc[tune_rows].map(ik_codes).to_numpy()
    _G.update(
        lib=lib,
        meta={
            "adduct": rc.adduct.to_numpy(),
            "precursor_mz": rc.precursor_mz.to_numpy(),
            "ionization_mode": rc.ionization_mode.to_numpy(),
        },
        struct_of=struct_of,
        ce=ci.ce.to_numpy(np.float32),
        inst=ci.instrument.to_numpy(np.int8),
    )
    # structure table: training structs (db rows) and np_tune structs (negative ids)
    first = pd.Series(rows).groupby(struct).first()
    st = pd.DataFrame(
        {
            "struct": first.index.to_numpy(),
            "smiles": rc.normalized_smiles.to_numpy()[first.to_numpy()],
            "formula": rc.formula.to_numpy()[first.to_numpy()],
        }
    )
    tf = pd.Series(tune_rows).groupby(struct_of[tune_rows]).first()
    st = pd.concat(
        [
            st,
            pd.DataFrame(
                {
                    "struct": tf.index.to_numpy(),
                    "smiles": rc.normalized_smiles.to_numpy()[tf.to_numpy()],
                    "formula": rc.formula.to_numpy()[tf.to_numpy()],
                }
            ),
        ]
    )
    st.to_parquet(out / "structures.parquet", index=False)
    del rc, q
    chunks = [rows[i : i + a.chunk] for i in range(0, len(rows), a.chunk)]
    (out / "info.json").write_text(
        json.dumps(
            {
                **vars(a),
                "n_spectra": int(len(rows)),
                "n_struct": int(len(np.unique(struct))),
                "n_chunks": len(chunks),
                "np_tune_spectra": int(len(tune_rows)),
                "np_tune_struct": int(len(np.unique(struct_of[tune_rows]))),
                "adducts": list(TEST_ADDUCTS),
                "instruments": list(inst_codes),
            },
            indent=1,
        )
    )
    print(
        f"{len(rows):,} spectra of {len(np.unique(struct)):,} structures, {len(chunks)} chunks; "
        f"np_tune {len(tune_rows):,} spectra ({time.time() - t0:.0f}s)",
        flush=True,
    )
    if not (out / "np_tune.npz").exists():
        np.savez(out / "np_tune.npz", **encode(tune_rows, a.max_peaks))
    jobs = [(k, c, str(out), a.max_peaks) for k, c in enumerate(chunks)]
    with Pool(a.workers) as pool:
        for done, (k, n) in enumerate(pool.imap_unordered(build_chunk, jobs), 1):
            print(f"chunk {k} ({n:,}) {done}/{len(chunks)} {time.time() - t0:.0f}s", flush=True)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
