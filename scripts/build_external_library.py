"""External spectral libraries (MassBank MSP, GNPS MGF) -> a second library index.

    python scripts/build_external_library.py \
        --msp data/external/speclibs/massbank/MassBank_NISTformat.msp:massbank2026 \
        --mgf data/external/speclibs/gnps/ALL_GNPS_NO_PROPOGATED.mgf:gnps2026 \
        --out artifacts/library_ext

Output has the layout of `artifacts/library` (scripts/build_library.py) so that
`casmi.candidates.library.SpectralLibrary` can load or concatenate it: peaks.npz (CSR peak
arrays), meta.parquet (one row per spectrum: ik14, mass, adduct, ionization_mode,
precursor_mz, ingest_lib, start, n, plus instrument, ce_ev, quality, spec_id, in_train, ppm),
structures.parquet (ik14, smiles, std_ik14), config.json (the preprocessing config, copied from
the train library so query and reference preprocessing match).

Structures are reduced to the largest fragment and neutralised before `chem.inchikey14`; the
adduct is taken from the record where it parses and agrees with the precursor m/z, otherwise
inferred from precursor m/z against the structure mass (unknown -> "?"). Only MS2 / MSn ESI-like
records with a structure and at least one peak are kept.

Licences: MassBank CC BY (https://github.com/MassBank/MassBank-data), GNPS CC0.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from casmi import chem, io

RDLogger.DisableLog("rdApp.*")

# adducts tried when a record states none (or a wrong one), most common first
INFER_ADDUCTS = (
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
    "[2M+H]+",
    "[2M-H]-",
    "[2M+Na]+",
    "[M+2H]2+",
    "[M+C2H4O2-H]-",
    "[M]+",
    "[M-2H]-",
)
ADDUCT_ALIASES = {
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+CH3COOH-H]-": "[M+C2H4O2-H]-",
    "[M+ACN+H]+": "[M+C2H3N+H]+",
    "[M-H2O+H]+": "[M-H2O+H]+",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
}
INFER_TOL_DA = 0.02
_EV = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:eV|ev|EV|V)?\s*$")
_NAME_ADDUCT = re.compile(r"\b(\[?M[+-][A-Za-z0-9+-]*\]?[0-9]*[+-]?)\s*$")


def _std(smiles: str):
    """Largest fragment, uncharged -> (metric ik14, standard ik14, canonical smiles, mass)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        if len(Chem.GetMolFrags(mol)) > 1:
            mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
        smi = Chem.MolToSmiles(mol)
        ik = chem.inchikey14(smi)
        if ik is None:
            return None
        return ik, Chem.MolToInchiKey(mol)[:14], smi, chem.monoisotopic_mass(mol)
    except Exception:  # noqa: BLE001  rdkit raises a zoo of exceptions on odd structures
        return None


def _std_batch(smiles: list[str]):
    return [(s, _std(s)) for s in smiles]


def parse_ce(text: str | None) -> float:
    """Collision energy in eV when the record states an absolute value; NaN for NCE/%/ramps."""
    if not text:
        return np.nan
    m = _EV.match(text)
    return float(m.group(1)) if m else np.nan


def norm_mode(text: str | None, charge: str | None = None) -> str | None:
    t = (text or "").strip().lower()
    if t.startswith("pos") or t == "p":
        return "positive"
    if t.startswith("neg") or t == "n":
        return "negative"
    if charge:
        c = charge.strip().rstrip("+-")
        if charge.strip().endswith("-") or c.startswith("-"):
            return "negative"
        if c.lstrip("-").isdigit() and int(c) != 0:
            return "positive"
    return None


def resolve_adduct(
    stated: str | None, mass: float, pmz: float, mode: str | None
) -> tuple[str, float]:
    """(adduct, ppm). The stated adduct wins if it parses and fits the precursor within
    INFER_TOL_DA; otherwise the best-fitting common adduct of the right polarity; else '?'."""
    cands = []
    if stated:
        s = ADDUCT_ALIASES.get(stated.strip(), stated.strip())
        cands.append(s)
    cands += [a for a in INFER_ADDUCTS if a not in cands]
    best = ("?", np.nan)
    for a in cands:
        try:
            theo = chem.ion_mz(mass, a)
        except (ValueError, KeyError):
            continue
        if mode and (
            (a.endswith("-") and mode == "positive") or (a.endswith("+") and mode == "negative")
        ):
            continue
        d = pmz - theo
        if abs(d) <= INFER_TOL_DA:
            return a, d / theo * 1e6
        if not np.isfinite(best[1]) or abs(d) < abs(best[1]):
            best = ("?", d / theo * 1e6)  # keep the smallest Da gap for diagnostics
    return best


# ------------------------------------------------------------------ parsers


def iter_msp(path: str):
    """MassBank NIST-format MSP -> dicts with raw fields and peaks."""
    rec, peaks, want = {}, [], 0
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if want > 0 and line and (line[0].isdigit() or line[0] == " "):
                toks = line.replace(";", " ").replace('"', " ").split()
                vals = [t for t in toks if re.match(r"^\d+(\.\d+)?(e[+-]?\d+)?$", t, re.I)]
                for k in range(0, len(vals) - 1, 2):
                    peaks.append((float(vals[k]), float(vals[k + 1])))
                want -= 1
                if want == 0:
                    rec["peaks"] = peaks
                    yield rec
                    rec, peaks = {}, []
                continue
            if not line.strip():
                continue
            key, _, val = line.partition(":")
            key, val = key.strip(), val.strip()
            if key == "Name" and rec:
                if peaks:
                    rec["peaks"] = peaks
                    yield rec
                rec, peaks = {}, []
            if key == "Num Peaks":
                want = int(val or 0)
                if want == 0:
                    rec = {}
            elif key == "Synon":
                continue
            else:
                rec[key] = val
    if rec and peaks:
        rec["peaks"] = peaks
        yield rec


def iter_mgf(path: str):
    rec, peaks, inside = {}, [], False
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if line == "BEGIN IONS":
                rec, peaks, inside = {}, [], True
            elif line == "END IONS":
                rec["peaks"] = peaks
                yield rec
                inside = False
            elif inside and line:
                if line[0].isdigit():
                    t = line.split()
                    if len(t) >= 2:
                        peaks.append((float(t[0]), float(t[1])))
                else:
                    k, _, v = line.partition("=")
                    rec[k] = v


def msp_record(r: dict, lib: str) -> dict | None:
    st = r.get("Spectrum_type", "")
    if not st.startswith("MS") or st == "MS1" or st == "MS":
        return None
    inst = r.get("Instrument_type", "")
    if "ESI" not in inst and "APCI" not in inst:
        return None
    smi = r.get("SMILES") or ""
    if not smi or smi.upper() == "N/A":
        inchi = r.get("InChI")
        if inchi and inchi.startswith("InChI="):
            m = Chem.MolFromInchi(inchi)
            smi = Chem.MolToSmiles(m) if m else ""
    if not smi:
        return None
    try:
        pmz = float(r.get("PrecursorMZ", "nan").split(",")[0].split("/")[0])
    except ValueError:
        pmz = np.nan
    return {
        "smiles_raw": smi,
        "precursor_mz": pmz,
        "adduct_raw": r.get("Precursor_type"),
        "mode": norm_mode(r.get("Ion_mode")),
        "instrument": inst,
        "ce_ev": parse_ce(r.get("Collision_energy")),
        "quality": -1,
        "spec_id": r.get("DB#", ""),
        "ingest_lib": lib,
        "peaks": r["peaks"],
    }


def mgf_record(r: dict, lib: str) -> dict | None:
    if r.get("MSLEVEL", "2") not in ("2", "3"):
        return None
    smi = r.get("SMILES") or ""
    if not smi or smi.upper() == "N/A":
        inchi = r.get("INCHI")
        if inchi and inchi.startswith("InChI="):
            m = Chem.MolFromInchi(inchi)
            smi = Chem.MolToSmiles(m) if m else ""
    if not smi:
        return None
    try:
        pmz = float(r.get("PEPMASS", "nan").split()[0])
    except ValueError:
        pmz = np.nan
    name = r.get("NAME", "")
    m = _NAME_ADDUCT.search(name)
    adduct_raw = None
    if m:
        a = m.group(1)
        if not a.startswith("["):
            a = "[" + a
            a = (
                a
                if a.endswith(("+", "-"))
                else a
                + (
                    "+"
                    if r.get("CHARGE", "1").strip().lstrip("-").isdigit()
                    and not r.get("CHARGE", "1").startswith("-")
                    else "-"
                )
            )
            a = re.sub(r"(\d*[+-])$", r"]\1", a)
        adduct_raw = a
    return {
        "smiles_raw": smi,
        "precursor_mz": pmz,
        "adduct_raw": adduct_raw,
        "mode": norm_mode(r.get("IONMODE"), r.get("CHARGE")),
        "instrument": r.get("SOURCE_INSTRUMENT", ""),
        "ce_ev": np.nan,
        "quality": int(r.get("LIBRARYQUALITY", "-1") or -1),
        "spec_id": r.get("SPECTRUMID", ""),
        "ingest_lib": lib,
        "peaks": r["peaks"],
    }


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--msp", nargs="*", default=[], help="path:ingest_lib (MassBank NIST msp)")
    ap.add_argument("--mgf", nargs="*", default=[], help="path:ingest_lib (GNPS mgf)")
    ap.add_argument("--out", default="artifacts/library_ext")
    ap.add_argument("--train-library", default="artifacts/library")
    ap.add_argument("--train-ik14", default="artifacts/train_ik14.parquet")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-records", type=int, default=0, help="per file, for tests")
    args = ap.parse_args()
    t0 = time.time()
    cfg_d = json.loads((Path(args.train_library) / "config.json").read_text())
    cfg = io.PreprocessConfig(**cfg_d["preprocess"])

    # records keep only preprocessed float32 peaks (raw Python tuples of 1M GNPS spectra don't fit)
    recs = []
    for spec, it, mk in ((args.msp, iter_msp, msp_record), (args.mgf, iter_mgf, mgf_record)):
        for item in spec:
            path, _, lib = item.rpartition(":")
            n_raw = n_keep = 0
            for r in it(path):
                n_raw += 1
                x = mk(r, lib)
                if x is not None and x["peaks"]:
                    pk = np.array(x.pop("peaks"), dtype=np.float64)
                    mz, inten = io.preprocess(pk[:, 0], pk[:, 1], x["precursor_mz"], cfg)
                    if len(mz) == 0:
                        continue
                    x["mz"], x["it"] = mz, inten
                    recs.append(x)
                    n_keep += 1
                if args.max_records and n_raw >= args.max_records:
                    break
            print(
                f"{lib}: {n_raw:,} records, {n_keep:,} MS2 with structure "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )

    # structures: standardise every distinct raw SMILES once, in parallel
    uniq = sorted({r["smiles_raw"] for r in recs})
    chunks = [uniq[i : i + 500] for i in range(0, len(uniq), 500)]
    std = {}
    with Pool(args.workers) as pool:
        for part in pool.imap_unordered(_std_batch, chunks):
            std.update(part)
    n_bad = sum(v is None for v in std.values())
    print(
        f"{len(uniq):,} distinct SMILES, {n_bad:,} unparsable ({time.time() - t0:.0f}s)", flush=True
    )

    train_ik = set(pq.read_table(args.train_ik14, columns=["ik14"]).column(0).to_pylist())

    rows, mz_parts, it_parts = [], [], []
    for r in recs:
        s = std.get(r["smiles_raw"])
        if s is None:
            continue
        ik, std_ik, smi, mass = s
        if mass is None or not (100 <= mass <= 1500):
            continue
        mz, it = r["mz"], r["it"]
        adduct, ppm = resolve_adduct(r["adduct_raw"], mass, r["precursor_mz"], r["mode"])
        mode = r["mode"] or (
            "negative" if adduct.endswith("-") else "positive" if adduct != "?" else None
        )
        if mode is None:
            continue
        rows.append(
            (
                ik,
                mass,
                adduct,
                mode,
                r["precursor_mz"],
                r["ingest_lib"],
                len(mz),
                r["instrument"],
                r["ce_ev"],
                r["quality"],
                r["spec_id"],
                ik in train_ik,
                ppm,
                std_ik,
                smi,
            )
        )
        mz_parts.append(mz)
        it_parts.append(it)
    meta = pd.DataFrame(
        rows,
        columns=[
            "ik14",
            "mass",
            "adduct",
            "ionization_mode",
            "precursor_mz",
            "ingest_lib",
            "n",
            "instrument",
            "ce_ev",
            "quality",
            "spec_id",
            "in_train",
            "ppm",
            "std_ik14",
            "smiles",
        ],
    )
    counts = meta.n.to_numpy(np.int64)
    meta["start"] = (
        np.concatenate([[0], np.cumsum(counts)[:-1]]) if len(counts) else np.array([], np.int64)
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "peaks.npz", mz=np.concatenate(mz_parts), intensity=np.concatenate(it_parts))
    st = meta[["ik14", "smiles", "std_ik14"]].drop_duplicates(["ik14", "std_ik14"])
    st.to_parquet(out / "structures.parquet", index=False)
    meta.drop(columns=["smiles", "std_ik14"]).to_parquet(out / "meta.parquet", index=False)
    (out / "config.json").write_text(json.dumps(cfg_d, indent=2))

    print(
        f"\n{len(meta):,} spectra, {meta.ik14.nunique():,} structures -> {out} "
        f"({time.time() - t0:.0f}s)"
    )
    print("adduct:", meta.adduct.value_counts().head(8).to_dict())
    print(
        "unknown adduct:",
        int((meta.adduct == "?").sum()),
        " |ppm|>100 of resolved:",
        int((meta.adduct != "?").sum() and (meta.loc[meta.adduct != "?", "ppm"].abs() > 100).sum()),
    )
    new = meta[~meta.in_train]
    rng = new[(new.mass >= 157) & (new.mass <= 1159)]
    print(
        f"structures not in train: {new.ik14.nunique():,} ({len(new):,} spectra); "
        f"in the test mass range: {rng.ik14.nunique():,} ({len(rng):,} spectra)"
    )
    for lib, g in rng.groupby("ingest_lib"):
        print(
            f"  {lib}: {g.ik14.nunique():,} structures, {len(g):,} spectra; "
            f"ce known {g.ce_ev.notna().mean():.0%}; "
            f"modes {g.ionization_mode.value_counts().to_dict()}"
        )


if __name__ == "__main__":
    main()
