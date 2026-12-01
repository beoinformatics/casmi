"""Build np-h, the LB-calibrated evaluation set ("h" for hidden; user, 2026-11-28).

Queries: the parity selection (np_holdout all 125, nplib_holdout 300 evenly spaced; as
scripts/parity_test.py and evaluate.py), each molecule's spectra subsampled to a test-like count
(evaluate.TEST_SPECTRA_COUNTS, seeded by the query id, as box_profile.query_rows). Written in
test.parquet format so the Kaggle pipeline runs on it unchanged. Conditions (pipeline cfg keys):
  c1      holdout_rows = query_rows.txt: the query spectra and every copy of them leave the library
          (rows of the answer structure with cosine >= 0.99 to a query spectrum: 89 % of nplib
          queries have such a copy in the external libraries, 20 % in train; np none)
  c2      holdout_ik14 = holdout_c2.txt: every validation structure leaves the library (= parity)
  c2-far  holdout_ik14 = holdout_far.txt: c2 + every library structure with Morgan-2 (2048 bit)
          Tanimoto >= --tc to any np-h answer (no relatives with spectra; they stay candidates)

    python scripts/build_np_h.py            # -> artifacts/np_h/ (~10 min)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parity_test import TEST_COLUMNS  # noqa: E402


def morgan(smiles: list[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smiles), 256), np.uint8)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            out[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
    return out


POP = np.array([bin(i).count("1") for i in range(256)], np.int32)


def max_tanimoto(lib_fp: np.ndarray, ans_fp: np.ndarray, chunk: int = 1000) -> np.ndarray:
    """Per library structure: max Tanimoto to any answer."""
    na = POP[ans_fp].sum(1)
    out = np.zeros(len(lib_fp))
    for s in range(0, len(lib_fp), chunk):
        f = lib_fp[s : s + chunk]
        nl = POP[f].sum(1)
        inter = POP[f[:, None, :] & ans_fp[None, :, :]].sum(2, dtype=np.int32)
        tc = inter / np.maximum(nl[:, None] + na[None, :] - inter, 1)
        out[s : s + chunk] = tc.max(1)
    return out


def copies(out: Path, all_rows: np.ndarray, ans: pd.DataFrame, qmol: np.ndarray) -> np.ndarray:
    """Library rows (train + external, pipeline order) of the answer structure with cosine >= 0.99
    to one of its query spectra."""
    from casmi.candidates.library import SpectralLibrary, cosine_greedy

    lib = SpectralLibrary("artifacts/library", ["artifacts/library_ext_massbank",
                                                "artifacts/library_ext_gnps"])  # fmt: skip
    ik_of = dict(zip(ans.molecule_id, ans.ik14, strict=True))
    by_ik = pd.Series(np.arange(len(lib.ik14_arr))).groupby(lib.ik14_arr).apply(np.array)
    dup = []
    for r, m in zip(all_rows, qmol, strict=True):
        q = lib.spectrum(int(r))
        for x in by_ik.get(ik_of[m], []):
            if int(x) != int(r) and cosine_greedy(*q, *lib.spectrum(int(x))) >= 0.99:
                dup.append(int(x))
    return np.unique(np.array(dup, dtype=np.int64))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tc", type=float, default=0.7)
    ap.add_argument("--out", default="artifacts/np_h")
    ap.add_argument("--copies-only", action="store_true", help="only extend query_rows.txt")
    a = ap.parse_args()
    if a.copies_only:
        out = Path(a.out)
        t = pd.read_parquet(out / "test.parquet", columns=["molecule_id"])
        rows = np.array((out / "query_spectra.txt").read_text().split(), dtype=np.int64)
        ans = pd.read_csv(out / "answers.csv")
        dup = copies(out, rows, ans, t.molecule_id.to_numpy())
        allr = np.union1d(rows, dup)
        (out / "query_rows.txt").write_text("\n".join(map(str, allr.tolist())) + "\n")
        print(f"c1: {len(rows)} query spectra + {len(dup)} library copies -> query_rows.txt")
        return
    import evaluate as E

    from casmi import io, splits
    from casmi.candidates.library import load_structures

    rows = splits.load_rows("data/raw/train.parquet", "artifacts/train_ik14.parquet")
    assign = pd.read_parquet("artifacts/splits/row_assign.parquet")
    struct = pd.read_parquet("artifacts/splits/structures.parquet")
    queries = []
    for split in ("np_holdout", "nplib_holdout"):
        qs = [q for q in E.build_queries(rows, assign, struct) if q.split == split]
        step = max(1, len(qs) // 300)
        queries += qs[::step][:300]
    sizes = np.repeat(np.arange(1, 10), E.TEST_SPECTRA_COUNTS)
    qrows = []
    for q in queries:
        r = q.rows
        rng = np.random.default_rng(int(hashlib.sha1(q.qid.encode()).hexdigest()[:8], 16))
        k = int(rng.choice(sizes))
        if len(r) > k:
            r = r[np.sort(rng.choice(len(r), size=k, replace=False))]
        qrows.append(r)
    all_rows = np.concatenate(qrows)
    print(f"{len(queries)} queries, {len(all_rows)} spectra (test-like counts)", flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = io.read_rows("data/raw/train.parquet", all_rows, TEST_COLUMNS)
    mid = np.concatenate([[q.qid] * len(r) for q, r in zip(queries, qrows, strict=True)])
    t.insert(0, "spectrum_id", [f"{m}_{i}" for i, m in enumerate(mid)])
    t.insert(0, "molecule_id", mid)
    t.reset_index(drop=True).to_parquet(out / "test.parquet", index=False)
    ans = pd.DataFrame({"molecule_id": [q.qid for q in queries],
                        "smiles": [q.smiles for q in queries],
                        "split": [q.split for q in queries], "ik14": [q.ik14 for q in queries],
                        "n_spectra": [len(r) for r in qrows]})  # fmt: skip
    ans.to_csv(out / "answers.csv", index=False)
    (out / "query_spectra.txt").write_text("\n".join(map(str, all_rows.tolist())) + "\n")
    (out / "query_rows.txt").write_text("\n".join(map(str, all_rows.tolist())) + "\n")
    c2 = sorted(set(rows.ik14[assign.split.to_numpy() != 0]))
    (out / "holdout_c2.txt").write_text("\n".join(c2) + "\n")

    st = load_structures("artifacts/library", ["artifacts/library_ext_massbank",
                                               "artifacts/library_ext_gnps"])  # fmt: skip
    st = st.drop_duplicates("ik14")
    print(f"fingerprints: {len(st):,} library structures", flush=True)
    tc = max_tanimoto(morgan(st.smiles.tolist()), morgan(ans.smiles.tolist()))
    near = set(st.ik14[tc >= a.tc]) - set(ans.ik14)
    far = sorted(set(c2) | near)
    (out / "holdout_far.txt").write_text("\n".join(far) + "\n")
    print(f"c2-far: {len(near):,} library relatives (Tanimoto >= {a.tc}) + {len(c2):,} "
          f"validation structures -> {len(far):,}; relatives per answer: share of answers with "
          f">= 1: see np_h_relatives.parquet", flush=True)  # fmt: skip
    pd.DataFrame({"ik14": st.ik14, "max_tc": tc}).to_parquet(out / "np_h_relatives.parquet")
    print(f"-> {out}/ test.parquet ({len(t)} rows), answers.csv, query_rows.txt, holdout_c2.txt, "
          "holdout_far.txt")  # fmt: skip


if __name__ == "__main__":
    main()
